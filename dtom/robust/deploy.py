"""Protocol v5: how short can the pilot be, and what should a defender do when the pilot is unsure?

python -m dtom.robust.deploy pool dev|v4          large pilot pools for the 60 development and the 80 v4 configurations
python -m dtom.robust.deploy tune                 fixes the recommendation rule on the development configurations -> models/deploy_rule.json
python -m dtom.robust.deploy new                  80 NEW configurations: tuned fixed phi and pilot pools (no outcome)
python -m dtom.robust.deploy recommend            predictions and recommendations for them, written before any outcome
python -m dtom.robust.deploy outcomes             outcomes of the new configurations
python -m dtom.robust.deploy analyse              tables -> results/v5/analysis
Every pool holds 3,000 games per opponent kind on seeds not used before; a pilot of m games is one of 3000 // m disjoint blocks, so
pilots of one size are independent and no game is counted twice within a size.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import predict as P
from .confirm import CFG, ROOT

OUT, AN = ROOT / "results" / "v5", ROOT / "results" / "v5" / "analysis"
POOL, N = {"dev": 100000, "v4": 110000, "new": 120000}, 3000
SIZES = (10, 25, 50, 100, 200, 300)
TAU, SCALE = 0.02, 0.88                     # both unchanged from protocol v4
DRAW, COUNT, TUNE, SEEDS = 2028, 80, (8800, 200), (130000, 2000)


def configs(which):
    if which == "dev":
        return [json.loads(x) for x in open(ROOT / "results/v4/explore/predict_dev2.jsonl")]
    if which == "v4":
        return json.loads((ROOT / "results/v4/confirm/predictions.json").read_text())["rows"]
    return [P.draw_config(i, DRAW) for i in range(COUNT)]


def per_game(c, fixed, s0, n, absorb=0.9):
    """Per game and opponent kind: credited attacks of the shadow plan minus the played plan, and the loss still open. Same formula as predict.diagnose."""
    out = []
    for w, r in P.play(c, fixed, s0, n, shadow=dict(adaptive=P.ADAPT)):
        x = r["x"]
        y = x["credit"] * x["crit"][:, None]
        A, B = r["shadow"]["adaptive"]["dec"].astype(float), x["dec"].astype(float)
        out.append((w, absorb * (y * (A - B)).sum((1, 2)), (y * (1 - absorb * B)).sum((1, 2))))
    return out


def one_pool(a):
    which, c = a
    f = OUT / "pools" / f"{which}_{c['id']}.npz"
    if f.exists():
        return c["id"]
    if "fixed" not in c:
        L = {x: float(P.mean_loss(P.play(c, x, *TUNE)).mean()) for x in P.GRID}
        c = dict(c, fixed=min(L, key=L.get))
    G = per_game(c, c["fixed"], POOL[which], N)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, w=[g[0] for g in G], a=np.stack([g[1] for g in G]).astype(np.float32), b=np.stack([g[2] for g in G]).astype(np.float32), fixed=c["fixed"])
    return c["id"]


def pool(which):
    t0 = time.time()
    with ProcessPoolExecutor(2) as ex:
        for i, x in enumerate(ex.map(one_pool, [(which, c) for c in configs(which)]), 1):
            if i % 10 == 0:
                print(which, i, round((time.time() - t0) / 60, 1), "min", flush=True)


def pilots(which, i, m, limit=None):
    """Predicted advantage and its sampling standard error (delta method) for every disjoint pilot of m games per kind."""
    z = np.load(OUT / "pools" / f"{which}_{i}.npz")
    k = min(N // m, limit or N)
    w = z["w"][:, None, None]
    a, b = (w * z[x][:, :k * m].reshape(len(z["w"]), k, m).astype(float) for x in "ab")          # [kind, pilot, game]
    na, nb = a.mean(2).sum(0), b.mean(2).sum(0)
    r = na / nb
    v = sum((a[j] - r[:, None] * b[j]).var(1, ddof=1) / m for j in range(len(a)))
    return SCALE * r, SCALE * np.sqrt(v) / np.abs(nb)


def recommend(p, se, rule):
    """1 deploy the adaptive method, 0 keep the static policy, -1 collect more evidence."""
    s = rule["z"] * np.sqrt(se ** 2 + rule["model_sd"] ** 2)
    return np.where(p - s > rule["deploy_above"], 1, np.where(p + s < rule["keep_below"], 0, -1))


def score(which, rule, adv, sizes=SIZES, last_keep=True):
    """Mean over configurations and disjoint pilots of what each recommendation leads to. adv: measured advantage per configuration."""
    rows = []
    for m in sizes:
        R = []
        for i, d in enumerate(adv):
            x = recommend(*pilots(which, i, m), rule)
            R.append([(x == 1).mean(), (x == 0).mean(), (x == -1).mean()])
        R = np.array(R)
        ben, bad = adv >= TAU, adv <= -TAU
        rows.append(dict(games=m, deploy=R[:, 0].mean(), keep=R[:, 1].mean(), collect=R[:, 2].mean(), coverage=1 - R[:, 2].mean(), harmful_deployed=R[bad, 0].mean(), harmful_share_of_deployments=(R[:, 0] * bad).sum() / max(R[:, 0].sum(), 1e-9),
                         worse_share_of_deployments=(R[:, 0] * (adv < 0)).sum() / max(R[:, 0].sum(), 1e-9), beneficial_missed=R[ben, 1].mean(), beneficial_deployed=R[ben, 0].mean(), utility=(R[:, 0] * adv).mean()))
    return pd.DataFrame(rows)


def sequential(which, rule, adv, sizes=SIZES, cap=None):
    """One pilot that grows (nested blocks of the same games) until the rule decides; if it never does, the static policy stays."""
    U, dep, games, und = [], [], [], []
    for i, d in enumerate(adv):
        k = N // max(sizes)
        X = np.stack([recommend(*_nested(which, i, m, max(sizes), k), rule) for m in sizes])
        first = np.where((X >= 0).any(0), (X >= 0).argmax(0), len(sizes) - 1)
        x = X[first, np.arange(k)]
        dep.append((x == 1).mean()), U.append((x == 1).mean() * d), games.append(np.array(sizes)[first].mean()), und.append((x == -1).mean())
    dep, bad, ben = np.array(dep), adv <= -TAU, adv >= TAU
    return dict(utility=float(np.mean(U)), utility_per_config=U, games=float(np.mean(games)), undecided=float(np.mean(und)), deployed=float(dep.mean()), harmful_deployed=float(dep[bad].mean()), beneficial_deployed=float(dep[ben].mean()),
                worse_share_of_deployments=float((dep * (adv < 0)).sum() / max(dep.sum(), 1e-9)))


def _nested(which, i, m, M, k):
    z = np.load(OUT / "pools" / f"{which}_{i}.npz")
    w = z["w"][:, None, None]
    a, b = (w * z[x][:, :k * M].reshape(len(z["w"]), k, M)[:, :, :m].astype(float) for x in "ab")
    r = a.mean(2).sum(0) / b.mean(2).sum(0)
    v = sum((a[j] - r[:, None] * b[j]).var(1, ddof=1) / m for j in range(len(a)))
    return SCALE * r, SCALE * np.sqrt(v) / np.abs(b.mean(2).sum(0))


def measured(which):
    if which == "dev":
        return np.array([c["adv"] for c in configs("dev")])
    f = ROOT / "results/v4/confirm/outcomes.json" if which == "v4" else OUT / "outcomes.json"
    return np.array([r["adv"] for r in json.loads(f.read_text())["rows"]])


def tune():
    """Development configurations only. Among rules that deploy in harmful configurations at most 2% of the time, the one with the highest realised gain."""
    adv, C = measured("dev"), configs("dev")
    full = np.array([pilots("dev", i, N)[0][0] for i in range(len(C))])
    noise = np.array([c["se"] for c in C])
    sd = float(np.sqrt(max(np.mean((adv - full) ** 2) - np.mean(noise ** 2), 0)))                  # error that remains with an unlimited pilot
    rows = []
    for z in (0.0, 0.5, 1.0, 1.28, 1.64, 1.96):
        for up in (0.0, 0.01, 0.02):
            for lo in (0.0, 0.01, 0.02):
                r = dict(z=z, model_sd=sd, deploy_above=up, keep_below=max(lo, up))
                s = sequential("dev", r, adv)
                rows.append(dict(r, **{k: v for k, v in s.items() if k != "utility_per_config"}))
    t = pd.DataFrame(rows).drop_duplicates(["z", "deploy_above", "keep_below"])
    ok = t[t.harmful_deployed <= 0.02]
    b = ok.sort_values(["utility", "games"], ascending=[False, True]).iloc[0]
    rule = {k: float(b[k]) for k in ("z", "model_sd", "deploy_above", "keep_below")}
    AN.mkdir(parents=True, exist_ok=True)
    t.to_csv(AN / "rule_search_dev.csv", index=False)
    (ROOT / "models" / "deploy_rule.json").write_text(json.dumps(rule, indent=1))
    print(t.sort_values("utility", ascending=False).head(12).round(4).to_string(), "\nchosen", rule)


def rec():
    rule, rows = json.loads((ROOT / "models" / "deploy_rule.json").read_text()), []
    for c in configs("new"):
        z = np.load(OUT / "pools" / f"new_{c['id']}.npz")
        p, se = pilots("new", c["id"], 300)
        rows.append(dict(c, fixed=float(z["fixed"]), predicted=float(p[0]), se=float(se[0]), **{"class": P.classify(p[0], TAU)}, recommendation=int(recommend(p[:1], se[:1], rule)[0])))
    f = OUT / "recommendations.json"
    assert not f.exists()
    f.write_text(json.dumps(dict(rule=rule, written=time.strftime("%Y-%m-%d %H:%M:%S"), rows=rows), indent=1))


def _out(r):
    return dict(id=r["id"], **P.outcome(r, r["fixed"], *SEEDS))


def outcomes():
    rows = json.loads((OUT / "recommendations.json").read_text())["rows"]
    f = OUT / "outcomes.json"
    assert not f.exists()
    with ProcessPoolExecutor(2) as ex:
        f.write_text(json.dumps(dict(written=time.strftime("%Y-%m-%d %H:%M:%S"), rows=list(ex.map(_out, rows))), indent=1))


def sizes(which, R=2000):
    """Quality of the prediction by pilot size. Per size: mean over disjoint pilots; interval: bootstrap over configurations, one random pilot each."""
    from scipy.stats import spearmanr
    adv, rows = measured(which), []
    y = np.array([P.classify(a, TAU) for a in adv])
    bad, ben = y == "harm", y == "benefit"
    rng = np.random.default_rng(0)
    for m in SIZES + (N,):
        X = [pilots(which, i, m) for i in range(len(adv))]
        k = len(X[0][0])
        p = np.stack([x[0] for x in X], 1)                                      # [pilot, configuration]
        se = np.stack([x[1] for x in X], 1)
        c = np.where(p >= TAU, "benefit", np.where(p <= -TAU, "harm", "negligible"))
        def stats(P_, C_, a, yy):
            b_, g_ = yy == "harm", yy == "benefit"
            return [spearmanr(P_, a)[0], (C_ == yy).mean(), (C_[b_] == "harm").mean() if b_.any() else np.nan, (C_[b_] == "benefit").mean() if b_.any() else np.nan, (C_[g_] == "benefit").mean() if g_.any() else np.nan,
                    ((C_ == "benefit") & b_ | (C_ == "harm") & g_).sum() / len(a) * 80, np.abs(P_ - a).mean()]
        M = np.array([stats(p[j], c[j], adv, y) for j in range(k)])
        B = []
        for _ in range(R):
            i, j = rng.integers(0, len(adv), len(adv)), rng.integers(0, k, len(adv))
            B.append(stats(p[j, i], c[j, i], adv[i], y[i]))
        lo, hi = np.nanquantile(B, [0.025, 0.975], axis=0)
        nm = ("spearman", "accuracy", "harm_found", "harm_called_benefit", "benefit_found", "opposite_per_80", "abs_error")
        rows.append(dict(games=m, pilots=k, median_se=float(np.median(se)), **{n: v for n, v in zip(nm, np.nanmean(M, 0))}, **{n + "_lo": v for n, v in zip(nm, lo)}, **{n + "_hi": v for n, v in zip(nm, hi)}))
    return pd.DataFrame(rows)


def policy_values(which, rule):
    """Average advantage over the static policy of ways to decide, with bootstrap intervals over configurations."""
    adv = measured(which)
    p = np.array([pilots(which, i, 300)[0].tolist() for i in range(len(adv))])
    q = {"never adapt": 0 * adv, "always adapt": adv, "avoid predicted harm": adv * (p > -TAU).mean(1), "adapt only on predicted benefit": adv * (p >= TAU).mean(1), "three-way rule, growing pilot": np.array(sequential(which, rule, adv)["utility_per_config"]), "perfect hindsight": np.maximum(adv, 0)}
    i = np.random.default_rng(0).integers(0, len(adv), (10000, len(adv)))
    return pd.DataFrame([dict(policy=k, mean=v.mean(), lo=np.quantile(v[i].mean(1), .025), hi=np.quantile(v[i].mean(1), .975), worst=v.min()) for k, v in q.items()])


def analyse():
    AN.mkdir(parents=True, exist_ok=True)
    rule = json.loads((ROOT / "models" / "deploy_rule.json").read_text())
    pd.set_option("display.width", 230, "display.max_columns", 40)
    for w in ("dev", "v4", "new"):
        if w == "new" and not (OUT / "outcomes.json").exists():
            continue
        s, r, v, q = sizes(w), score(w, rule, measured(w)), policy_values(w, rule), sequential(w, rule, measured(w))
        q.pop("utility_per_config")
        s.to_csv(AN / f"sizes_{w}.csv", index=False), r.to_csv(AN / f"rule_{w}.csv", index=False), v.to_csv(AN / f"values_{w}.csv", index=False)
        (AN / f"sequential_{w}.json").write_text(json.dumps(q, indent=1))
        a = measured(w)
        print(f"\n=== {w}: {len(a)} configurations, benefit {(a >= TAU).sum()}, harm {(a <= -TAU).sum()}")
        for t in (s.iloc[:, :10], r, v):
            print(t.round(4).to_string())
        print({k: round(x, 4) for k, x in q.items()})


if __name__ == "__main__":
    a = sys.argv[1:]
    {"pool": lambda: pool(a[1]), "tune": tune, "new": lambda: pool("new"), "recommend": rec, "outcomes": outcomes, "analyse": analyse}[a[0]]()
