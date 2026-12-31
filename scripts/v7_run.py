"""Supplementary experiments E1 to E7. docs/PROTOCOL_V7.md fixes them.   python scripts/v7_run.py pilots|outcomes|e1|e2|e3a|e3b|e4|e5|e6|e7
Raw files: results/v7/raw (per game sums), tables: results/v7/analysis. Finished raw files are skipped."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dtom.adapt import alloc as AL  # noqa: E402
from dtom.robust import deploy as D, game as G, predict as P  # noqa: E402

RAW, AN = ROOT / "results/v7/raw", ROOT / "results/v7/analysis"
TAU, SETS = 0.02, ("v4", "new")
NAME = {"v4": "initial", "new": "replication"}
SEED = {"v4": (90000, 2000), "new": (130000, 2000)}
RULE = json.loads((ROOT / "models/deploy_rule.json").read_text())
PHI = [f"phi={x}" for x in P.GRID]


def configs(w):
    if w == "v4":
        return [dict(c, s0=9000) for c in D.configs("v4")]
    return [dict(c, s0=120000) for c in json.loads((ROOT / "results/v5/recommendations.json").read_text())["rows"]]


def cls(x, tau=TAU):
    return np.where(x >= tau, "benefit", np.where(x <= -tau, "harm", "negligible"))


def balanced(c, t):
    return float(np.mean([(c[t == k] == k).mean() for k in ("benefit", "negligible", "harm")]))


def boot(v, f=np.mean, B=10000):
    v = np.asarray(v, float)
    i = np.random.default_rng(0).integers(0, len(v), (B, len(v)))
    return np.quantile(f(v[i], axis=1), [.025, .975])


# ---------------------------------------------------------------- strategic attacker
class Strategic(AL.Attackers):
    """A responsive attacker hides its suspicion for D steps after it first notices a decoy, then acts on it."""
    D, back = 20, True

    def __init__(self, shape, p):
        super().__init__(shape, p)
        self.since = np.full(shape, -1)

    def choice(self, z):
        hide = (self.since >= 0) & (self.since < self.D) & (z > 0)
        q = super().choice(np.where(hide, 0.0, z))
        if self.back and hide.any():
            o = np.zeros_like(q)
            np.put_along_axis(o, self.sus.argmax(-1)[..., None], 1.0, -1)
            q = np.where(hide[..., None], o, q)
        return q

    def move(self, z, d, crit, ua, uo, L0=None):
        r = super().move(z, d, crit, ua, uo, L0)
        self.since = np.where(self.since >= 0, self.since + 1, np.where(self.sus.max(-1) > 0, 0, -1))
        return r


class attackers:
    """with attackers(D, back): the simulator uses the strategic attacker. The defender's models are untouched."""

    def __init__(self, D_=None, back=True):
        self.D, self.back = D_, back

    def __enter__(self):
        self.old = G.Attackers
        if self.D:
            G.Attackers = type("S", (Strategic,), dict(D=self.D, back=self.back))

    def __exit__(self, *a):
        G.Attackers = self.old


# ---------------------------------------------------------------- raw data
def rates(c):
    return c["expl"] * (1 - c["drop"]) + c["false"] * (1 - c["expl"]), c["false"]                # effective alert rate, false-alarm rate


def _pilot(a):
    """Per game: alerts, hits and host-steps on critical hosts, split by which of the two plans covers the host, for each of twelve shadow plans."""
    w, c, strat = a
    f = RAW / f"pilot_{w}_{c['id']}{'_strategic' if strat else ''}.npz"
    if f.exists():
        return
    sh = dict(adaptive=P.ADAPT) if strat else {**{k: x for k, x in zip(PHI, P.GRID)}, "adaptive": P.ADAPT}
    with attackers(20 if strat else None):
        R = P.play(c, c["fixed"], c["s0"], 3000 if w == "new" and not strat else 300, shadow=sh)
    R = [(q, dict(r, x={k: v[:300] for k, v in r["x"].items() if k != "feat"}, trace={k: v[:300] for k, v in r["trace"].items()}, shadow={k: {n: v[:300] for n, v in x.items()} for k, x in r["shadow"].items()})) for q, r in R]
    on, fa = rates(c)
    p = G.params()
    out = {k: [] for k in ("hitsB", "alertsN", "stepsN")}
    S = {k: {n: [] for n in ("hitsBnotA", "alertsAnotB", "stepsAnotB")} for k in sh}
    for wt, r in R:
        x = r["x"]
        B, crit = x["dec"], np.broadcast_to(x["crit"][:, None], x["dec"].shape)
        W = p.epoch
        hits = np.where(B, x["credit"] * 0.9, 0.0)
        alerts = np.where(~B, x["credit"] * (on - fa) + W * fa, 0.0)                               # the credit is linear in both, so the counts come back exactly
        assert np.abs(hits - hits.round()).max() < 1e-6 and np.abs(alerts - alerts.round()).max() < 1e-6
        s = lambda y, m: (y * (m & crit)).sum((1, 2)).astype(np.float32)                           # noqa: E731,B023
        out["hitsB"].append(s(hits, B)), out["alertsN"].append(s(alerts, ~B)), out["stepsN"].append(s(np.full(B.shape, W), ~B))
        for k in sh:
            A = r["shadow"][k]["dec"]
            S[k]["hitsBnotA"].append(s(hits, B & ~A)), S[k]["alertsAnotB"].append(s(alerts, A & ~B)), S[k]["stepsAnotB"].append(s(np.full(B.shape, W), A & ~B))
    d = {k: np.stack(v) for k, v in out.items()}
    d.update({f"{k}|{n}": np.stack(v) for k, x in S.items() for n, v in x.items()})
    extra = P.diagnose(R) if not strat else {}
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, w=[x[0] for x in R], diag=json.dumps(extra), **d)


def _outcome(a):
    """Loss per type and seed of the static, adaptive and retuned policy; and of static and adaptive against strategic attackers."""
    w, c, strat = a
    f = RAW / f"outcome_{w}_{c['id']}{'_strategic' if strat else ''}.npz"
    if f.exists():
        return
    J = dict(static=c["fixed"], adaptive=P.ADAPT)
    if not strat:
        J["retuned"] = retune(w, c)
    with attackers(20 if strat else None):
        R = {k: P.play(c, v, *SEED[w]) for k, v in J.items() if not (k == "retuned" and v == c["fixed"])}
    R.setdefault("retuned", R["static"])
    np.savez_compressed(f, w=[x[0] for x in R["static"]], phi=J.get("retuned", np.nan), **{k: np.stack([x[1]["loss"] for x in v]).astype(np.float32) for k, v in R.items()})


def score(z, k, on, fa, a=0.9):
    """Numerator and denominator per type and game of Eq. (7) for shadow plan k, with the given assumed rates."""
    cr = lambda al, st: (al - fa * st) / (on - fa)                                                 # noqa: E731
    num = a * cr(z[f"{k}|alertsAnotB"], z[f"{k}|stepsAnotB"]) - z[f"{k}|hitsBnotA"]                # hits / a * a
    den = cr(z["alertsN"], z["stepsN"]) + z["hitsB"] / a * (1 - a)
    return num, den


def ratio(num, den, w):
    """s * weighted ratio and its delta-method standard error, as in dtom.robust.deploy."""
    w, m = np.asarray(w, float)[:, None], num.shape[1]
    na, nb = (w * num).mean(1).sum(), (w * den).mean(1).sum()
    r = na / nb
    v = sum((w[j] * (num[j] - r * den[j])).var(ddof=1) / m for j in range(len(num)))
    return D.SCALE * r, D.SCALE * np.sqrt(v) / abs(nb)


def load(kind, w, i, strat=False):
    z = np.load(RAW / f"{kind}_{w}_{i}{'_strategic' if strat else ''}.npz")
    return {k: (z[k].astype(float) if z[k].dtype.kind == "f" else z[k]) for k in z.files}


def retune(w, c):
    z = load("pilot", w, c["id"])
    v = {x: ratio(*score(z, f"phi={x}", *rates(c)), z["w"])[0] for x in P.GRID}
    b = max(v.values())
    return c["fixed"] if v[c["fixed"]] >= b - 1e-12 else max(v, key=v.get)


def recommend(p, se, extra=0.0):
    u = RULE["z"] * np.sqrt(se ** 2 + RULE["model_sd"] ** 2)
    return 1 if p - u > 0 else 0 if p + u < 0 else -1


def par(fn, J):
    with ProcessPoolExecutor(2) as ex:
        return list(ex.map(fn, J))


def pilots():
    par(_pilot, [(w, c, s) for s in (False, True) for w in SETS for c in configs(w)])
    e = []
    for w in SETS:
        for c in configs(w):
            z = load("pilot", w, c["id"])
            p, se = ratio(*score(z, "adaptive", *rates(c)), z["w"])
            e.append((w, p - (c["predicted"]), se - (c["se"] if w == "new" else se)))
    print("replayed pilots reproduce the committed predictions: largest difference", max(abs(x[1]) for x in e), "standard error", max(abs(x[2]) for x in e))


def outcomes():
    par(_outcome, [(w, c, s) for s in (False, True) for w in SETS for c in configs(w)])
    for w in SETS:
        a = np.array([adv(load("outcome", w, c["id"]), "adaptive") for c in configs(w)])
        print(w, "re-run outcomes equal the stored ones: largest difference", np.abs(a - D.measured(w)).max())


def loss(o, k, w=None):
    return ((o["w"] if w is None else np.asarray(w))[:, None] * o[k]).sum(0)


def adv(o, k, w=None):
    return 1 - loss(o, k, w).mean() / loss(o, "static", w).mean()


def table1(p, rec, y):
    t, c = cls(y), cls(np.asarray(p))
    rec = np.asarray(rec)
    return dict(accuracy=(c == t).mean(), balanced=balanced(c, t), spearman=spearmanr(p, y)[0], mae=np.abs(p - y).mean(), harms_found=int(((c == "harm") & (t == "harm")).sum()), harms=int((t == "harm").sum()), decided=int((rec >= 0).sum()),
                right=int(((rec == 1) & (y > 0) | (rec == 0) & (y < 0)).sum()), deployed=int((rec == 1).sum()), deployed_2=int(((rec == 1) & (y >= TAU)).sum()), deployed_worse=int(((rec == 1) & (y < 0)).sum()), deployed_harm=int(((rec == 1) & (t == "harm")).sum()), rejected=int((rec == 0).sum()), rejected_better=int(((rec == 0) & (y > 0)).sum()))


# ---------------------------------------------------------------- E1
def _shift_pilot(a):
    src, b, old, qd, rep = a
    c = dict(source=src, budget=b, horizon=60, sched="stationary", notice=0.5, scan=0.35, expl=0.60, drop=0.0, false=0.0, q=qd)
    R = P.play(c, old, 140000 + 300 * rep, 300, shadow={**{k: x for k, x in zip(PHI, P.GRID)}, "adaptive": P.ADAPT})
    o = {}
    for k in PHI + ["adaptive"]:
        num, den = [], []
        for _, r in R:
            x = r["x"]
            y, A, B = x["credit"] * x["crit"][:, None], r["shadow"][k]["dec"].astype(float), x["dec"].astype(float)
            num.append(0.9 * (y * (A - B)).sum((1, 2))), den.append((y * (1 - 0.9 * B)).sum((1, 2)))
        o[k] = ratio(np.stack(num), np.stack(den), [x[0] for x in R])
    return a, o


def options(o, cur):
    """phi_0 or 'adaptive' chosen by each option; o: {plan: (score, standard error)}."""
    s = {k: o[k][0] for k in PHI}
    r = cur if s[cur] >= max(s.values()) - 1e-12 else max(s, key=s.get)
    al = {k: v[0] for k, v in o.items()}
    t = max(al, key=al.get)
    return {"keep": cur, "retune": r, "adapt": "adaptive", "diagnostic": "adaptive" if recommend(*o["adaptive"]) == 1 else cur, "best of all": t if al[t] > al[cur] and recommend(*o[t]) == 1 else cur}


def _best(a):
    w, c = a
    z = load("pilot", w, c["id"])
    o = {k: ratio(*score(z, k, *rates(c)), z["w"]) for k in PHI + ["adaptive"]}
    ch = options(o, f"phi={c['fixed']}")
    R = load("outcome", w, c["id"])
    L = {f"phi={c['fixed']}": loss(R, "static"), "adaptive": loss(R, "adaptive"), f"phi={float(R['phi'])}": loss(R, "retuned")}
    k = ch["best of all"]
    if k not in L:
        L[k] = P.mean_loss(P.play(c, float(k[4:]), *SEED[w]))
    return dict(set=NAME[w], id=c["id"], source=c["source"], static=c["fixed"], **{f"{n}_choice": v for n, v in ch.items()}, **{n: L[v].mean() for n, v in ch.items()})


def e1():
    t = pd.DataFrame(par(_best, [(w, c) for w in SETS for c in configs(w)]))
    t.to_csv(AN / "e1_configs.csv", index=False)
    rows = []
    for s, g in t.groupby("set"):
        for k in ("retune", "adapt", "diagnostic", "best of all"):
            a = 1 - g[k] / g.keep
            lo, hi = boot(a)
            rows.append(dict(set=s, option=k, gain=a.mean(), lo=lo, hi=hi, better2=int((a >= TAU).sum()), worse2=int((a <= -TAU).sum()), worst=a.min(), changed=int((g[k + "_choice"] != g.keep_choice).sum())))
        d = g.retune / g.keep - g.adapt / g.keep
        lo, hi = boot(d)
        rows.append(dict(set=s, option="adapt minus retune", gain=d.mean(), lo=lo, hi=hi))
    a = pd.DataFrame(rows)
    a.to_csv(AN / "e1_summary.csv", index=False)
    print(a.round(4).to_string())
    V, J = ROOT / "results/v4/confirm", []
    cell = {}
    for src in ("rules", "filter", "learned"):
        for b in (1, 2):
            T = {k: np.load(V / f"tune/native-B{b}__{src}__{k}.npz")["loss"].mean(1) for k in PHI}
            for qt, qd in ((.1, .9), (.9, .1)):
                old = min(PHI, key=lambda k: (1 - qt) * T[k][0] + qt * T[k][1])                     # noqa: B023
                cell[src, b, qt, qd] = old
                J += [((src, b, float(old[4:]), qd, r)) for r in range(20)]
    R = {}
    for a_, o in par(_shift_pilot, J):
        R.setdefault((a_[0], a_[1], a_[3]), []).append(o)
    rows = []
    for (src, b, qt, qd), old in cell.items():
        f = lambda k: np.load(V / f"alloc/native-B{b}__{src}__{k}.npz")["loss"].astype(float)       # noqa: E731,B023
        mix = {k: (1 - qd) * f(k)[0] + qd * f(k)[1] for k in PHI + ["adaptive"]}
        ch = [options(o, old) for o in R[src, b, qd]]
        L = {n: np.mean([mix[c[n]] for c in ch], 0) for n in ch[0]}                                 # mean over the 20 pilots, per seed
        i = np.random.default_rng(0).integers(0, 2000, (10000, 2000))
        for n in L:
            v = 1 - L[n][i].mean(1) / L["keep"][i].mean(1)
            d = 1 - L["adapt"][i].mean(1) / L[n][i].mean(1)
            rows.append(dict(source=src, budget=b, tuned=qt, deployed=qd, old=old, option=n, breaches=L[n].mean(), gain=1 - L[n].mean() / L["keep"].mean(), lo=np.quantile(v, .025), hi=np.quantile(v, .975), adapt_vs=1 - L["adapt"].mean() / L[n].mean(), adapt_vs_lo=np.quantile(d, .025), adapt_vs_hi=np.quantile(d, .975),
                             choices=json.dumps(pd.Series([c[n] for c in ch]).value_counts().to_dict())))
    a = pd.DataFrame(rows)
    a.to_csv(AN / "e1_shift.csv", index=False)
    print(a.round(4).to_string())


# ---------------------------------------------------------------- E2
def e2():
    rows = []
    Z = {(w, c["id"]): load("pilot", w, c["id"]) for w in SETS for c in configs(w)}
    E = [("none", 0.0)] + [(k, e) for k in ("alpha", "beta", "a") for e in (-.2, -.1, -.05, .05, .1, .2)] + [("beta shift", e) for e in (-.02, -.01, .01, .02)]
    for w in SETS:
        C, y = configs(w), D.measured(w)
        for k, e in E:
            p, rec, wide = [], [], []
            for c in C:
                z = Z[w, c["id"]]
                on, fa = rates(c)
                on1 = min(1.0, on * (1 + e)) if k == "alpha" else on
                a1 = min(1.0, .9 * (1 + e)) if k == "a" else .9
                fa1 = fa * (1 + e) if k == "beta" else max(0.0, fa + e) if k == "beta shift" else fa
                q = ratio(*score(z, "adaptive", on1, fa1, a1), z["w"])
                p.append(q[0]), rec.append(recommend(*q))
                rho = 0.0 if k == "none" else abs(e) if k != "beta shift" else None
                r = []
                for so in (-1, 0, 1):
                    for sf in (-1, 0, 1):
                        for sa in (-1, 0, 1):
                            if rho is None:
                                if so or sa:
                                    continue
                                v = on1, max(0.0, fa1 + sf * abs(e)), a1
                            else:
                                v = min(1.0, on1 * (1 + so * rho)), fa1 * (1 + sf * rho), min(1.0, a1 * (1 + sa * rho))
                            r.append(recommend(*ratio(*score(z, "adaptive", *v), z["w"])))
                wide.append(r[0] if len(set(r)) == 1 else -1)
            rows.append(dict(set=NAME[w], rate=k, error=e, margin="usual", **table1(np.array(p), rec, y)))
            rows.append(dict(set=NAME[w], rate=k, error=e, margin="wider", **table1(np.array(p), wide, y)))
    t = pd.DataFrame(rows)
    t.to_csv(AN / "e2.csv", index=False)
    print(t.drop(columns=["harms", "spearman"]).round(3).to_string())


# ---------------------------------------------------------------- E3
def _e3a(a):
    src, b, D_, back = a
    from dtom.robust.analysis import tuned
    c = dict(source=src, budget=b, horizon=60, sched="stationary", notice=0.5, scan=0.35, expl=0.60, drop=0.0, false=0.0, q=0.5)
    phi = float(tuned(f"native-B{b}", src)[4:])
    with attackers(D_, back):
        R = {k: P.play(c, v, 150000, 2000) for k, v in dict(static=phi, adaptive=P.ADAPT, none="none").items()}
    L = {k: np.stack([x[1]["loss"] for x in v]) for k, v in R.items()}
    row = dict(source=src, budget=b, hide=D_ or 0, kind="honest" if not D_ else "returning" if back else "indifferent", phi0=phi)
    i = np.random.default_rng(0).integers(0, 2000, (10000, 2000))
    for n, f in (("all", lambda x: x.mean(0)), ("responsive", lambda x: x[1])):
        s, d = f(L["static"]), f(L["adaptive"])
        v = 1 - d[i].mean(1) / s[i].mean(1)
        row.update({f"{n}_static": s.mean(), f"{n}_adaptive": d.mean(), f"{n}_none": f(L["none"]).mean(), f"{n}_adv": 1 - d.mean() / s.mean(), f"{n}_lo": np.quantile(v, .025), f"{n}_hi": np.quantile(v, .975)})
    row["phi_end_responsive"] = R["adaptive"][1][1]["trace"]["phi"][:, -1].mean()
    return row


def e3a():
    t = pd.DataFrame(par(_e3a, [(s, b, d, k) for s in ("rules", "filter", "learned") for b in (1, 2) for d, k in [(None, True)] + [(d, k) for k in (False, True) for d in (10, 20, 30)]]))
    t.to_csv(AN / "e3a.csv", index=False)
    print(t.round(3).to_string())
    rows = []
    for w in SETS:
        p, r, y, pt, rt = [], [], [], [], []
        for c in configs(w):
            z = load("pilot", w, c["id"], True)
            q = ratio(*score(z, "adaptive", *rates(c)), z["w"])
            p.append(q[0]), r.append(recommend(*q)), y.append(adv(load("outcome", w, c["id"], True), "adaptive"))
            z = load("pilot", w, c["id"])
            q = ratio(*score(z, "adaptive", *rates(c)), z["w"])
            pt.append(q[0]), rt.append(recommend(*q))
        y = np.array(y)
        rows += [dict(set=NAME[w], pilot="same strategic attackers", mean_adv=y.mean(), honest_adv=D.measured(w).mean(), **table1(np.array(p), r, y)), dict(set=NAME[w], pilot="honest attackers", mean_adv=y.mean(), honest_adv=D.measured(w).mean(), **table1(np.array(pt), rt, y))]
    t = pd.DataFrame(rows)
    t.to_csv(AN / "e3a_diagnostic.csv", index=False)
    print(t.round(3).to_string())


def e3b():
    rows = []
    for w in SETS:
        C = [c for c in configs(w) if c["sched"] == "stationary"]
        for nm, f in (("honest", lambda q: ((1 - q, q), (1 - q, q))), ("unresponsive in the pilot, responsive after", lambda q: ((1, 0), (0, 1))), ("responsive in the pilot, unresponsive after", lambda q: ((0, 1), (1, 0))), ("each switches type", lambda q: ((1 - q, q), (q, 1 - q)))):
            p, r, y = [], [], []
            for c in C:
                a, b = f(c["q"])
                z = load("pilot", w, c["id"])
                q = ratio(*score(z, "adaptive", *rates(c)), a)
                p.append(q[0]), r.append(recommend(*q)), y.append(adv(load("outcome", w, c["id"]), "adaptive", np.array(b, float)))
            rows.append(dict(set=NAME[w], case=nm, n=len(C), **table1(np.array(p), r, np.array(y))))
    t = pd.DataFrame(rows)
    t.to_csv(AN / "e3b.csv", index=False)
    print(t.round(3).to_string())


# ---------------------------------------------------------------- E4
def e4():
    rows = []
    for w in SETS:
        C, y = configs(w), D.measured(w)
        Z = [np.load(D.OUT / "pools" / f"{w}_{c['id']}.npz") for c in C]
        Z = [dict(w=z["w"], a=z["a"].astype(float), b=z["b"].astype(float)) for z in Z]
        def draw(rng, m_change, kind):
            p, r = [], []
            for c, z in zip(C, Z):                                                                 # noqa: B023
                if len(z["w"]) == 1:
                    i = rng.choice(3000, m_change, replace=False)
                    q = ratio(z["a"][:, i], z["b"][:, i], [1.0])
                elif kind == "random":
                    n1 = rng.binomial(600, c["q"])
                    i, j = rng.choice(3000, 600 - n1, replace=False), rng.choice(3000, n1, replace=False)
                    q = ratio(np.r_[z["a"][0, i], z["a"][1, j]][None], np.r_[z["b"][0, i], z["b"][1, j]][None], [1.0])
                else:
                    i = np.stack([rng.choice(3000, 300, replace=False) for _ in range(2)])
                    q = ratio(np.take_along_axis(z["a"], i, 1), np.take_along_axis(z["b"], i, 1), z["w"])
                p.append(q[0]), r.append(recommend(*q))
            return table1(np.array(p), r, y)                                                       # noqa: B023
        for nm, m, k in (("types unknown, 600 games", 600, "random"), ("types unknown, 600 games (300 if types change)", 300, "random"), ("300 games per type, as in the paper", 300, "strat")):
            rows.append(dict(set=NAME[w], pilot=nm, draws=1, **draw(np.random.default_rng(4), m, k)))
            M = pd.DataFrame([draw(np.random.default_rng([4, i]), m, k) for i in range(200)])
            rows.append(dict(set=NAME[w], pilot=nm, draws=200, **M.mean().to_dict(), accuracy_lo=M.accuracy.quantile(.025), accuracy_hi=M.accuracy.quantile(.975)))
    t = pd.DataFrame(rows)
    t.to_csv(AN / "e4.csv", index=False)
    print(t.round(3).to_string())


# ---------------------------------------------------------------- E5, E7
def diag(w):
    if w == "dev":
        return pd.DataFrame(D.configs("dev"))
    return pd.DataFrame([dict(c, **json.loads(str(load("pilot", w, c["id"])["diag"]))) for c in configs(w)]).assign(adv=D.measured(w))


def e5():
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    dv = diag("dev")
    X = lambda t: np.c_[np.stack([t.source == s for s in ("filter", "rules", "learned")], 1), np.stack([t.sched == s for s in ("stationary", "one", "random")], 1), t[["budget", "horizon", "notice", "scan", "expl", "drop", "q", "fixed"]]].astype(float)  # noqa: E731
    y = dv.adv.to_numpy()
    ridge, forest = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 4, 25))).fit(X(dv), y), RandomForestRegressor(1000, min_samples_leaf=3, random_state=0).fit(X(dv), y)
    k = (dv.promised * y).sum() / (dv.promised ** 2).sum()
    mean, maj = dv.groupby("source").adv.mean(), {s: pd.Series(cls(g.adv.to_numpy())).mode()[0] for s, g in dv.groupby("source")}
    print("development: majority class by model", maj, "scale of the model's own value", round(k, 3))
    rows = []
    for w in SETS:
        t = diag(w)
        M = {"always negligible": np.zeros(len(t)), "opponent model alone": t.source.map(mean).to_numpy(), "ridge on configuration": ridge.predict(X(t)), "forest on configuration": forest.predict(X(t)), "model's own value": k * t.promised.to_numpy(), "shadow score": D.SCALE * t.shadow.to_numpy()}
        for g in ("all", "rules", "filter", "learned"):
            i = np.ones(len(t), bool) if g == "all" else (t.source == g).to_numpy()
            for n, p in M.items():
                c, yy = cls(p) if n != "opponent model alone" else t.source.map(maj).to_numpy(), t.adv.to_numpy()
                tt = cls(yy)
                present = [q for q in ("benefit", "negligible", "harm") if (tt[i] == q).any()]
                rows.append(dict(set=NAME[w], group=g, n=int(i.sum()), predictor=n, accuracy=(c[i] == tt[i]).mean(), balanced=np.mean([(c[i][tt[i] == q] == q).mean() for q in present]), classes=len(present), spearman=spearmanr(p[i], yy[i])[0] if len(set(p[i])) > 1 else np.nan, harm_called_benefit=int(((c[i] == "benefit") & (tt[i] == "harm")).sum()), harms_found=int(((c[i] == "harm") & (tt[i] == "harm")).sum()), harms=int((tt[i] == "harm").sum())))
        ok = {n: (cls(p) if n != "opponent model alone" else t.source.map(maj).to_numpy()) == cls(t.adv.to_numpy()) for n, p in M.items()}
        for n in list(M)[:-1]:
            d = ok["shadow score"].astype(float) - ok[n]
            print(NAME[w], "accuracy of the shadow score minus", n, round(100 * d.mean(), 1), np.round(100 * boot(d), 1))
    t = pd.DataFrame(rows)
    t.to_csv(AN / "e5.csv", index=False)
    print(t.round(3).to_string())


def e7():
    dv = diag("dev")
    K = ["osc", "late", "kappa", "brier"]
    cut = {k: np.quantile(dv[k], [0, .2, .4, .6, .8]) for k in K[:3]} | {"brier": np.quantile(dv.brier, [.2, .4, .6, .8, 1])}
    def rule(t, c):
        base = (t.osc >= c[0]) & (t.kappa >= c[2])
        return np.where(base & (t.late >= c[1]) & (t.brier <= c[3]), "benefit", np.where(base & (t.brier > c[3]), "harm", "negligible"))
    best = max(((a, b, c, d) for a in cut["osc"] for b in cut["late"] for c in cut["kappa"] for d in cut["brier"]), key=lambda c: balanced(rule(dv, c), cls(dv.adv.to_numpy())))
    rows = []
    for w in ("dev",) + SETS:
        t = diag(w)
        c, y = rule(t, best), cls(t.adv.to_numpy())
        rows.append(dict(set=NAME.get(w, w), accuracy=(c == y).mean(), balanced=balanced(c, y), **{f"{a} called {b}": int(((y == a) & (c == b)).sum()) for a in ("benefit", "harm", "negligible") for b in ("benefit", "harm", "negligible")}, **dict(zip(K, best))))
    t = pd.DataFrame(rows)
    t.to_csv(AN / "e7.csv", index=False)
    print(t.round(3).T.to_string())


# ---------------------------------------------------------------- E6
def _e6(a):
    b, n, z = a
    from dtom.adapt.bank import Bank
    class S(G.RulesSource):
        def __init__(self, crit, p, s0, noise):
            self.b = Bank(crit, p, s0, n, *noise)
    r = G.run(P.ADAPT, lambda *x: S(*x), 60000, 2000, np.full((2000, 60), float(z)), b)
    return a, r["loss"]


def e6():
    R = dict(par(_e6, [(b, n, z) for n in (2048, 512, 128) for b in (1, 2) for z in (0, 1)]))
    rows, i = [], np.random.default_rng(0).integers(0, 2000, (10000, 2000))
    for b in (1, 2):
        f = lambda s: np.load(ROOT / f"results/v4/confirm/alloc/native-B{b}__{s}__adaptive.npz")["loss"].mean(0).astype(float)  # noqa: E731,B023
        for n in (128, 512, 2048):
            x, l = (R[b, n, 0] + R[b, n, 1]) / 2, f("learned")
            v, u = 1 - l[i].mean(1) / x[i].mean(1), 1 - x[i].mean(1) / f("rules")[i].mean(1)
            rows.append(dict(budget=b, particles=n, breaches=x.mean(), supervised=l.mean(), stored_128=f("rules").mean(), supervised_better=1 - l.mean() / x.mean(), lo=np.quantile(v, .025), hi=np.quantile(v, .975), gain_over_128=1 - x.mean() / f("rules").mean(), g_lo=np.quantile(u, .025), g_hi=np.quantile(u, .975)))
    t = pd.DataFrame(rows)
    t.to_csv(AN / "e6.csv", index=False)
    print(t.round(4).to_string())


if __name__ == "__main__":
    AN.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 330, "display.max_columns", 60, "display.max_rows", 300, "display.max_colwidth", 70)
    for x in sys.argv[1:]:
        print("=====", x, flush=True)
        globals()[x]()
