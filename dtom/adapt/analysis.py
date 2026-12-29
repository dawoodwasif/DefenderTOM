"""Tables and tests of protocol v3. python -m dtom.adapt.analysis [explore|confirm]   (default: both). Figures: dtom.adapt.figures."""
import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

from ..stats import boot_ci, holm
from .confirm import CFG, GRID, OUT, cell, fingerprint

ROOT = Path(__file__).resolve().parents[2]
EXP, AN = ROOT / "results/v3/explore", ROOT / "results/v3/analysis"
FIX = [f"phi={x}" for x in GRID]
Q = CFG["populations"]


def compare(x, y, higher, nboot=10000):
    """x: adaptive, y: baseline, per seed. `adv` is the relative advantage of x, positive = better."""
    d = (x - y) if higher else (y - x)
    b = abs(y.mean()) or 1.0                    # YAWNING TITAN with blue first scores exactly 0
    lo, hi = boot_ci(d, nboot)
    sd = d.std(ddof=1)
    same = np.allclose(d, 0)
    s = np.random.default_rng(0).choice([-1.0, 1.0], (2000, len(d)))
    perm = 1.0 if same else (1 + (abs((s * d).mean(1)) >= abs(d.mean()) - 1e-15).sum()) / 2001
    return dict(n=len(d), adaptive=x.mean(), baseline=y.mean(), diff=d.mean(), lo=lo, hi=hi, adv=d.mean() / b, adv_lo=lo / b, adv_hi=hi / b, p=1.0 if same else float(st.ttest_1samp(d, 0).pvalue),
                p_perm=perm, dz=0.0 if same else d.mean() / sd, mde=2.8 * sd / len(d) ** 0.5 / b, episodes_changed=float((abs(d) > 1e-12).mean()))


def grade(a, lo, hi, mpe):
    if lo > 0:
        return "substantial gain" if a >= 0.05 else "gain" if a >= mpe else "slight gain"
    if hi < 0:
        return "harm" if a <= -mpe else "slight harm"
    return "negligible" if lo > -mpe and hi < mpe else "unclear"


# ------------------------------------------------------------------ stage 1
def explore():
    rows = []
    for w in ("filter", "rules", "ideal"):
        f = EXP / f"{w}.csv"
        if not f.exists():
            continue
        d, raw = pd.read_csv(f), np.load(EXP / f"{w}.npz")
        for (c, grp), g in d.groupby(["cell", "group"], sort=False):
            b = g.beliefs.iloc[0]
            get = lambda p, s="": np.mean([raw[k] for z in (0, 1) if (k := f"{c}#{b}#{p}#{z}{s}") in raw], 0)  # noqa: E731,B023
            bf = f"phi={g.best_fixed.iloc[0]}"
            m = g.groupby("policy")[["loss", "phi_brier", "phi_brier_late", "disagree_k", "disagree_half", "ms", "margin"]].mean()
            for e in ("switch", "v2", "bma", "tempered", "hedge", "adaptive", "hybrid_v2", "phi=0.5", "heuristic", "truth"):
                r = compare(get(e), get(bf), False, 2000)
                x = m.loc[e]
                rows.append(dict(environment="CAN-Alloc", beliefs=b, group=grp, budget=g.budget.iloc[0], horizon=g.horizon.iloc[0], noise=g.noise.iloc[0], schedule=g.sched.iloc[0],
                                 scan_alert=g.scan.iloc[0], exploit_alert=g.expl.iloc[0], notice=g.notice.iloc[0], population="50% responsive", estimator=e, best_fixed=bf, cell=c,
                                 **{k: r[k] for k in ("n", "adaptive", "baseline", "diff", "adv", "adv_lo", "adv_hi")}, grade=grade(r["adv"], r["adv_lo"], r["adv_hi"], 0.02),
                                 brier=x.phi_brier, brier_late=x.phi_brier_late, plan_differs_K1_K2=x.disagree_k, plan_differs_half=x.disagree_half, margin=x.margin, ms_per_episode=x.ms))
    t = pd.DataFrame(rows)
    # external environments
    for env, W, hi in (("decept", CFG["decept"]["tune_weights"], "ret"), ("yt", CFG["yt"]["tune_weights"], "gt"), ("gte", {"all": 1.0}, "U_D")):
        D = collections.defaultdict(dict)
        ms = collections.defaultdict(list)
        for line in open(EXP / f"{env}.jsonl", encoding="utf-8"):
            j = json.loads(line)
            if j["policy"] != "probe":
                D[j["cell"], j["block"], j["policy"], j["opp"]][j["seed"]] = (j["r"][hi], j["r"]["phi"][-1] if isinstance(j["r"]["phi"], list) else j["r"]["phi"])
                ms[j["cell"], j["policy"]].append(j["ms"])
        for c in sorted({k[0] for k in D}):
            v = lambda b, p: sum(w * np.array([D[c, b, p, o][s][0] for s in sorted(D[c, b, p, o])]) for o, w in W.items())  # noqa: E731,B023
            bf = max(FIX, key=lambda p: v("tune", p).mean())
            for p in sorted({k[2] for k in D if k[0] == c and k[1] == "explore"} - set(FIX) | {"phi=0.5"}):
                r = compare(v("explore", p), v("explore", bf), True, 2000)
                last = np.concatenate([[(x[1] - (o == "stealthy")) ** 2 for x in D[c, "explore", p, o].values()] for o in W]) if env != "gte" else np.array([np.nan])
                t = pd.concat([t, pd.DataFrame([dict(environment=env, beliefs="public rules", group=c, population="50% responsive" if env == "decept" else "native", estimator=p, best_fixed=bf, cell=c,
                                                     **{k: r[k] for k in ("n", "adaptive", "baseline", "diff", "adv", "adv_lo", "adv_hi")}, grade=grade(r["adv"], r["adv_lo"], r["adv_hi"], CFG["meaningful"][env]),
                                                     brier_late=last.mean(), ms_per_episode=np.mean(ms[c, p]))])], ignore_index=True)
    t.to_csv(AN / "exploratory_all.csv", index=False)
    # paired branches: one epoch with the estimator's plan instead of phi = 0.5, same history and random numbers
    rows = []
    for w in ("filter", "rules"):
        raw = np.load(EXP / f"{w}.npz")
        for k in raw.files:
            if "#watch-" in k:
                c, b, nm, z = k.split("#")
                x = raw[k]
                on = x[0] > 0
                ep = x[1].mean(1)
                lo, hi = boot_ci(ep, 2000)
                rows.append(dict(cell=c, beliefs=b, estimator=nm[6:], z=int(z), share_plan_changed=on.mean(), gain_per_change=x[1][on].mean() if on.any() else 0.0, gain_per_epoch=x[1].mean(), lo=lo, hi=hi,
                                 brier=((x[2] - int(z)) ** 2).mean()))
    pd.DataFrame(rows).to_csv(AN / "exploratory_branches.csv", index=False)
    # timing in DECEPT-RL
    rows = []
    for line in open(EXP / "decept.jsonl", encoding="utf-8"):
        j = json.loads(line)
        if j["policy"] == "probe":
            z = float(j["opp"] == "stealthy")
            rows += [dict(opponent=j["opp"], seed=j["seed"], move=i, k=x["k"], changes_plan=x["h"], stake=x["stake"], swing=x["swing"], phi_error=abs(j["r"]["phi"][i] - z), steps=j["r"]["steps"]) for i, x in enumerate(j["r"]["rows"])]
    p = pd.DataFrame(rows)
    p.to_csv(AN / "exploratory_decept_probe.csv", index=False)
    a = t[(t.estimator == "switch") & (t.environment == "CAN-Alloc")]
    print(a.groupby(["beliefs", "grade"]).size().unstack(fill_value=0))
    return t


# ------------------------------------------------------------------ stage 2
def load_alloc(nm, k, bl=None):
    f = OUT / "alloc" / f"{nm}__{bl or cell(nm)['beliefs']}__{k}.npz"
    z = np.load(f)
    assert str(z["protocol"]) == fingerprint(), f
    return z


def load_ext(env):
    D, ms = collections.defaultdict(dict), collections.defaultdict(list)
    f, ph = OUT / f"{env}.jsonl", fingerprint()
    if not f.exists():
        return D, ms
    key = {"decept": "ret", "gte": "U_D", "yt": "gt", "cage": "reward"}[env]
    for line in open(f, encoding="utf-8"):
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue
        if j["protocol"] == ph:
            for p in j["alias"]:
                D[j["cond"], p, j["opp"]][j["seed"]] = (j["r"][key], j["r"].get("phi"))
                ms[p].append(j["ms"])
    return D, ms


def ext_value(D, cond, p, W):
    s = sorted(set.intersection(*[set(D[cond, p, o]) for o in W]))
    return sum(w * np.array([D[cond, p, o][i][0] for i in s]) for o, w in W.items()), s


def confirm():
    base = json.loads((OUT / "baselines.json").read_text())
    rows, pop, reg, more = [], [], [], []
    MP = CFG["meaningful"]
    for nm in CFG["alloc"]["conditions"]:
        c, b = cell(nm), base["alloc"][nm]
        L = {k: load_alloc(nm, k)["loss"] for k in FIX + ["adaptive", "v2", "bma", "hedge", "truth", "heuristic", "none", "hybrid"]}
        M = {k: v.mean(0) for k, v in L.items()}
        for fam, y in (("Primary", b["condition"]), ("Hedge control", "phi=0.5"), ("Heuristic", "heuristic"), ("Env-tuned phi (B)", f"phi={base['alloc_env']}"), ("Global phi (A)", f"phi={base['global']}"),
                       ("K=1", "phi=0.0"), ("K=2", "phi=1.0"), ("v2 estimator", "v2"), ("Plain Bayes", "bma"), ("Expert aggregation", "hedge")):
            rows.append(dict(family=fam, environment="CAN-Alloc", condition=nm, native=bool(c.get("native")), expect=c["expect"], against=y, **compare(M["adaptive"], M[y], False)))
        rows.append(dict(family="Truth", environment="CAN-Alloc", condition=nm, native=bool(c.get("native")), expect=c["expect"], against=b["condition"], **compare(M["truth"], M[b["condition"]], False)))
        if c.get("sources"):
            s, f = b["any_source"]
            rows.append(dict(family="Any source", environment="CAN-Alloc", condition=nm, native=bool(c.get("native")), expect=c["expect"], against=f"{s} {f} (adaptive: {b['adaptive_source']})",
                             **compare(load_alloc(nm, "adaptive", b["adaptive_source"])["loss"].mean(0), load_alloc(nm, f, s)["loss"].mean(0), False)))
        z = load_alloc(nm, "adaptive")
        more.append(dict(condition=nm, brier_first=z["brier_t"].mean(0)[0], brier_mid=z["brier_t"].mean(0)[z["brier_t"].shape[1] // 2], brier_last=z["brier_t"].mean(0)[-1], plan_differs_K1_K2=z["dis_k"].mean(), plan_differs_half=z["dis_h"].mean(),
                         ms_adaptive=float(z["ms"]), ms_fixed=float(load_alloc(nm, b["condition"])["ms"]), breach_adaptive=z["breach"].mean(), breach_fixed=load_alloc(nm, b["condition"])["breach"].mean()))
        if c["sched"] == "stationary":
            hind = [min(FIX, key=lambda k: L[k][z].mean()) for z in (0, 1)]                # privileged: best phi per opponent type, in hindsight
            ref = [L[hind[z]][z].mean() for z in (0, 1)]
            for k, v in L.items():
                for q in Q:
                    x = (1 - q) * v[0] + q * v[1]
                    r = (1 - q) * ref[0] + q * ref[1]
                    pop.append(dict(condition=nm, policy=k, q=q, loss=x.mean(), se=x.std(ddof=1) / len(x) ** 0.5, regret=(x.mean() - r) / r))
        if c.get("shift"):
            for qt in Q:
                s = b["shift"][str(qt)]
                A, F = load_alloc(nm, s["adaptive"])["loss"], L[s["fixed"]]
                for qd in Q:
                    r = compare((1 - qd) * A[0] + qd * A[1], (1 - qd) * F[0] + qd * F[1], False, 10000 if {qt, qd} == {0.1, 0.9} else 200)
                    rows.append(dict(family="Shift" if {qt, qd} == {0.1, 0.9} else "Shift grid", environment="CAN-Alloc", condition=f"{nm}: tuned {qt:.0%}, deployed {qd:.0%}", native=True, expect="favourable" if {qt, qd} == {0.1, 0.9} else "",
                                     against=f"{s['fixed']} ({s['adaptive']})", qt=qt, qd=qd, **r))
    n_ms = {}
    for env, nice in (("decept", "DECEPT-RL"), ("gte", "GT-Engage"), ("yt", "YAWNING TITAN"), ("cage", "CAGE-4")):
        D, ms = load_ext(env)
        if not D:
            continue
        n_ms[nice] = {p: float(np.mean(v)) for p, v in ms.items()}
        groups = [(c, CFG[env]["tune_weights"], c) for c in sorted({k[0] for k in D})]
        if env == "yt":
            groups = [("native", CFG[env]["tune_weights"], "red first (3 networks)"), ("native", {o: 1 / 3 for o in CFG["yt"]["opponents"] if o.endswith("Blue_Red")}, "blue first (3 networks)")]
            groups += [("native", {o: 1.0}, o) for o in CFG["yt"]["opponents"][:3]]
        for cond, W, lab in groups:
            P = sorted({k[1] for k in D if k[0] == cond})
            V = {p: ext_value(D, cond, p, W)[0] for p in P}
            solo = env == "yt" and len(W) == 1
            for fam, y in (("Primary" if not solo else "By network", "tuned"), ("Hedge control" if not solo else "By network, phi=0.5", "phi=0.5"), ("Env-tuned phi (B)", "tuned"), ("Global phi (A)", "global"), ("K=1", "phi=0.0"), ("K=2", "phi=1.0"), ("v2 estimator", "v2"),
                           ("Plain Bayes", "bma"), ("Expert aggregation", "hedge"), ("No decoys", "none")):
                if y == "hedge":        # aggregation needs feedback on both plans, which only the CAN-Alloc code supplies; elsewhere it equals phi = 0.5
                    continue
                if y in V and len(V[y]) == len(V["adaptive"]):
                    rows.append(dict(family=fam, environment=nice, condition=lab, native=cond == "native", expect={"gte": "none"}.get(env, "none" if "blue" in lab else "neutral"),
                                     against=f"{y}" + (f" (phi={base[env]['conditions'].get(cond, base[env]['env'])})" if y == "tuned" else ""), **compare(V["adaptive"], V[y], True)))
            if "truth" in V:
                rows.append(dict(family="Truth", environment=nice, condition=lab, native=cond == "native", expect="", against="tuned", **compare(V["truth"], V["tuned"], True)))
            if "truth after 2" in V:
                rows.append(dict(family="Truth after two moves", environment=nice, condition=lab, native=True, expect="", against="tuned", **compare(V["truth after 2"], V["tuned"], True)))
            for p in P:
                for o in W:
                    x = np.array([D[cond, p, o][s][0] for s in sorted(D[cond, p, o])])
                    pop.append(dict(condition=f"{nice} {lab}", policy=p, opponent=o, loss=x.mean(), se=x.std(ddof=1) / len(x) ** 0.5))
    t = pd.DataFrame(rows)
    t["mpe"] = [MP[{"CAN-Alloc": "alloc", "DECEPT-RL": "decept", "GT-Engage": "gte", "YAWNING TITAN": "yt", "CAGE-4": "cage"}[e]] for e in t.environment]
    t["p_holm"] = np.nan
    for f in ("Primary", "Shift", "Hedge control", "Any source", "Heuristic"):
        i = t.family == f
        t.loc[i, "p_holm"] = holm(t[i].p.to_numpy())
    t["supported"] = (t.p_holm < 0.05) & (t.adv >= t.mpe)
    t["grade"] = [grade(r.adv, r.adv_lo, r.adv_hi, r.mpe) for r in t.itertuples()]
    t.to_csv(AN / "confirm_tests.csv", index=False)
    pd.DataFrame(pop).to_csv(AN / "confirm_populations.csv", index=False)
    pd.DataFrame(more).to_csv(AN / "confirm_mechanism.csv", index=False)
    (AN / "confirm_time_ms.json").write_text(json.dumps(n_ms, indent=1))
    return t


if __name__ == "__main__":
    AN.mkdir(parents=True, exist_ok=True)
    w = sys.argv[1] if len(sys.argv) > 1 else "both"
    if w in ("explore", "both"):
        explore()
    if w in ("confirm", "both"):
        x = confirm()
        with pd.option_context("display.width", 250, "display.max_rows", 300, "display.max_columns", 40, "display.max_colwidth", 60):
            print(x[x.family.isin(["Primary", "Shift", "Hedge control", "Any source"])][["family", "environment", "condition", "against", "n", "adaptive", "baseline", "adv", "adv_lo", "adv_hi", "p_holm", "mde", "grade", "supported"]].round(4).to_string())
