"""Statistics of protocol v4. python -m dtom.robust.analysis   -> results/v4/analysis/*.csv"""
import json

import numpy as np
import pandas as pd
from scipy import stats as st

from ..adapt.analysis import compare, grade
from ..stats import holm
from .confirm import CFG, GRID, OUT, ROOT, cell, fingerprint, read_decept, value
from .static import pick

AN = ROOT / "results" / "v4" / "analysis"
FIX = [f"phi={x}" for x in GRID]
Q = CFG["populations"]
MPE = CFG["meaningful"]["alloc"]
SRC = {"rules": "known rule", "filter": "rough filter", "learned": "learned", "learnedvis": "learned, visible labels", "learnedvar": "learned, varied training", "learnedimp": "learned, no phi"}


def load(nm, src, k, block="alloc"):
    z = np.load(OUT / block / f"{nm}__{src}__{k}.npz")
    assert str(z["protocol"]) == fingerprint(), (nm, src, k)
    return z


def tuned(nm, src, names=FIX, q=0.5):
    """Policy with the smallest mean loss on the tuning seeds."""
    L = {k: load(nm, src, k, "tune")["loss"].mean(1) for k in names}
    return min(L, key=lambda k: (1 - q) * L[k][0] + q * L[k][-1])


def tests(rows, family):
    t = pd.DataFrame(rows)
    for f in family:
        i = t.family == f
        t.loc[i, "p_holm"] = holm(t[i].p.to_numpy())
    t["grade"] = [grade(r.adv, r.adv_lo, r.adv_hi, r.mpe) for r in t.itertuples()]
    t["supported"] = (t.p_holm < 0.05) & (t.adv >= t.mpe)
    return t


def e1():
    rows, acc = [], []
    for nm, c in CFG["alloc"]["conditions"].items():
        M = lambda s, k: load(nm, s, k)["loss"].mean(0).astype(float)  # noqa: E731,B023
        for s in ("learned", "learnedvis", "learnedvar", "rules", "filter"):
            b = tuned(nm, s)
            x = M(s, "adaptive")
            for fam, y in (("tuned phi", b), ("phi=0.5", "phi=0.5"), ("K=1", "phi=0.0"), ("K=2", "phi=1.0"), ("plain Bayes", "bma")):
                rows.append(dict(family=f"{s}: {fam}", condition=nm, native=bool(c.get("native")), source=s, against=y, mpe=MPE, **compare(x, M(s, y), False)))
            rows.append(dict(family=f"{s}: truth", condition=nm, native=bool(c.get("native")), source=s, against=b, mpe=MPE, **compare(M(s, "truth"), M(s, b), False)))
            z = load(nm, s, "adaptive")
            e = z["phi_end"]
            auc = ((e[1][:, None] > e[0][None]).mean() + 0.5 * (e[1][:, None] == e[0][None]).mean()) if len(e) == 2 else np.nan
            acc.append(dict(condition=nm, source=s, tuned=b, brier=z["brier_t"].mean(), auc=auc, plan_differs_K1_K2=z["dis_k"].mean(), top1=z["top1"].mean() if "top1" in z else np.nan, ms=float(z["ms"]),
                            **{k: M(s, v).mean() for k, v in (("loss_adaptive", "adaptive"), ("loss_tuned", b), ("loss_K1", "phi=0.0"), ("loss_K2", "phi=1.0"), ("loss_half", "phi=0.5"), ("loss_truth", "truth"))}))
        a = M("learned", "adaptive")
        for fam, y in (("learned vs known rule", M("rules", "adaptive")), ("learned vs rough filter", M("filter", "adaptive")), ("learned vs learned without phi", M("learnedimp", "implicit")), ("learned vs heuristic", M("none", "heuristic")),
                       ("nominal vs varied training", M("learnedvar", "adaptive")), ("true labels vs visible labels", M("learnedvis", "adaptive")), ("learned vs no decoys", M("none", "none"))):
            rows.append(dict(family=fam, condition=nm, native=bool(c.get("native")), source="learned", against="adaptive", mpe=MPE, **compare(a, y, False)))
        acc.append(dict(condition=nm, source="learnedimp", loss_adaptive=M("learnedimp", "implicit").mean()))
    t = tests(rows, ["learned: tuned phi", "learned: phi=0.5", "learnedvis: tuned phi", "learnedvar: tuned phi", "learned vs known rule", "learned vs learned without phi", "learned vs heuristic"])
    t.to_csv(AN / "e1_tests.csv", index=False)
    pd.DataFrame(acc).to_csv(AN / "e1_accuracy.csv", index=False)
    return t


RULES = ("tuned", "half", "uniform", "minimax", "regret", "mixed")


def e2(nboot=4000):
    """Static rules and the adaptive method over all populations. Everything is chosen on tuning seeds."""
    rows, chosen, T, R = [], [], [], np.random.default_rng(0)
    pri = [f"prior={p}" for p in CFG["priors"]]
    for nm, c in CFG["alloc"]["conditions"].items():
        if not c.get("shift"):
            continue
        for s in ("rules", "learned"):
            Mt = {k: load(nm, s, k, "tune")["loss"].mean(1).astype(float) for k in FIX + pri}
            F, A = {k: Mt[k] for k in FIX}, {k: Mt[k] for k in pri}
            E = {k: load(nm, s, k)["loss"].astype(float) for k in FIX + pri + ["adaptive"]}
            E["implicit"] = load(nm, "learnedimp", "implicit")["loss"].astype(float)
            ref = [min(FIX, key=lambda k: E[k][z].mean()) for z in (0, 1)]                                  # noqa: B023 best fixed phi per kind in hindsight: the reference of regret, the same for all
            P = {}
            for r in RULES:
                for q in (Q if r == "tuned" else [0.5]):
                    P[r, q] = {"phi=0.5": 1.0} if r == "half" else pick(F, r, q)
            P["adaptive", 0.5] = {"adaptive": 1.0}
            for q in Q:
                P["adaptive tuned", q] = pick(A, "tuned", q)
            P["adaptive regret", 0.5] = pick(A, "regret")
            P["implicit", 0.5] = {"implicit": 1.0}
            L = {k: sum(w * E[x] for x, w in v.items()) for k, v in P.items()}                              # [kind, seed]
            r0 = np.array([E[ref[z]][z].mean() for z in (0, 1)])
            for (r, qt), l in L.items():
                m = l.mean(1)
                chosen.append(dict(condition=nm, source=s, rule=r, tuned_at=qt, policy=json.dumps({k: round(v, 3) for k, v in P[r, qt].items()})))
                for qd in Q:
                    v, b = (1 - qd) * m[0] + qd * m[1], min((1 - qd) * E[k][0].mean() + qd * E[k][1].mean() for k in FIX)
                    rows.append(dict(condition=nm, source=s, rule=r, tuned_at=qt, deployed_at=qd, loss=v, regret=v / b - 1))
            # tests: expected loss over all populations (= 50%), and the worst population's regret
            i = R.integers(0, l.shape[1], (nboot, l.shape[1]))
            def worst(l):
                return max(l.mean(1) / r0 - 1), (l[:, i].mean(2) / r0[:, None] - 1).max(0)                    # noqa: B023
            wa, ba = worst(L["adaptive", 0.5])
            for r, qt in [("tuned", 0.1), ("tuned", 0.9), ("half", 0.5), ("uniform", 0.5), ("minimax", 0.5), ("regret", 0.5), ("mixed", 0.5), ("implicit", 0.5)]:
                l = L[r, qt]
                T.append(dict(family="expected loss", condition=nm, source=s, against=r + (f" at {qt:.0%}" if r == "tuned" else ""), mpe=MPE, **compare(L["adaptive", 0.5].mean(0), l.mean(0), False)))
                w, b = worst(l)
                d = b - ba
                lo, hi = np.quantile(d, [0.025, 0.975])
                p = 1.0 if np.allclose(d, 0) else float(2 * st.norm.sf(abs(w - wa) / d.std()))
                T.append(dict(family="worst-case regret", condition=nm, source=s, against=r + (f" at {qt:.0%}" if r == "tuned" else ""), mpe=MPE, n=l.shape[1], adaptive=wa, baseline=w, diff=w - wa, adv=w - wa, adv_lo=lo, adv_hi=hi, p=p, mde=2.8 * d.std()))
    t = pd.DataFrame(T)
    t["primary"] = t.against == "regret"
    for f in t.family.unique():
        for pr in (True, False):
            i = (t.family == f) & (t.primary == pr)
            t.loc[i, "p_holm"] = holm(t[i].p.to_numpy())
    t["grade"] = [grade(r.adv, r.adv_lo, r.adv_hi, r.mpe) for r in t.itertuples()]
    t["supported"] = (t.p_holm < 0.05) & (t.adv >= t.mpe)
    d = pd.DataFrame(rows)
    d.to_csv(AN / "e2_grid.csv", index=False)
    pd.DataFrame(chosen).to_csv(AN / "e2_chosen.csv", index=False)
    t.to_csv(AN / "e2_tests.csv", index=False)
    s = []
    for (nm, sr, r), g in d.groupby(["condition", "source", "rule"], sort=False):
        diag = g[(g.tuned_at == g.deployed_at)] if r in ("tuned", "adaptive tuned") else g
        s.append(dict(condition=nm, source=sr, rule=r, mean_loss=g.loss.mean(), worst_loss=g.loss.max(), mean_regret=g.regret.mean(), worst_regret=g.regret.max(), matched_regret=diag.regret.mean(), shift_cost=g.regret.mean() - diag.regret.mean()))
    pd.DataFrame(s).to_csv(AN / "e2_summary.csv", index=False)
    return t


CLS = ["benefit", "negligible", "harm"]


def e3(pred=None, out=None, name="e3", tau=0.02):
    pred = pred or json.loads((OUT / "predictions.json").read_text())["rows"]
    out = out or json.loads((OUT / "outcomes.json").read_text())["rows"]
    d = pd.DataFrame(pred).merge(pd.DataFrame(out), on="id")
    d["lo"], d["hi"] = d.adv - 1.96 * d.se, d.adv + 1.96 * d.se
    d["truth"] = np.where(d.adv >= tau, "benefit", np.where(d.adv <= -tau, "harm", "negligible"))
    d["sure"] = ((d.lo > tau) | (d.hi < -tau) | ((d.lo > -tau) & (d.hi < tau)))
    d.to_csv(AN / f"{name}_configs.csv", index=False)
    rows, rng = [], np.random.default_rng(0)
    for k in [x for x in ("predicted", "model", "promised", "kappa", "osc", "brier", "late") if x in d]:
        x, y = d[k].to_numpy(), d.adv.to_numpy()
        b = [st.spearmanr(x[i], y[i])[0] for i in (rng.integers(0, len(d), len(d)) for _ in range(2000)) if np.ptp(x[i]) > 0]
        pos, neg, bad = y >= tau, y < tau, y <= -tau
        s = -1 if k == "brier" else 1
        auc = lambda a, c: float((a[:, None] > c).mean() + 0.5 * (a[:, None] == c).mean()) if len(a) and len(c) else np.nan  # noqa: E731
        rows.append(dict(predictor=k, spearman=st.spearmanr(x, y)[0], lo=np.nanquantile(b, .025), hi=np.nanquantile(b, .975), auc_benefit=auc(s * x[pos], s * x[neg]), auc_harm=auc(-s * x[bad], -s * x[~bad])))
    r = pd.DataFrame(rows)
    r.to_csv(AN / f"{name}_predictors.csv", index=False)
    m = pd.crosstab(pd.Categorical(d["class"], CLS), pd.Categorical(d.truth, CLS), dropna=False)
    m.to_csv(AN / f"{name}_confusion.csv")
    slope = float((d.predicted * d.adv).sum() / (d.predicted ** 2).sum())
    s = dict(configs=len(d), accuracy=float((d["class"] == d.truth).mean()), always_most_common=float(d.truth.value_counts(normalize=True).max()), opposite=int(((d["class"] == "benefit") & (d.truth == "harm") | (d["class"] == "harm") & (d.truth == "benefit")).sum()),
             mean_abs_error=float((d.predicted - d.adv).abs().mean()), mean_abs_error_zero=float(d.adv.abs().mean()), slope=slope, sure=int(d.sure.sum()), accuracy_sure=float((d["class"] == d.truth)[d.sure].mean()) if d.sure.any() else None,
             gain_always=float(d.adv.mean()), gain_when_predicted=float(np.where(d["class"] == "harm", 0, d.adv).mean()), gain_only_benefit=float(np.where(d["class"] == "benefit", d.adv, 0).mean()), gain_oracle=float(np.maximum(d.adv, 0).mean()))
    (AN / f"{name}_summary.json").write_text(json.dumps(s, indent=1))
    return r, m, s


def decept():
    D, rows = read_decept(OUT / "decept.jsonl", fingerprint()), []
    Dt = read_decept(OUT / "decept_tune.jsonl", fingerprint())
    for c in CFG["decept"]["conditions"]:
        V = {}
        for s in CFG["decept"]["sources"]:
            b = max(FIX, key=lambda f: value(Dt, c, s, f).mean())                                           # noqa: B023
            V[s] = value(D, c, s, "adaptive")
            for fam, y in (("tuned phi", b), ("phi=0.5", "phi=0.5"), ("K=1", "phi=0.0"), ("K=2", "phi=1.0")):
                rows.append(dict(family=f"{s}: {fam}", condition=c, source=s, against=y, mpe=.02, **compare(V[s], value(D, c, s, y), True)))
            rows.append(dict(family=f"{s}: truth", condition=c, source=s, against=b, mpe=.02, **compare(value(D, c, s, "truth"), value(D, c, s, b), True)))
        rows.append(dict(family="learned vs known rule", condition=c, source="learned", against="adaptive", mpe=.02, **compare(V["learned"], V["rules"], True)))
    t = tests(rows, ["learned: tuned phi", "learned vs known rule"])
    t.to_csv(AN / "e1_decept.csv", index=False)
    return t


def main():
    AN.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_columns", 30)
    c = ["family", "condition", "against", "adaptive", "baseline", "adv", "adv_lo", "adv_hi", "p_holm", "mde", "grade", "supported"]
    t = e1()
    print(t[t.p_holm.notna() | t.family.isin(["rules: tuned phi", "filter: tuned phi"])][c].round(4).to_string())
    t = e2()
    print(t[["source"] + c].round(4).to_string())
    print(pd.read_csv(AN / "e2_summary.csv").round(4).to_string())
    if (OUT / "outcomes.json").exists():
        print(*e3(), sep="\n")
    if (OUT / "decept.jsonl").exists():
        print(decept()[c].round(4).to_string())
    if (OUT / "decept_outcomes.json").exists():
        print(*e3(json.loads((OUT / "decept_predictions.json").read_text())["rows"], json.loads((OUT / "decept_outcomes.json").read_text())["rows"], "e3_decept"), sep="\n")


if __name__ == "__main__":
    main()
