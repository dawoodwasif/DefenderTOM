"""V9 and a correction: the shift study with exact diagonal values, and with the prior of the paper (0.5) next to the prior that stage v3 used.

In stage v3 (Figure 5) BOTH sides were tuned on the old population: phi_0 for the static policy and the prior of phi for the adaptive one.
Stored outcomes only. Output: results/v7/analysis/shift_v3.csv (1,000 seeds, Figure 5) and shift_v4.csv (2,000 other seeds, prior 0.5 and tuned prior)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT, Q = ROOT / "results/v7/analysis", [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
GRID = [round(0.1 * i, 1) for i in range(11)]
PRI = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]


def cmp(a, f, B=10000):
    i = np.random.default_rng(0).integers(0, len(a), (B, len(a)))
    b = 1 - a[i].mean(1) / f[i].mean(1)
    return dict(adv=1 - a.mean() / f.mean(), lo=np.quantile(b, .025), hi=np.quantile(b, .975))


def v3():
    base = json.loads((ROOT / "results/v3/confirm/baselines.json").read_text())["alloc"]
    d, rows = ROOT / "results/v3/confirm/alloc", []
    for nm in ("native-B1", "native-B2"):
        L = lambda k: np.load(d / f"{nm}__rules__{k}.npz")["loss"]                                 # noqa: E731,B023
        mix = lambda k, q: (1 - q) * L(k)[0] + q * L(k)[1]                                         # noqa: E731,B023
        for qt in Q:
            for qd in Q:
                s, r = base[nm]["shift"][str(qt)], base[nm]["shift"][str(qd)]
                rows.append(dict(game=nm, qt=qt, qd=qd, static=s["fixed"], adaptive=s["adaptive"], retuned=r["fixed"], **cmp(mix(s["adaptive"], qd), mix(s["fixed"], qd)),
                                 **{"retuned_vs_adaptive_" + k: v for k, v in cmp(mix(r["fixed"], qd), mix(s["adaptive"], qd)).items()}, **{"half_" + k: v for k, v in cmp(mix("adaptive", qd), mix(s["fixed"], qd)).items()},
                                 **{"retuned_vs_half_" + k: v for k, v in cmp(mix(r["fixed"], qd), mix("adaptive", qd)).items()}))
    return pd.DataFrame(rows)


def v4():
    d, rows = ROOT / "results/v4/confirm", []
    for nm in ("native-B1", "native-B2"):
        T = {k: np.load(d / f"tune/{nm}__rules__{k}.npz")["loss"].mean(1) for k in [f"phi={x}" for x in GRID] + [f"prior={x}" for x in PRI]}
        L = lambda k: np.load(d / f"alloc/{nm}__rules__{k}.npz")["loss"]                           # noqa: E731,B023
        best = lambda q, p: min((k for k in T if k.startswith(p)), key=lambda k: (1 - q) * T[k][0] + q * T[k][1])  # noqa: E731,B023
        mix = lambda k, q: (1 - q) * L(k)[0] + q * L(k)[1]                                         # noqa: E731,B023
        for qt in Q:
            for qd in Q:
                f, p, r = best(qt, "phi="), best(qt, "prior="), best(qd, "phi=")
                rows.append(dict(game=nm, qt=qt, qd=qd, static=f, prior=p, retuned=r, **{"half_" + k: v for k, v in cmp(mix("adaptive", qd), mix(f, qd)).items()}, **{"tuned_" + k: v for k, v in cmp(mix(p, qd), mix(f, qd)).items()},
                                 **{"retuned_vs_half_" + k: v for k, v in cmp(mix(r, qd), mix("adaptive", qd)).items()}))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for n, t in (("shift_v3", v3()), ("shift_v4", v4())):
        t.to_csv(OUT / f"{n}.csv", index=False)
        s = t[((t.qt == .1) & (t.qd == .9)) | ((t.qt == .9) & (t.qd == .1)) | (t.qt == t.qd)]
        c = t.select_dtypes("number").columns.difference(["qt", "qd"])
        print(n), print(s.assign(**{k: (100 * s[k]).round(1) for k in c}).to_string(index=False))
        for g, x in t.groupby("game"):
            print(g, {k: (round(100 * x[k].min(), 1), round(100 * x[k].max(), 1)) for k in x if k.endswith("adv") or k == "adv"})
