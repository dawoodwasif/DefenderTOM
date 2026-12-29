"""Stage 1 (exploratory). CAN-Alloc sweeps for H1 to H6. Every cell is written, whatever it shows.

python -m dtom.adapt.explore filter     all sweeps with the v2 filter's beliefs (rough idea of the attacker)
python -m dtom.adapt.explore rules      all sweeps with beliefs from the published attacker rules
python -m dtom.adapt.explore ideal      base cells with the attacker's own next-target distribution (privileged, diagnostic)
Seeds: tuning 6000-6299, exploration 30000-30299. Neither block is used again.
Within a cell: the best fixed phi (11 candidates) and the best adaptive setting (12 candidates) are both chosen on the
tuning seeds with a 50% responsive population, then compared on the exploration seeds.
"""
import hashlib
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import alloc as A

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "v3" / "explore"
TUNE, EXPL, N = 6000, 30000, 300
GRID = [round(0.1 * i, 1) for i in range(11)]
CAND = [dict(kind=k, prior=p, **x) for p in (0.3, 0.5, 0.7, 0.85) for k, x in (("bayes", dict(keep=0.8)), ("bayes", dict(keep=1.0)), ("switch", dict(hazard=0.02)))]
NAMED = {"v2": dict(kind="bayes", keep=0.8), "bma": dict(kind="bayes", keep=1.0), "tempered": dict(kind="bayes", keep=1.0, lam=0.5),
         "switch": dict(kind="switch", hazard=0.02), "hedge": dict(kind="hedge", eta=0.5)}
PRIORS = {f"prior={p}": dict(kind="bayes", keep=1.0, prior=p) for p in (0.1, 0.25, 0.5, 0.75, 0.9)}


def cells(which):
    B = dict(budget=1, horizon=60, noise=(0.0, 0.0), sched="stationary", scan=0.35, expl=0.6, notice=0.5, group="base")
    out = []
    for b in (1, 2):
        out.append(dict(B, budget=b))
    if which == "ideal":
        return out + [dict(B, budget=b, horizon=240, group="H3 horizon") for b in (1, 2)]
    out.append(dict(B, budget=3, group="H5 budget"))
    out += [dict(B, budget=b, horizon=h, group="H3 horizon") for b in (1, 2) for h in ((30, 120, 240, 480) if which == "filter" else (30, 120, 240))]
    out += [dict(B, budget=b, noise=x, group="H4 observation") for b in (1, 2) for x in ((0.3, 0.02), (0.6, 0.05), (0.9, 0.1))]
    out += [dict(B, budget=b, scan=s, expl=e, group="H4 observation") for b in (1, 2) for s, e in ((0.6, 0.8), (0.9, 0.95))]
    out += [dict(B, budget=b, notice=x, group="H4 notice") for b in (1, 2) for x in (0.1, 1.0)]
    out += [dict(B, budget=b, horizon=h, sched=s, group="H2 change") for b in (1, 2) for h in (60, 240) for s in ("one", "multiple", "random", "gradual")]
    out += [dict(B, budget=2, scan=0.9, expl=0.95, horizon=240, group="H4 x H3")]
    return out


def label(c):
    return "|".join(str(c[k]) for k in ("budget", "horizon", "noise", "sched", "scan", "expl", "notice"))


def play(c, pol, s0, n, beliefs, trace=False, q=0.5, watch=None):
    """Per-episode results under Z = 0 and Z = 1, or under the schedule."""
    p = A.params(horizon=c["horizon"], alert_scan=c["scan"], alert_exploit=c["expl"], notice=c["notice"])
    Zs = [np.zeros((n, c["horizon"])), np.ones((n, c["horizon"]))] if c["sched"] == "stationary" else [A.schedule(c["sched"], s0, n, c["horizon"], q)]
    return [A.run(pol, s0, n, Z, c["budget"], c["noise"], p, beliefs=beliefs, trace=trace, watch=watch) for Z in Zs]


def one(a):
    c, beliefs, n = a
    t0, rows, raw = time.time(), [], {}
    lab = label(c)
    keepf = OUT / "cells" / f"{beliefs}_{hashlib.md5((lab + c['group']).encode()).hexdigest()[:10]}.pkl"     # an interrupted sweep continues here
    if keepf.exists():
        return pickle.loads(keepf.read_bytes())
    mean = lambda rs, k="loss": np.mean([r[k].mean() for r in rs])  # noqa: E731
    tune_f = {f: mean(play(c, dict(phi=f), TUNE, n, beliefs)) for f in GRID}
    best_f = min(tune_f, key=tune_f.get)
    tune_a = [mean(play(c, dict(phi=s), TUNE, n, beliefs)) for s in CAND]
    best_a = CAND[int(np.argmin(tune_a))]
    pols = {f"phi={f}": dict(phi=f) for f in GRID}
    pols.update({k: dict(phi=v) for k, v in NAMED.items()})
    pols.update(adaptive=dict(phi=best_a), truth=dict(phi="truth"), heuristic="heuristic", none="none", hybrid_v2=dict(phi=NAMED["v2"], gate=0.25))
    base = c["group"] == "base" or c["group"] == "H3 horizon" and c["horizon"] == 240
    if base:
        pols.update({k: dict(phi=v) for k, v in PRIORS.items()})
        pols.update({f"cand{i}": dict(phi=v) for i, v in enumerate(CAND)})
    R = {}
    for k, pol in pols.items():
        t1 = time.time()
        R[k] = play(c, pol, EXPL, n, beliefs, trace=True)
        sec = (time.time() - t1) / (n * len(R[k]))
        for z, r in enumerate(R[k]):
            d = dict(cell=lab, beliefs=beliefs, **{x: str(c[x]) if x == "noise" else c[x] for x in c}, policy=k, z=z if c["sched"] == "stationary" else -1, n=n,
                     loss=r["loss"].mean(), loss_se=r["loss"].std(ddof=1) / n ** 0.5, breach=r["breach"].mean(), ms=1000 * sec,
                     tune_loss=str([round(x, 4) for x in tune_f.values()] + [round(x, 4) for x in tune_a]), best_fixed=best_f, adaptive_setting=str(best_a), tune_fixed=tune_f[best_f], tune_adaptive=min(tune_a))
            if isinstance(pol, dict):
                zt = r["z_t"]
                late = slice(zt.shape[1] // 2, None)
                d.update(phi_brier=((r["phi_t"] - zt) ** 2).mean(), phi_brier_late=((r["phi_t"][:, late] - zt[:, late]) ** 2).mean(), phi_final=r["phi_t"][:, -1].mean(),
                         disagree_k=r["dis_k_t"].mean(), disagree_half=r["dis_h_t"].mean(), margin=r["margin_t"].mean())
            rows.append(d)
            raw[f"{lab}#{beliefs}#{k}#{z}"] = r["loss"].astype(np.float32)
            raw[f"{lab}#{beliefs}#{k}#{z}#breach"] = r["breach"].astype(np.float32)
            if isinstance(pol, dict):
                raw[f"{lab}#{beliefs}#{k}#{z}#t"] = np.stack([r["loss_t"].mean(0), r["phi_t"].mean(0), r["z_t"].mean(0), ((r["phi_t"] - r["z_t"]) ** 2).mean(0), r["dis_k_t"].mean(0)]).astype(np.float32)
    if base or c["group"].startswith("H4"):
        for z, r in enumerate(play(c, dict(phi=0.5), EXPL, n, beliefs, trace=True, watch={"K=1": 0.0, "K=2": 1.0, "bma": NAMED["bma"], "adaptive": best_a, "truth": "truth"})):
            for k, w in r["watch"].items():
                raw[f"{lab}#{beliefs}#watch-{k}#{z}"] = np.stack([w["diff"], w["gain"], w["phi"]]).astype(np.float32)
    keepf.parent.mkdir(parents=True, exist_ok=True)
    keepf.write_bytes(pickle.dumps((lab, rows, raw, time.time() - t0)))
    return lab, rows, raw, time.time() - t0


def boot(x, n=4000):
    i = np.random.default_rng(0).integers(0, len(x), (n, len(x)))
    return np.quantile(x[i].mean(1), [0.025, 0.975])


def main(which):
    OUT.mkdir(parents=True, exist_ok=True)
    beliefs, n = {"ideal": "exact"}.get(which, which), N
    C = cells(which)
    rows, raw, t0 = [], {}, time.time()
    with ProcessPoolExecutor(2) as ex:
        for i, (lab, r, w, s) in enumerate(ex.map(one, [(c, beliefs, n) for c in C])):
            rows += r
            raw.update(w)
            print(f"{i + 1}/{len(C)} {lab} {s:.0f}s  total {(time.time() - t0) / 60:.1f} min", flush=True)
            pd.DataFrame(rows).to_csv(OUT / f"{which}.csv", index=False)
    np.savez_compressed(OUT / f"{which}.npz", **raw)


if __name__ == "__main__":
    main(sys.argv[1])
