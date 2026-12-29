"""Development runs of protocol v4 (exploration seeds, never used again). Everything here was done before the freeze.

python -m dtom.robust.explore sources       all belief sources in the development conditions -> results/v4/explore/sources.csv
python -m dtom.robust.explore predict       E3: 60 development configurations -> predict_dev2.jsonl
python -m dtom.robust.explore decept        E3 in DECEPT-RL: 8 development configurations (its own environment) -> predict_dev_decept.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import game as G
from . import predict as P
from .confirm import CFG, ROOT

OUT = ROOT / "results" / "v4" / "explore"
COND = {"native-B1": dict(budget=1), "native-B2": {}, "long-B2": dict(prm=dict(horizon=240)), "notice-B2": dict(prm=dict(notice=1.0)), "rare-notice-B2": dict(prm=dict(notice=0.1)), "lost-alerts-B2": dict(noise=(0.6, 0.05)),
        "clear-alerts-B2": dict(prm=dict(alert_scan=0.9, alert_exploit=0.95)), "other-rule-B2": dict(prm=dict(temperature=0.4), believed={})}


def source_cell(a):
    nm, src, E = a
    c = COND[nm]
    p, q = G.params(**c.get("prm", {})), G.params(**c.get("believed", c.get("prm", {})))
    pol = {f"phi={f}": f for f in (0.0, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)} | dict(adaptive=P.ADAPT, truth="truth")
    R = {k: [G.run(v, src, 6000, E, np.full((E, p.horizon), float(z)), c.get("budget", 2), c.get("noise", (0.0, 0.0)), p, q) for z in (0, 1)] for k, v in pol.items()}
    L = {k: float(np.mean([x["loss"].mean() for x in r])) for k, r in R.items()}
    e = [x["trace"]["phi"][:, -1] for x in R["adaptive"]]
    return dict(condition=nm, source=src, episodes=E, **L, advantage=1 - L["adaptive"] / min(v for k, v in L.items() if k.startswith("phi=")), auc=float((e[1][:, None] > e[0]).mean() + 0.5 * (e[1][:, None] == e[0]).mean()))


def predict_cell(i):
    c = P.draw_config(i, 11)
    r = P.pilot(c, (6000, 300), (6300, 300))
    return dict(r, **P.outcome(c, r["fixed"], 30300, 600))


def main(what):
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(2) as ex:
        if what == "sources":
            t = pd.DataFrame(ex.map(source_cell, [(c, s, 600 if c.startswith("native") else 400) for c in COND for s in CFG["alloc"]["sources"]]))
            t.to_csv(OUT / "sources.csv", index=False)
            print(t.round(3).to_string())
        elif what == "predict":
            (OUT / "predict_dev2.jsonl").write_text("\n".join(P.dumps(r) for r in ex.map(predict_cell, range(60))) + "\n")
        else:
            from . import confirm as C
            W, out = CFG["decept"]["weights"], []
            for i in range(8):
                r = np.random.default_rng([11, 77, i])
                c = dict(id=i, source=str(r.choice(["rules", "learned"])), cost=round(float(r.uniform(0.05, 1.5)), 2), horizon=int(r.choice([10, 20, 30])))
                b = dict(cond=i, cost=c["cost"], horizon=c["horizon"], source=c["source"])
                def mean(spec, s0, n):
                    x = [q["ret"] for q in ex.map(C.one_decept, [dict(b, opp=o, policy="x", spec=spec, seed=s0 + s) for o in W for s in range(n)], chunksize=20)]          # noqa: B023
                    return np.array(list(W.values())) @ np.array(x).reshape(3, -1)
                fx = max((0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0), key=lambda f: mean(f, 711000, 40).mean())                                                          # noqa: B023
                x = sum(W[o] * np.array(list(ex.map(C._decept_shadow, [(c, fx, o, 712000 + s) for s in range(60)], chunksize=10))).mean(0) for o in W)
                v = mean(CFG["estimator"], 713000, 100), mean(fx, 713000, 100)
                d = v[0] - v[1]
                out.append(dict(c, fixed=fx, model=x[0] / abs(x[2]), kappa=x[1], adv=d.mean() / abs(v[1].mean()), se=d.std() / 10 / abs(v[1].mean())))
            (OUT / "predict_dev_decept.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1])
