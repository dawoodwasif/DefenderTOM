"""Stage 1 in the external environments. Exploration seeds: tuning 710000+, exploration 720000+.

python -m dtom.adapt.explore_ext decept | gte | yt        (each in its own Python environment, see envs/)
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dtom" / "ext"))
OUT = ROOT / "results" / "v3" / "explore"
GRID = [round(0.1 * i, 1) for i in range(11)]
CAND = {f"bma prior={p}": dict(kind="bayes", prior=p) for p in (0.1, 0.25, 0.5, 0.75, 0.9)}
CAND["tempered"] = dict(kind="bayes", lam=0.5)
CAND["switch"] = dict(kind="switch", hazard=0.02)
_c = {}


def one(j):
    t0 = time.time()
    if j["env"] == "decept":
        from . import decept as D
        o, phi, rows, rew = D.episode(j["opp"], j["spec"], j["seed"], j.get("horizon", 30), j.get("cost", 0.2), j.get("delay", 0), j.get("prior", 0.5), j.get("probe", False))
        r = dict(o, phi=phi, rows=rows, rew=[round(x, 3) for x in rew])
    elif j["env"] == "gte":
        from . import ext
        o, rows = ext.gte_episode(j["spec"], j["seed"], {int(k): v for k, v in j.get("force", {}).items()}, j.get("probe", False))
        r = dict(o, rows=rows)
        if j.get("probe"):                       # paired branches: replay the same game with one action replaced
            r["branch"] = []
            for x in rows:
                for nm in ("k1", "k2"):
                    if x[nm] != x["take"]:
                        r["branch"].append((x["t"], nm, ext.gte_episode(j["spec"], j["seed"], {x["t"]: x[nm]})[0]["U_D"] - o["U_D"]))
    else:
        from . import ext
        from ..ext import yt
        if j["opp"] not in _c:
            net, order = j["opp"].split("_", 1)
            _c[j["opp"]] = yt.setup(net.rstrip("0123456789"), int("".join(x for x in net if x.isdigit())), order)
        o, phi = ext.yt_episode(_c[j["opp"]], j["spec"], j["seed"])
        r = dict(gt=float(o["gt"]), phi=phi)
    return dict(j, r=r, ms=1000 * (time.time() - t0))


def jobs(env):
    J, pol = [], {**{f"phi={f}": f for f in GRID}, **CAND}
    if env == "decept":
        ops = ("shortest", "random", "stealthy")
        for cell, x in (("native", {}), ("cost 0.05", dict(cost=0.05)), ("cost 0.5", dict(cost=0.5)), ("cost 1.0", dict(cost=1.0)), ("horizon 10", dict(horizon=10))):
            for o in ops:
                for k, s in pol.items():
                    J += [dict(env=env, cell=cell, block=b, opp=o, policy=k, spec=s, seed=s0 + i, **x) for b, s0, n in (("tune", 710000, 100), ("explore", 720000, 150)) for i in range(n)]
                for d in (0, 1, 2, 3, 5) if cell == "native" else (0,):
                    J += [dict(env=env, cell=cell, block="explore", opp=o, policy=f"truth after {d}", spec="truth", delay=d, seed=720000 + i, **x) for i in range(150)]
                if cell == "native":
                    J += [dict(env=env, cell=cell, block="explore", opp=o, policy="probe", spec=CAND["bma prior=0.5"], probe=True, seed=720000 + i) for i in range(150)]
    elif env == "gte":
        for k, s in {**pol, "k1": "k1"}.items():
            J += [dict(env=env, cell="native", block=b, opp="all", policy=k, spec=s, seed=s0 + i) for b, s0, n in (("tune", 710000, 200), ("explore", 720000, 400)) for i in range(n)]
        J += [dict(env=env, cell="native", block="explore", opp="all", policy="probe", spec=0.5, probe=True, seed=720000 + i) for i in range(400)]
    else:
        for o in ("linear5_Red_Blue", "linear10_Red_Blue", "diamond4_Red_Blue"):
            for k, s in pol.items():
                J += [dict(env=env, cell="native", block=b, opp=o, policy=k, spec=s, seed=s0 + i) for b, s0, n in (("tune", 710000, 50), ("explore", 720000, 60)) for i in range(n)]
    J.sort(key=lambda j: (j["opp"], j["seed"]))
    return J


def main(env, workers=2):
    OUT.mkdir(parents=True, exist_ok=True)
    J, t0 = jobs(env), time.time()
    with ProcessPoolExecutor(workers) as ex, open(OUT / f"{env}.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(ex.map(one, J, chunksize=20), 1):
            f.write(json.dumps(r, default=float) + "\n")
            if i % 3000 == 0 or i == len(J):
                print(f"{i}/{len(J)} {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2)
