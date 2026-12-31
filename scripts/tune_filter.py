"""Calibrates the CAGE-4 filter's hazard constants on tuning seeds, so that B3 is a strong baseline.

Many filters watch the same episodes (heuristic policy). The criterion is the summed Brier score of
the attack forecast, the map belief and the awareness belief over the official and avoider attackers.
"""
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

GRID = list(itertools.product((0.0005, 0.001, 0.002, 0.004), (0.5, 1.0, 2.0, 4.0), (0.01, 0.03, 0.06, 0.12), (0.01, 0.03, 0.06)))


def one(a):
    at, seed = a
    from dtom.beliefs import CageFilter
    from dtom.containment import Containment
    from dtom.envs.attackers import RED
    from dtom.envs.cage import CageEnv
    from dtom.methods import SPECS, Policy
    from dtom.runner import load
    env = CageEnv(RED[at])
    v = env.reset(seed)
    c, pol = Containment(v), Policy(SPECS["heuristic"], "cage", v, 5, 25, seed, load("protocol.yaml")["method"])
    fs = []
    for g in GRID:
        f = CageFilter(v, 25)
        f.H_MAP, f.H_PRESS, f.H_REMAP, f.H_PROBE = g
        fs.append(f)
    se, n, wait, tok, done = np.zeros((len(GRID), 3)), 0, None, 0, False
    while not done:
        c.observe(v), pol.observe(v)
        for f in fs:
            f.update(v)
        if v.t % 25 == 0:
            tok = 5
            if wait:
                hit = env.probe.touched(v.t - 25, v.t)
                y = np.array([h in hit for h in v.hosts], float)
                for i, p in enumerate(wait):
                    se[i, 0] += ((p - y) ** 2).mean()
            m, a_ = env.probe.attacker_beliefs()
            m, a_ = (np.array([d[h] for h in v.hosts], float) for d in (m, a_))
            wait = []
            for i, f in enumerate(fs):
                b = f.belief(v)
                wait.append(np.array([b.interest[h] for h in v.hosts]))
                se[i, 1] += ((np.array([b.mapped[h] for h in v.hosts]) - m) ** 2).mean()
                se[i, 2] += ((np.array([b.aware[h] for h in v.hosts]) - a_) ** 2).mean()
            n += 1
        act = {}
        plan = pol.plan(v, tok) if tok else []
        for ag in v.zones:
            if v.busy[ag] > 0:
                continue
            u = c.urgent(v, ag)
            if u is None:
                mine = [h for h in plan if v.agent_of[h] == ag]
                if mine and tok:
                    u, tok = ("DeployDecoy", mine[0]), tok - 1
                else:
                    u = c.background(v, ag)
            act[ag] = u
        v, _, done = env.step(act)
    return se / n


if __name__ == "__main__":
    jobs = [(a, s) for s in range(1100, 1112) for a in ("official", "avoider")]
    with ProcessPoolExecutor(2) as ex:
        r = np.mean(list(ex.map(one, jobs)), axis=0)
    d = pd.DataFrame(GRID, columns=["H_MAP", "H_PRESS", "H_REMAP", "H_PROBE"])
    d[["attack", "mapped", "aware"]] = r
    d["total"] = r.sum(1)
    d = d.sort_values("total")
    d.to_csv(Path(__file__).resolve().parents[1] / "results/tuning/filter.csv", index=False)
    print(d.head(8).round(4).to_string())
    print(d[(d.H_MAP == 0.004) & (d.H_PRESS == 4) & (d.H_REMAP == 0.12) & (d.H_PROBE == 0.01)].round(4).to_string())
