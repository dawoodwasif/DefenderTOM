"""Version 2 calibration on tuning seeds only (CAGE-4 1100-1111, CAN-Alloc 5000-5199).

1. H_PROBE again, because a probe can now also flag hosts without decoys (false identification 0.1).
2. H_CONTACT: how often a mapped host is scanned or exploited per step.
3. phi_forget and DRAW: chosen by the Brier score of phi on CAN-Alloc, where the truth is L0/L1 = 0 and L2 = 1.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

PROBE = (0.001, 0.002, 0.004, 0.007, 0.01, 0.015, 0.03)


def cage(a):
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
    for g in PROBE:
        f = CageFilter(v, 25)
        f.H_PROBE = g
        fs.append(f)
    se, n, tok, done, contact, mapped, m = np.zeros(len(PROBE)), 0, 0, False, 0, 0, {}
    while not done:
        c.observe(v), pol.observe(v)
        for f in fs:
            f.update(v)
        now = env.probe.touched(v.t - 1, v.t)
        contact += sum(m.get(h, 0) for h in now)
        m, aw = env.probe.attacker_beliefs()
        mapped += sum(m.values())
        if v.t % 25 == 0:
            tok, n = 5, n + 1
            y = np.array([aw[h] for h in v.hosts], float)
            for i, f in enumerate(fs):
                se[i] += ((np.array([f.a[h] for h in v.hosts]) - y) ** 2).mean()
        act, plan = {}, pol.plan(v, tok) if tok else []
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
    return se / n, contact, mapped


def alloc(a):
    (g, draw), at, seed = a
    from dtom.beliefs import AllocFilter
    AllocFilter.DRAW = draw
    from dtom.runner import run_job
    r = run_job(dict(exp="tune", env="alloc", attacker=at, method="filterA", model="none", budget=1, noise=[0, 0], response="full", seed=seed),
                override={"phi_forget": g})
    y = float(at == "L2")
    p = np.array(r["phi"]["filterA"])
    return ((p[3:] - y) ** 2).mean(), p[-1], r["result"]["breach"]


if __name__ == "__main__":
    out = []
    with ProcessPoolExecutor(2) as ex:
        for g in [(f, d) for d in (0.0, 4.0, 8.0, 16.0) for f in (0.6, 0.8, 0.95)]:
            row = {at: np.array(list(ex.map(alloc, [(g, at, s) for s in range(5000, 5200)], chunksize=10))).mean(0) for at in ("L0", "L1", "L2")}
            out.append(f"forget {g[0]} draw {g[1]}: Brier " + " ".join(f"{k} {x[0]:.3f} (final phi {x[1]:.2f}, breach {x[2]:.3f})" for k, x in row.items())
                       + f"  mean {np.mean([x[0] for x in row.values()]):.4f}")
            print(out[-1], flush=True)
        if "cage" in sys.argv:
            r = list(ex.map(cage, [(a, s) for s in range(1100, 1112) for a in ("official", "avoider")]))
            se = np.mean([x[0] for x in r], 0)
            for g, s in zip(PROBE, se):
                out.append(f"H_PROBE {g}: awareness Brier {s:.5f}")
            out.append(f"contacts per mapped host and step: {sum(x[1] for x in r) / sum(x[2] for x in r):.4f}")
            print("\n".join(out[-len(PROBE) - 1:]))
    (Path(__file__).resolve().parents[1] / "results/tuning/phi.txt").write_text("\n".join(out) + "\n")
