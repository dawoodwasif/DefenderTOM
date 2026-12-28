"""Choices made on tuning seeds (1000-1999 for CAGE-4, 5000-5999 for CAN-Alloc) without any language model.

Report seeds start at 0 (CAGE-4) and 10000 (CAN-Alloc) and are never used here.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from dtom.runner import run_job  # noqa: E402


def one(a):
    job, ov, tag = a
    r = run_job(job, override=ov)
    return dict(tag=tag, attacker=job["attacker"], seed=job["seed"], used=r["used_belief"], **r["result"])


def J(env, at, m, s, B):
    return dict(exp="tune", env=env, attacker=at, method=m, model="none", budget=B, noise=[0, 0], response="full", seed=s)


if __name__ == "__main__":
    jobs = []
    for s in range(5000, 5300):
        for at in ("L0", "L1", "L2"):
            for k in ("static", "alerts", "sticky"):
                jobs.append((J("alloc", at, "heuristic", s, 1), {"heuristic_alloc": k}, f"alloc heuristic={k}"))
            for mg in (0.0, 0.1, 0.25, 0.5, 1.0):
                jobs.append((J("alloc", at, "filterhyb", s, 1), {"margin": mg}, f"alloc hybrid margin={mg}"))
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    for s in range(1000, 1000 + n):
        for at in ("official", "avoider"):
            for k in ("static", "alerts", "postrestore"):
                jobs.append((J("cage", at, "heuristic", s, 5), {"heuristic_cage": k}, f"cage heuristic={k}"))
    with ProcessPoolExecutor(2) as ex:
        d = pd.DataFrame(ex.map(one, jobs, chunksize=4))
    d.to_csv(Path(__file__).resolve().parents[1] / "results/tuning/tuning.csv", index=False)
    a = d[d.tag.str.startswith("alloc")].groupby(["tag", "attacker"]).breach.mean().unstack()
    a["mean"] = a.mean(axis=1)
    print(a.round(3).to_string())
    c = d[d.tag.str.startswith("cage")]
    print(c.groupby(["tag", "attacker"])[["reward", "op_root", "op_impacts", "decoy_hits", "exploit_success", "restores"]].agg("mean").round(2).to_string())
    print(c.groupby(["tag"]).reward.agg(["mean", "std", "count"]).round(1).to_string())
