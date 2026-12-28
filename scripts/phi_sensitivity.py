"""How much the adaptive method depends on the prior of phi. CAN-Alloc report seeds, no language model.
Reported as a sensitivity check; the protocol value (0.5) was fixed before."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd  # noqa: E402


def one(a):
    from dtom.runner import run_job
    prior, at, seed = a
    r = run_job(dict(exp="S", env="alloc", attacker=at, method="filterA", model="none", budget=1, noise=[0, 0], response="full", seed=seed), override={"phi_prior": prior})
    return dict(phi_prior=prior, attacker=at, seed=seed, breach=r["result"]["breach"], phi_final=r["phi"]["filterA"][-1])


if __name__ == "__main__":
    J = [(p, a, s) for p in (0.1, 0.3, 0.5, 0.7, 0.9) for a in ("L0", "L1", "L2") for s in range(20000, 20500)]
    with ProcessPoolExecutor(2) as ex:
        d = pd.DataFrame(ex.map(one, J, chunksize=50))
    t = d.groupby(["attacker", "phi_prior"])[["breach", "phi_final"]].agg(["mean", "sem"]).round(4)
    t.columns = ["_".join(c) for c in t.columns]
    (ROOT / "results/analysis").mkdir(exist_ok=True)
    t.to_csv(ROOT / "results/analysis/phi_prior_sensitivity.csv")
    print(t)
