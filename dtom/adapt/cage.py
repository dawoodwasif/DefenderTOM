"""CAGE-4 with any phi policy, through the unchanged v2 runner."""
import numpy as np

from .. import beliefs as B
from ..methods import SPECS, Spec
from ..runner import run_job
from . import estimators as est

_orig = B.PhiFilter


def episode(attacker, spec, seed, budget=5):
    """spec: phi, an estimator dict, "v2" (the v2 estimator), "none" or "heuristic"."""
    name = {"none": "nodecoy", "heuristic": "heuristic", "v2": "filterA"}.get(spec) if isinstance(spec, str) else None
    B.PhiFilter = _orig
    if name is None and isinstance(spec, dict):
        class F:                                       # same interface as the v2 PhiFilter
            def __init__(self, prior=0.5, forget=0.8, epoch=1):
                self.e = est.make(spec, 1, epoch)

            def update(self, l1, l0):
                self.e.step(np.array([l1 - l0]))
            phi = property(lambda self: float(self.e.phi[0]))
        B.PhiFilter, name = F, "filterA"
    elif name is None:
        name = f"phi={spec}"
        SPECS[name] = Spec(name, name, "filter", 2, phi=float(spec))
    try:
        r = run_job(dict(exp="v3", env="cage", attacker=attacker, method=name, model="none", budget=budget, noise=[0, 0], response="full", seed=seed))
    finally:
        B.PhiFilter = _orig
    return dict(reward=r["result"]["reward"], op_root=r["result"]["op_root"], decoy_hits=r["result"]["decoy_hits"], plan_ms=r["result"]["plan_ms"], phi=r["phi"].get("filterA"))


if __name__ == "__main__":
    import json
    import sys
    from concurrent.futures import ProcessPoolExecutor
    from itertools import product
    from pathlib import Path
    out = Path(__file__).resolve().parents[2] / "results/v3/explore/cage_tune.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    have = {(x["attacker"], str(x["spec"]), x["seed"]) for x in map(json.loads, open(out))} if out.exists() else set()
    J = [(a, s, i) for i in range(1300, 1340) for a, s in product(("official", "avoider"), (0.0, 0.25, 0.5, 0.75, 1.0)) if (a, str(s), i) not in have]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as ex, open(out, "a") as f:
        fs = [(j, ex.submit(episode, *j)) for j in J]
        for (a, s, i), x in fs:
            f.write(json.dumps(dict(attacker=a, spec=s, seed=i, r=x.result())) + "\n")
            f.flush()
