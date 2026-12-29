"""Stage 1, H1: deploy under a different population than the one tuned for. CAN-Alloc, tuning 6000-6299, exploration 30000-30299.
Writes the mean loss of every candidate for both opponent types, so any (tuning share, deployment share) pair can be read off."""
import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import alloc as A
from .explore import EXPL, GRID, N, OUT, TUNE

PRI = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
POL = {**{f"phi={f}": f for f in GRID}, **{f"switch prior={p}": dict(kind="switch", hazard=0.02, prior=p) for p in PRI}, **{f"bma prior={p}": dict(kind="bayes", keep=1.0, prior=p) for p in PRI}}


def one(a):
    (b, H, bl), (nm, spec), (blk, s0), z = a
    r = A.run(dict(phi=spec), s0, N, np.full((N, H), z), b, prm=A.params(horizon=H), beliefs=bl)
    return dict(budget=b, horizon=H, beliefs=bl, policy=nm, block=blk, z=z, loss=[round(float(x), 5) for x in r["loss"]])


if __name__ == "__main__":
    J = list(itertools.product([(1, 60, "rules"), (2, 60, "rules"), (2, 240, "rules"), (1, 60, "filter"), (2, 60, "filter")], POL.items(), (("tune", TUNE), ("explore", EXPL)), (0.0, 1.0)))
    with ProcessPoolExecutor(2) as ex, open(OUT / "shift.jsonl", "w") as f:
        for r in ex.map(one, J, chunksize=4):
            f.write(json.dumps(r) + "\n")
