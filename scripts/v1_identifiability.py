"""How well the final (and early) phi of the adaptive policy separates the kinds of attacker in each public environment. Stored v3 confirmatory runs."""
import collections
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
auc = lambda a, b: float(((np.array(a)[:, None] > np.array(b)).mean() + 0.5 * (np.array(a)[:, None] == np.array(b)).mean()))  # noqa: E731
rows, rng = [], np.random.default_rng(0)
for env, f, pos, neg in (("CAGE-4", "cage", ["avoider"], ["official"]), ("DECEPT-RL", "decept", ["stealthy"], ["shortest", "random"])):
    d = collections.defaultdict(list)
    for x in open(ROOT / f"results/v3/confirm/{f}.jsonl"):
        r = json.loads(x)
        if r["policy"] == "adaptive" and r["cond"] == "native":
            p = r["r"]["phi"]
            d[r["opp"]].append(p if isinstance(p, list) else [p])
    print(env, {k: (len(v), np.round(np.mean([p[-1] for p in v]), 3), len(v[0])) for k, v in d.items()})
    for step in ((-1,) if env == "CAGE-4" else (0, 1, 2, 3, -1)):
        g = lambda ks: np.array([p[step] if step < 0 else p[min(step, len(p) - 1)] for k in ks for p in d[k]])  # noqa: E731,B023
        a, b = g(pos), g(neg)
        B = [auc(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(500)]
        rows.append(dict(environment=env, step=step, auc=auc(a, b), lo=np.quantile(B, .025), hi=np.quantile(B, .975), n_pos=len(a), n_neg=len(b)))
t = pd.DataFrame(rows)
t.to_csv(ROOT / "results/v6/analysis/identifiability.csv", index=False)
print(t.round(3).to_string())
