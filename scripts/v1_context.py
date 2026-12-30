"""Post-hoc context from stored results: GT-Engage on the 60 language-model seeds; how well phi separates kinds of attacker per environment."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
ROOT = Path(__file__).resolve().parent.parent
rd = lambda f: [json.loads(x) for x in open(ROOT / f, encoding="utf-8")]                  # noqa: E731
L = {}
for r in rd("results/v2/ext_gte_llm.jsonl") + rd("results/v2/ext_gte.jsonl"):
    if r["exp"] == "E-out" and r.get("attacker") == "all" and 800000 <= r["seed"] < 800060:
        L.setdefault(r["method"], {})[r["seed"]] = r["result"]["U_D"]
W = pd.DataFrame(L).dropna(axis=1)
print(W.mean().round(3).to_dict(), len(W))
i, rows = np.random.default_rng(0).integers(0, len(W), (10000, len(W))), []
for a, b in (("llmA", "direct"), ("llmA", "k0"), ("llmA", "constant"), ("llmA", "k1"), ("llmA", "kA"), ("k0", "direct")):
    d = (W[a] - W[b]).to_numpy()
    rows.append(dict(a=a, b=b, mean_a=W[a].mean(), mean_b=W[b].mean(), diff=d.mean(), lo=np.quantile(d[i].mean(1), .025), hi=np.quantile(d[i].mean(1), .975), p=ttest_rel(W[a], W[b]).pvalue, wins=int((d > 0).sum())))
t = pd.DataFrame(rows)
t.to_csv(ROOT / "results/v6/analysis/gte_context.csv", index=False)
print(t.round(4).to_string())
