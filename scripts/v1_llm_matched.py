"""Matched comparison for Table 5 of main-v1: every source on the same test histories, static weight chosen on the same tuning seeds. Stored results only."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import llm_tables as L  # noqa: E402
import run_llm as R  # noqa: E402
from v1_paper_analyses import boot  # noqa: E402
GRID, T, out = [round(.1 * i, 1) for i in range(11)], {}, []
P = {m: [r for r in L.R.read(L.B / f"replay_{m}.jsonl").values() if r["budget"] == 2] for m in ("primary", "second", "third")}
rk = pd.read_csv(ROOT / "results/v6/analysis/ranking.csv")
shared = {r["seed"] for r in R.split(P["second"], False)}
for name, m, s in (("learned", "primary", "learned"), ("filter", "primary", "filter"), ("GLM", "third", "llm"), ("DeepSeek", "second", "llm"), ("gpt-oss-120b", "primary", "llm")):
    tune, test = R.split(P[m], True), R.split(P[m], False)
    if s == "llm":
        c = json.loads((L.B / f"select_{m}.json").read_text())["choice"]["2"]
        f0, rd = c["phi"], c["reading"]
    else:
        l = {f: np.mean(list(R.by_seed(tune, lambda r: R.shadow(r, s, f)).values())) for f in GRID}  # noqa: B023
        f0, rd = min((f for f in GRID if l[f] < min(l.values()) + 1e-9), key=lambda f: abs(f - .5)), "evidence"      # ties go to the hedge, which favours the static baseline here
    for sub, S in (("40", shared), ("160", {r["seed"] for r in test})):
        if sub == "160" and m != "primary":
            continue
        X = [r for r in test if r["seed"] in S]
        a, b = R.by_seed(X, lambda r: R.shadow(r, s, rd)), R.by_seed(X, lambda r: R.shadow(r, s, f0))  # noqa: B023
        k = sorted(a)
        a, b = np.array([a[i] for i in k]), np.array([b[i] for i in k])
        T[sub, name] = (k, a)
        lo, hi = boot(b - a, b)
        q = rk[(rk.source == name) & (rk.subset.str.startswith(sub))].iloc[0]
        out.append(dict(subset=sub, source=name, phi0=f0, log_loss=q.log_loss, top1=q.top1, top2=q.top2, static=b.mean(), adaptive=a.mean(), adapt_rel=(b - a).mean() / b.mean(), adapt_lo=lo, adapt_hi=hi))
D = pd.DataFrame(out)
for i, r in D.iterrows():
    f = T[r.subset, "filter"][1]
    d = f - T[r.subset, r.source][1]
    lo, hi = boot(d, f)
    D.loc[i, ["vs_filter", "vf_lo", "vf_hi"]] = d.mean() / f.mean(), lo, hi
D.to_csv(ROOT / "results/v6/analysis/llm_matched.csv", index=False)
pd.set_option("display.width", 220, "display.max_columns", 30)
print(D.round(3).to_string())
g = D[D.subset == "40"]
print("rank correlation with plan loss: top2", spearmanr(g.top2, g.adaptive)[0], "log loss", spearmanr(g.log_loss, g.adaptive)[0], "top1", spearmanr(g.top1, g.adaptive)[0])
