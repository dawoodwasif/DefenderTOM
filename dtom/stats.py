"""Paired statistics. The seed is the unit of analysis."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .methods import SPECS
from .runner import load, protocol_hash, valid_hashes  # noqa: F401


def read_results(dirs, ph=None):
    """Loads genuine results only: same protocol fingerprint, no mock output, no duplicates."""
    ph = {ph} if isinstance(ph, str) else ph or valid_hashes()
    rows, skipped = {}, dict(protocol=0, mock=0, broken=0)
    for d in dirs:
        for f in sorted(Path(d).glob("*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    skipped["broken"] += 1
                    continue
                if r["model"] == "MOCK" or r.get("mock"):
                    skipped["mock"] += 1
                elif r["protocol"] not in ph:
                    skipped["protocol"] += 1
                else:
                    rows[r["key"]] = r
    return list(rows.values()), skipped


def frame(records):
    out = []
    for r in records:
        d = {k: r[k] for k in ("exp", "env", "attacker", "method", "model", "budget", "response", "seed", "wall", "used_belief")}
        d["drop"], d["false"] = r["noise"]
        d.update(r["result"])
        d.update({f"llm_{k}": v for k, v in r["llm"].items()})
        out.append(d)
    return pd.DataFrame(out)


def boot_ci(x, n=10000, seed=0, level=0.95):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    i = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    m = x[i].mean(1)
    a = (1 - level) / 2
    return tuple(np.quantile(m, [a, 1 - a]))


def paired(df, a, b, col, model_a=None, model_b=None, nboot=10000):
    """a and b on their common seeds. diff = a - b."""
    def pick(m, mdl):
        x = df[df.method == m]
        if SPECS[m].uses_llm:
            x = x[x.model == (mdl or "primary")]
        return x.set_index("seed")[col].astype(float)
    x, y = pick(a, model_a), pick(b, model_b)
    s = x.index.intersection(y.index)
    if len(s) < 6:
        return None
    x, y = x.loc[s], y.loc[s]
    d = (x - y).to_numpy()
    lo, hi = boot_ci(d, nboot)
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d).pvalue)
    sd = d.std(ddof=1)
    return dict(n=len(s), mean_a=x.mean(), mean_b=y.mean(), diff=d.mean(), lo=lo, hi=hi, p=p, dz=d.mean() / sd if sd > 0 else 0.0,
                sd_diff=sd, mde80=2.8 * sd / np.sqrt(len(s)))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.empty_like(p)
    run = 0.0
    for i, k in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        q[k] = run
    return q


CELL = ["exp", "env", "attacker", "budget", "drop", "false", "response"]


def comparisons(df, cfg):
    out = []
    for cell, g in df.groupby(CELL, dropna=False):
        c = dict(zip(CELL, cell))
        o = cfg["primary_outcome"][c["env"]]
        for t in cfg["comparisons"]:
            models = sorted(set(g[g.method.isin([m for m in (t["a"], t["b"]) if SPECS[m].uses_llm])].model)) or ["none"]
            for mdl in models:
                r = paired(g, t["a"], t["b"], o["column"], mdl, mdl, cfg["bootstrap"])
                if r:
                    better = r["diff"] > 0 if o["better"] == "higher" else r["diff"] < 0
                    out.append(dict(c, family=t["family"], a=t["a"], b=t["b"], model=mdl, outcome=o["column"], a_better=better, **r))
    t = pd.DataFrame(out)
    if len(t):
        t["p_holm"] = t.groupby(["family", "exp"]).p.transform(lambda s: holm(s.to_numpy()))
        t["significant"] = (t.p_holm < cfg["alpha"]) & ((t.lo > 0) | (t.hi < 0))
    return t


def beliefs(records):
    """Pools the sufficient statistics of every estimator. Adds the skill over the best constant forecast."""
    acc = {}
    for r in records:
        for name, s in r["belief"].items():
            est, q = name.split("/")
            mdl = r["model"] if SPECS[est].uses_llm else "none"
            k = (r["exp"], r["env"], r["attacker"], tuple(r["noise"]), est, mdl, q)
            a = acc.setdefault(k, dict(n=0, se=0.0, y=0.0, bins=np.zeros((10, 3)), auc=0.0, auc_n=0, eps=[]))
            for f in ("n", "se", "y", "auc", "auc_n"):
                a[f] += s[f]
            a["bins"] += np.array(s["bins"])
            a["eps"].append((s["se"], s["n"], s["y"]))
    out = []
    for k, a in acc.items():
        base = a["y"] / a["n"]
        brier, ref = a["se"] / a["n"], base * (1 - base)
        n, sp, sy = a["bins"].T
        m = n > 0
        ece = float((np.abs(sp[m] - sy[m])).sum() / a["n"])
        e = np.array(a["eps"])
        i = np.random.default_rng(0).integers(0, len(e), (2000, len(e)))
        b = e[i, 0].sum(1) / e[i, 1].sum(1)
        out.append(dict(zip(("exp", "env", "attacker", "noise", "estimator", "model", "quantity"), k), episodes=len(e), base_rate=base,
                        brier=brier, brier_lo=np.quantile(b, .025), brier_hi=np.quantile(b, .975), brier_constant=ref,
                        skill=1 - brier / ref if ref > 0 else np.nan, ece=ece, auc=a["auc"] / a["auc_n"] if a["auc_n"] else np.nan))
    return pd.DataFrame(out)


def analysis_config():
    return load("analysis.yaml")
