"""Post-hoc analyses for main-v1 of the paper, from stored results only. No simulation, no model call. Output: results/v6/analysis.

1 deploy_table   the two prospective studies side by side, with intervals (bootstrap over configurations; Clopper-Pearson for counts)
2 sensitivity    how scale s, critical value z and residual error sigma change classes and recommendations; scale refitted on each study
3 gte_pairs      GT-Engage with a language model: direct prompting against the planner that uses its forecasts, same seeds
4 ranking        language models and matched sources on the 40 shared seeds: forecast score, coverage by the top-ranked hosts, loss of plans
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, spearmanr, ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from dtom.robust import deploy as D  # noqa: E402

OUT = ROOT / "results/v6/analysis"
OUT.mkdir(parents=True, exist_ok=True)
TAU = 0.02
cls = lambda x: np.where(x >= TAU, "benefit", np.where(x <= -TAU, "harm", "negligible"))  # noqa: E731


def cp(k, n):
    return (0.0 if k == 0 else beta.ppf(.025, k, n - k + 1)), (1.0 if k == n else beta.ppf(.975, k + 1, n - k))


def studies():
    a = pd.read_csv(ROOT / "results/v4/analysis/e3_configs.csv")
    b = pd.read_csv(ROOT / "results/v5/analysis/new_configs.csv").rename(columns=dict(pred="predicted"))
    # committed pilots. First study: standard error from its stored 95% interval of the unscaled score; replication: stored delta-method error
    a = pd.DataFrame(dict(source=a.source, raw=a.shadow, se=(a.shadow_hi - a.shadow_lo) / (2 * 1.96), adv=a.adv))
    r = pd.DataFrame(json.loads((ROOT / "results/v5/recommendations.json").read_text())["rows"])
    b = pd.DataFrame(dict(source=b.source, raw=b.predicted / D.SCALE, se=r.se / D.SCALE, adv=b.adv))
    return dict(initial=a, replication=b)


def rule(raw, se, s, z, sd):
    p, u = s * raw, z * np.sqrt((s * se) ** 2 + sd ** 2)
    return np.where(p - u > 0, 1, np.where(p + u < 0, 0, -1))


def deploy_table(S, R0):
    rows, rng = [], np.random.default_rng(0)
    for n, d in S.items():
        p, y, t = D.SCALE * d.raw.to_numpy(), d.adv.to_numpy(), cls(d.adv.to_numpy())
        ok, maj = cls(p) == t, t == "negligible"
        i = rng.integers(0, len(y), (10000, len(y)))
        q = lambda v: np.quantile(v, [.025, .975])                                          # noqa: E731
        sp = [spearmanr(p[j], y[j])[0] for j in i[:4000]]
        rec = rule(d.raw, d.se, D.SCALE, R0["z"], R0["model_sd"])
        dec = rec >= 0
        right = ((rec == 1) & (y > 0)) | ((rec == 0) & (y < 0))
        rows.append(dict(study=n, n=len(y), accuracy=ok.mean(), acc_lo=q(ok[i].mean(1))[0], acc_hi=q(ok[i].mean(1))[1], majority=maj.mean(), gap=ok.mean() - maj.mean(), gap_lo=q(ok[i].mean(1) - maj[i].mean(1))[0], gap_hi=q(ok[i].mean(1) - maj[i].mean(1))[1],
                         spearman=spearmanr(p, y)[0], sp_lo=q(sp)[0], sp_hi=q(sp)[1], mae=np.abs(p - y).mean(), mae_zero=np.abs(y).mean(), opposite=int((((cls(p) == "benefit") & (t == "harm")) | ((cls(p) == "harm") & (t == "benefit"))).sum()),
                         harms=int((t == "harm").sum()), harms_found=int(((t == "harm") & (cls(p) == "harm")).sum()), benefits=int((t == "benefit").sum()), benefits_found=int(((t == "benefit") & (cls(p) == "benefit")).sum()),
                         balanced=np.mean([(cls(p)[t == c] == c).mean() for c in ("benefit", "negligible", "harm")]),
                         decided=int(dec.sum()), coverage=dec.mean(), directional=right[dec].mean(), dir_lo=cp(int(right.sum()), int(dec.sum()))[0], dir_hi=cp(int(right.sum()), int(dec.sum()))[1],
                         deployed=int((rec == 1).sum()), dep_pos=int(((rec == 1) & (y > 0)).sum()), dep_2=int(((rec == 1) & (y >= TAU)).sum()), kept=int((rec == 0).sum()), kept_neg=int(((rec == 0) & (y < 0)).sum()), deferred=int((rec < 0).sum()), deferred_negl=int(((rec < 0) & (t == "negligible")).sum()),
                         sign_all=(np.sign(p) == np.sign(y)).mean(), refit_scale=(d.raw * y).sum() / (d.raw ** 2).sum()))
    return pd.DataFrame(rows)


def sensitivity(S, R0):
    rows = []
    for n, d in S.items():
        t = cls(d.adv.to_numpy())
        def add(par, v, s=D.SCALE, z=R0["z"], sd=R0["model_sd"]):
            r, y = rule(d.raw, d.se, s, z, sd), d.adv.to_numpy()                             # noqa: B023
            rows.append(dict(study=n, parameter=par, value=v, accuracy=(cls(s * d.raw) == t).mean(), decided=int((r >= 0).sum()), deployed=int((r == 1).sum()), deployed_worse=int(((r == 1) & (y < 0)).sum()), deployed_harm=int(((r == 1) & (y <= -TAU)).sum()), kept=int((r == 0).sum()), kept_better=int(((r == 0) & (y > 0)).sum())))  # noqa: B023
        for s in (0.6, 0.7, 0.8, 0.88, 1.0, 1.1, 1.2):
            add("s", s, s=s)
        for z in (0.0, 1.0, 1.28, 1.64, 1.96, 2.58):
            add("z", z, z=z)
        for k in (0.0, 0.005, R0["model_sd"], 0.015, 0.02):
            add("sigma", k, sd=k)
    # interval of the scale on the 60 development configurations
    dv = pd.DataFrame([json.loads(x) for x in open(ROOT / "results/v4/explore/predict_dev2.jsonl")])
    i = np.random.default_rng(0).integers(0, len(dv), (10000, len(dv)))
    x, y = dv.shadow.to_numpy(), dv.adv.to_numpy()
    b = (x[i] * y[i]).sum(1) / (x[i] ** 2).sum(1)
    dev = dict(n=len(dv), scale=(x * y).sum() / (x * x).sum(), lo=np.quantile(b, .025), hi=np.quantile(b, .975))
    return pd.DataFrame(rows), dev


def boot(d, base=None, B=10000):
    i = np.random.default_rng(0).integers(0, len(d), (B, len(d)))
    v = d[i].mean(1) if base is None else d[i].mean(1) / base[i].mean(1)
    return np.quantile(v, [.025, .975])


def gte():
    g = [json.loads(x) for x in open(ROOT / "results/v2/ext_gte_llm.jsonl", encoding="utf-8")]
    t = pd.DataFrame([dict(method=r["method"], attacker=r["attacker"], seed=r["seed"], U=r["result"]["U_D"]) for r in g if r["exp"] == "E-out"])
    print(t.groupby(["method", "attacker"]).U.agg(["count", "mean", "std"]).round(3))
    w = t.pivot(index="seed", columns="method", values="U")
    rows = []
    for a, b in (("llmA", "direct"), ("llm1", "direct"), ("llm2", "direct"), ("llmA", "llm1"), ("llmA", "llm2")):
        if a in w and b in w:
            d = (w[a] - w[b]).to_numpy()
            lo, hi = boot(d)
            rows.append(dict(a=a, b=b, n=len(d), mean_a=w[a].mean(), mean_b=w[b].mean(), diff=d.mean(), lo=lo, hi=hi, p_t=ttest_rel(w[a], w[b]).pvalue, p_wilcoxon=wilcoxon(d).pvalue if np.any(d) else 1.0, wins=(d > 0).mean(), equal=(d == 0).mean()))
    return pd.DataFrame(rows)


def ranking():
    import llm_tables as L
    import run_llm as R
    rows = []
    P = {}
    for m in ("primary", "second", "third"):
        L.full(m)
        P[m] = [r for r in R.split(list(R.read(L.B / f"replay_{m}.jsonl").values()), False) if r["budget"] == 2]
    shared = {r["seed"] for r in P["second"]}
    for subset, seeds in (("40 shared seeds", shared), ("160 seeds", {r["seed"] for r in P["primary"]})):
        T = {}
        for name, m, s in (("filter", "primary", "filter"), ("rules", "primary", "rules"), ("learned", "primary", "learned"), ("gpt-oss-120b", "primary", "llm"), ("DeepSeek", "second", "llm"), ("GLM", "third", "llm")):
            X = [r for r in P[m] if r["seed"] in seeds]
            if len({r["seed"] for r in X}) < len(seeds):
                continue
            sel = json.loads((L.B / f"select_{m}.json").read_text())["choice"]["2"] if s == "llm" else dict(reading="evidence")
            def cover(r, k, what="U"):
                """Share of attempts on critical hosts that fall on the k critical hosts rated highest by the forecast for this attacker's kind."""
                c, y = np.array(r["crit"], bool), np.array(r["true"], float)
                q = np.array(r["src"][s]["U2" if r["z"] else "U1"], float)                    # noqa: B023
                o = np.argsort(-np.where(c, q, -1), 1, kind="stable")[:, :k]
                return np.take_along_axis(y * c, o, 1).sum() / max((y * c).sum(), 1e-9)
            f = dict(log_loss=R.by_seed(X, lambda r: L.fc_loss(m, r, s)), top1=R.by_seed(X, lambda r: cover(r, 1)), top2=R.by_seed(X, lambda r: cover(r, 2)),
                     loss=R.by_seed(X, lambda r: R.shadow(r, s, sel["reading"])))
            T[name] = f
            rows.append(dict(subset=subset, source=name, seeds=len(f["loss"]), **{k: np.nanmean(list(v.values())) for k, v in f.items()}))
        for name, f in T.items():
            if name != "filter":
                for k, sg in (("top1", 1), ("top2", 1), ("loss", -1)):
                    i = sorted(set(f[k]) & set(T["filter"][k]))
                    a, b = np.array([f[k][j] for j in i]), np.array([T["filter"][k][j] for j in i])
                    g = np.isfinite(a) & np.isfinite(b)
                    d = sg * (a - b)[g]
                    lo, hi = boot(d, b[g])
                    rows.append(dict(subset=subset, source=f"{name} vs filter: {k}", seeds=int(g.sum()), rel=d.mean() / b[g].mean(), lo=lo, hi=hi, p=ttest_rel(a[g], b[g]).pvalue))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 60)
    R0, S = json.loads((ROOT / "models/deploy_rule.json").read_text()), studies()
    a = deploy_table(S, R0)
    b, dev = sensitivity(S, R0)
    a.to_csv(OUT / "deploy_table.csv", index=False), b.to_csv(OUT / "sensitivity.csv", index=False), (OUT / "scale_dev.json").write_text(json.dumps(dev, indent=1, default=float))
    c, d = gte(), ranking()
    c.to_csv(OUT / "gte_pairs.csv", index=False), d.to_csv(OUT / "ranking.csv", index=False)
    print(a.T.to_string()), print(b.round(3).to_string()), print(dev), print(c.round(4).to_string()), print(d.round(4).to_string())
