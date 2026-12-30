"""Language-model results for the paper, from results/v4/llm and results/v2/ext_gte_llm.jsonl. No network.

The forecasts stored with the games cover critical hosts only (LLMSource.utilities had already multiplied them by
criticality), so the log loss written by `run_llm.py report` is wrong for language models. The full forecasts come from the
response cache (`export_llm_forecasts.py`, results/v4/llm_full). The planned score is log loss over all hosts and all epochs.
Both games of a seed can send the identical prompt; the cache holds one answer per prompt, which then scores both
(`match_identical_prompts.py`, 655 of 8,640 epochs, where the game itself had planned with another answer to that prompt).
Checks: only epochs with the answer the game used ("used"); these answers' known critical part with the rest spread evenly over
ordinary hosts ("filled"); critical hosts only. Plans, phi and the closed loop always use the answers given during the game.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import run_llm as R  # noqa: E402
from dtom.stats import holm  # noqa: E402

B, OUT = ROOT / "results/v4/llm", ROOT / "results/v4/analysis"


FULL = {}


def full(m):
    FULL.update({(m, *R.key(r)): r for r in map(json.loads, open(ROOT / f"results/v4/llm_full/forecasts_{m}.jsonl"))})
    for x in map(json.loads, open(ROOT / "results/v4/llm_full/by_prompt.jsonl")):
        if x["model"] == m:
            for u in ("U1", "U2"):
                FULL[(m, *R.key(x))].setdefault("P" + u, {})[x["epoch"]] = x[u]


def fc_loss(m, r, s, kind="planned"):
    """Mean log loss per attempt under the forecast that is right for this attacker; NaN without an attempt."""
    u, c, f = "U2" if r["z"] else "U1", np.array(r["crit"], float), FULL[(m, *R.key(r))]
    q, y, ok = np.array(r["src"][s][u], float), np.array(r["true"], float), np.array(f["ok"], bool)
    if kind == "critical":
        q, y = q[:, c == 1], y[:, c == 1]
    else:
        if s == "llm":
            rest = np.clip(1 - q.sum(1, keepdims=True), 0, None) * (1 - c) / (1 - c).sum()
            q = np.where(ok[:, None], np.array(f[u], float), q + rest)
            if kind == "planned":
                for e, a in f.get("P" + u, {}).items():
                    q[e] = a
        if kind == "used":
            q, y = q[ok], y[ok]
    q = np.clip(q, 1e-4, None)
    q /= q.sum(1, keepdims=True)
    return -(y * np.log(q)).sum() / y.sum() if y.sum() else np.nan


def plan_loss(r, f):
    c = np.array(r["crit"])
    return sum((c * np.array(r["true"][k]) * (1 - 0.9 * f(r, k))).sum() * 0.1 for k in range(len(r["true"])))


def pair(a, b):
    k = [i for i in sorted(set(a) & set(b)) if np.isfinite(a[i]) and np.isfinite(b[i])]
    d = [b[i] - a[i] for i in k]
    m = np.mean([b[i] for i in k])
    x = R.ci(d)
    return dict(n=x["n"], diff=x["diff"], relative=x["diff"] / m, rel_lo=x["lo"] / m, rel_hi=x["hi"] / m, p=x["p"], mde=x["mde"] / m)


def main():
    acc, T = [], []
    for m in ("primary", "second", "third"):
        rows = R.split(list(R.read(B / f"replay_{m}.jsonl").values()), False)
        full(m)
        sel = json.loads((B / f"select_{m}.json").read_text())["choice"]
        for bud in sorted({r["budget"] for r in rows}):
            X, c = [r for r in rows if r["budget"] == bud], sel[str(bud)]
            by = lambda f: R.by_seed(X, f)                                                 # noqa: E731,B023
            LL = {k: {s: by(lambda r: fc_loss(m, r, s, k)) for s in ("llm", "filter", "rules", "learned")} for k in ("planned", "used", "filled", "critical")}  # noqa: B023
            CL = LL["planned"]
            AD = {s: by(lambda r: R.shadow(r, s, c["reading"] if s == "llm" else "evidence")) for s in CL}  # noqa: B023
            ST, HF = by(lambda r: R.shadow(r, "llm", c["phi"])), by(lambda r: R.shadow(r, "llm", 0.5))   # noqa: B023
            RND = by(lambda r: plan_loss(r, lambda r, k: np.array(r["crit"]) * bud / 3))    # noqa: B023
            for s in CL:
                rd = c["reading"] if s == "llm" else "evidence"
                e = [np.array([r["src"][s][rd][-1] for r in X if r["z"] == z]) for z in (0, 1)]
                acc.append(dict(model=m, budget=bud, source=s, seeds=len(X) // 2, log_loss=np.nanmean(list(CL[s].values())), log_loss_used=np.nanmean(list(LL["used"][s].values())), log_loss_filled=np.nanmean(list(LL["filled"][s].values())), critical_log_loss=np.nanmean(list(LL["critical"][s].values())), phi_auc=((e[1][:, None] > e[0]) + 0.5 * (e[1][:, None] == e[0])).mean(),
                                loss_static=np.mean(list(ST.values())) if s == "llm" else np.nan, static_phi=c["phi"] if s == "llm" else np.nan, loss_adaptive=np.mean(list(AD[s].values())), loss_random_critical=np.mean(list(RND.values()))))
            for q, n, a, b in (("forecast", "rough filter", CL["llm"], CL["filter"]), ("forecast", "learned model", CL["llm"], CL["learned"]), ("plan", "own static phi", AD["llm"], ST), ("plan", "own phi=0.5", AD["llm"], HF),
                               ("plan", "rough filter", AD["llm"], AD["filter"]), ("plan", "learned model", AD["llm"], AD["learned"])):
                T.append(dict(setting="fixed histories", model=m, budget=bud, question=q, against=n, **pair(a, b)))
            for k in ("used", "filled", "critical"):
                for n in ("filter", "learned"):
                    T.append(dict(setting="check", model=m, budget=bud, question=f"forecast, {k}", against=n, **pair(LL[k]["llm"], LL[k][n])))
            T.append(dict(setting="exploratory", model=m, budget=bud, question="forecast", against="known rule", **pair(CL["llm"], CL["rules"])))
            T.append(dict(setting="exploratory", model=m, budget=bud, question="plan", against="random critical hosts", **pair(AD["llm"], RND)))
            T.append(dict(setting="exploratory", model=m, budget=bud, question="static plan", against="random critical hosts", **pair(ST, RND)))
    P = list(R.read(B / "play_primary.jsonl").values())
    from dtom.robust import game as G
    L = {k: R.by_seed([r for r in P if r["policy"] == k], lambda r: r["loss"]) for k in ("adaptive", "tuned", "direct")}
    for s in ("filter", "learned", "heuristic"):
        x = [G.run(*(("heuristic", None) if s == "heuristic" else (R.SW, s)), 81000, 40, np.full((40, 60), float(z)), 2)["loss"] for z in (0, 1)]
        L[s] = {81000 + i: (x[0][i] + x[1][i]) / 2 for i in range(40)}
    loop = [dict(policy="adaptive", loss=np.mean(list(L["adaptive"].values())))]
    for b in ("tuned", "direct", "filter", "learned", "heuristic"):
        x = pair(L["adaptive"], L[b])
        loop.append(dict(policy=b, loss=np.mean(list(L[b].values())), **x))
        T.append(dict(setting="closed loop", model="primary", budget=2, question="outcome", against=b, **x))
    T = pd.DataFrame(T)
    main_ = ~T.setting.isin(["exploratory", "check"])
    T.loc[main_, "p_holm"] = holm(T.p[main_].to_numpy())
    use = []
    for f in ("replay_primary", "play_primary", "replay_second", "replay_third"):
        u = pd.DataFrame([r["use"] for r in R.read(B / f"{f}.jsonl").values()]).sum()
        use.append(dict(run=f, **u, mean_latency=u.latency / u.calls, output_per_call=u.completion_tokens / u.calls))
    g = [json.loads(x) for x in open(ROOT / "results/v2/ext_gte_llm.jsonl", encoding="utf-8")]
    pay = pd.DataFrame([dict(method=r["method"], seed=r["seed"], U=r["result"]["U_D"]) for r in g if r["exp"] == "E-out"]).pivot(index="seed", columns="method", values="U")
    OUT.mkdir(exist_ok=True)
    A = pd.DataFrame(acc)
    A.to_csv(OUT / "llm_accuracy.csv", index=False), T.to_csv(OUT / "llm_tests.csv", index=False), pd.DataFrame(loop).to_csv(OUT / "llm_loop.csv", index=False), pd.DataFrame(use).to_csv(OUT / "llm_use.csv", index=False)
    pay.mean().rename("U_D").to_csv(OUT / "llm_gte_payoff.csv")
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for x in (A, T, pd.DataFrame(loop), pd.DataFrame(use), pay.mean()):
        print(x.round(4).to_string(), "\n")


if __name__ == "__main__":
    main()
