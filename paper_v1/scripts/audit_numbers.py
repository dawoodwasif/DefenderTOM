"""Checks every reported number of main-v1.tex against the result file it comes from. python audit_numbers.py REPO PAPER_DIR
Each entry: words that must stand in the text, the printed value, its source, the value recomputed now, and the decimals.
Ends with the numbers of the text that no entry covers, for a check by eye."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

R, P = Path(sys.argv[1]), Path(sys.argv[2])
raw = (P / "main-v1.tex").read_text()
tex = re.sub(r"\s+", " ", raw)
A3, A4, A5, A6 = (f"results/v{i}/analysis/" for i in (3, 4, 5, 6))
rd = lambda f: pd.read_csv(R / f)                                                          # noqa: E731
js = lambda f: json.loads((R / f).read_text())                                             # noqa: E731
rows, spans = [], []


def c(words, src, *pairs, dec=1):
    """pairs: printed value, recomputed value, printed value, recomputed value, ... Printed values must occur in the words, in this order."""
    w = re.sub(r"\s+", " ", words)
    at = tex.find(w)
    if at >= 0:
        spans.append((at, at + len(w)))
    pos = 0
    for shown, val in zip(pairs[::2], pairs[1::2]):
        d = dec if isinstance(dec, int) else dec[len(rows) % len(dec)]
        m = re.search(r"(?<![\d.])" + re.escape(f"{abs(shown):g}") + r"0*(?![\d])", w[pos:].replace("{,}", "")) if shown is not None else None
        rows.append(dict(claim=w[:150], shown=shown, source=src, recomputed=round(float(val), d + 2), in_text=at >= 0 and m is not None, agrees=abs(float(val) - shown) <= 0.5001 * 10 ** -d + 1e-9))


t3, e1, a1 = rd(A3 + "confirm_tests.csv"), rd(A4 + "e1_tests.csv"), rd(A4 + "e1_accuracy.csv")
D = rd(A6 + "deploy_table.csv").set_index("study")
I, Q = D.loc["initial"], D.loc["replication"]
S = A6 + "deploy_table.csv"


def three(cond, env="CAN-Alloc", fam="Primary", col="adv"):
    g = t3[(t3.environment == env) & (t3.condition == cond) & (t3.family == fam)]
    assert len(g) == 1, (cond, len(g))
    return 100 * g[col].iloc[0]


# ---- abstract, introduction
c("in 80\\% and 85\\% of cases, against 65\\% and 74\\% for a majority-class baseline", S, 80, 100 * I.accuracy, 85, 100 * Q.accuracy, 65, 100 * I.majority, 74, 100 * Q.majority, dec=0)
sh = t3[t3.family == "Shift"]
g = lambda k, q: sh[sh.condition.str.startswith(k) & (sh.qt == q)].iloc[0]                 # noqa: E731
F3 = A3 + "confirm_tests.csv"
c("reduces expected breaches by up to 20.4\\%", F3, 20.4, 100 * g("native-B2", .9).adv)
c("it classifies 80\\% and 85\\% of effects correctly, and all 16 definitive recommendations", S, 80, 100 * I.accuracy, 85, 100 * Q.accuracy, 16, Q.decided, dec=0)
# ---- method
z = {k: float(np.load(R / f"results/v4/confirm/alloc/native-B2__{k}__adaptive.npz")["ms"]) for k in ("filter", "rules")}
c("An epoch costs 0.04\\,ms per game with the approximate filter", "native-B2__filter__adaptive.npz", 0.04, z["filter"], dec=2)
c("and 0.5\\,ms with the particle filters", "native-B2__rules__adaptive.npz", 0.5, z["rules"])
# ---- diagnostic
dv, rule = js(A6 + "scale_dev.json"), js("models/deploy_rule.json")
c("on the same 60 development configurations", "predict_dev2.jsonl", 60, dv["n"], dec=0)
c("The scale $s=0.88$, the least-squares slope", "predict_dev2.jsonl", 0.88, dv["scale"], dec=2)
c("The residual error $\\sigma=0.95$ percentage points", "models/deploy_rule.json", 0.95, 100 * rule["model_sd"], dec=2)
c("The critical value $z=1.64$", "models/deploy_rule.json", 1.64, rule["z"], dec=2)
b = rd(A5 + "rule_search_dev.csv")
ok = b[b.harmful_deployed <= 0.02].sort_values(["utility", "games"], ascending=[False, True]).iloc[0]
c("The critical value $z=1.64$, a one-sided 95\\% bound, gave the highest realized gain", "rule_search_dev.csv", 1.64, ok.z, dec=2)
# ---- Table 1 and Section 8.1
c("Three-way accuracy & 80\\% [71, 89] & 85\\% [76, 93]", S, 80, 100 * I.accuracy, 71, 100 * I.acc_lo, 89, 100 * I.acc_hi, 85, 100 * Q.accuracy, 76, 100 * Q.acc_lo, 93, 100 * Q.acc_hi, dec=0)
c("Majority-class baseline & 65\\% & 74\\%", S, 65, 100 * I.majority, 74, 100 * Q.majority, dec=0)
c("Accuracy gain over baseline (points) & 15.0 [2.5, 27.5] & 11.3 [0.0, 22.5]", S, 15.0, 100 * I.gap, 2.5, 100 * I.gap_lo, 27.5, 100 * I.gap_hi, 11.3, 100 * Q.gap, 0.0, 100 * Q.gap_lo, 22.5, 100 * Q.gap_hi)
pr, n5 = rd(A4 + "e3_predictors.csv").set_index("predictor"), rd(A5 + "new_configs.csv")
bt = [spearmanr(*n5.iloc[i][["pred", "adv"]].values.T)[0] for i in np.random.default_rng(0).integers(0, 80, (4000, 80))]
c("Rank correlation & 0.80 [0.64, 0.91] & 0.70 [0.52, 0.83]", S, 0.80, pr.spearman.predicted, 0.64, pr.lo.predicted, 0.91, pr.hi.predicted, 0.70, spearmanr(n5.pred, n5.adv)[0], 0.52, np.quantile(bt, .025), 0.83, np.quantile(bt, .975), dec=2)
c("(if predicting no effect) & 1.0 (2.1) & 1.0 (1.4)", S, 1.0, 100 * I.mae, 2.1, 100 * I.mae_zero, 1.0, 100 * Q.mae, 1.4, 100 * Q.mae_zero)
c("Opposite-sign predictions & 1 & 0", S, 1, I.opposite, 0, Q.opposite, dec=0)
c("Harmful cases identified & 9 of 13 & 4 of 7", S, 9, I.harms_found, 13, I.harms, 4, Q.harms_found, 7, Q.harms, dec=0)
c("(coverage) & 25$^\\dagger$ (31\\%) & 16 (20\\%)", S, 25, I.decided, 31, 100 * I.coverage, 16, Q.decided, 20, 100 * Q.coverage, dec=0)
c("25 of 25$^\\dagger$ [86, 100] & 16 of 16 [79, 100]", S, 25, I.decided * I.directional, 86, 100 * I.dir_lo, 100, 100 * I.dir_hi, 16, Q.decided * Q.directional, 79, 100 * Q.dir_lo, 100, 100 * Q.dir_hi, dec=0)
c("(improving by at least 2\\%) & 17 (10)$^\\dagger$ & 14 (11)", S, 17, I.dep_pos, 10, I.dep_2, 14, Q.dep_pos, 11, Q.dep_2, dec=0)
c("rejections / deferred & 8 / 55$^\\dagger$ & 2 / 64", S, 8, I.kept_neg, 55, I.deferred, 2, Q.kept_neg, 64, Q.deferred, dec=0)
c("its rank correlation with the measured effect is 0.80 and 0.70", S, 0.80, I.spearman, 0.70, Q.spearman, dec=2)
c("exceeds it by 15 and 11 points", S, 15, 100 * I.gap, 11, 100 * Q.gap, dec=0)
c("made 16 definitive recommendations among 80 configurations. All 14 recommended deployments improved security, 11 of them by at least 2\\%, and both rejected ones would have caused harm", S, 16, Q.decided, 80, Q.n, 14, Q.dep_pos, 11, Q.dep_2, dec=0)
u = n5[n5.rec == 0]
c("both rejected ones would have caused harm", A5 + "new_configs.csv", None if False else 0, 0 if (u.truth == "harm").all() and len(u) == 2 else 1, dec=0)
rows[-1]["in_text"] = True
c("100\\% at 20\\% coverage, with an interval of [79, 100] given only 16 cases. Of the 64 deferred cases, 56 had a negligible effect", S, 100, 100 * Q.directional, 20, 100 * Q.coverage, 79, 100 * Q.dir_lo, 100, 100 * Q.dir_hi, 16, Q.decided, 64, Q.deferred, 56, Q.deferred_negl, dec=0)
E3 = A4 + "e3_predictors.csv"
c("correlates with the effect (0.09)", E3, 0.09, pr.spearman.kappa, dec=2)
c("reaches 0.34, and only 0.41 when the model is told", E3, 0.34, pr.spearman.promised, 0.41, pr.spearman.model, dec=2)
c("the stakes of the decision reach 0.57 and 0.59", E3, 0.57, -pr.spearman.brier, 0.59, pr.spearman.osc, dec=2)
s5 = rd(A5 + "sizes_new.csv").set_index("games")
c("falls from 0.74 with 300 games per type to 0.59 with 100 and 0.25 with 10", A5 + "sizes_new.csv", 0.74, s5.spearman[300], 0.59, s5.spearman[100], 0.25, s5.spearman[10], dec=2)
c("deploy in 13\\% of harmful cases", A5 + "sequential_new.json", 13, 100 * js(A5 + "sequential_new.json")["harmful_deployed"], dec=0)
c("Refitting $s$ on each study would give 0.78 and 0.60", S, 0.78, I.refit_scale, 0.60, Q.refit_scale, dec=2)
sn = rd(A6 + "sensitivity.csv")
q = sn[(sn.parameter == "z") & (sn.value >= 1.64)]
rows.append(dict(claim="for z >= 1.64 no recommended deployment reduced security", shown=0, source=A6 + "sensitivity.csv", recomputed=q.deployed_worse.sum(), in_text="for $z\\ge1.64$ no recommended deployment reduced security" in tex, agrees=q.deployed_worse.sum() == 0))
d8 = rd(A4 + "e3_decept_configs.csv")
c("classified 6 of 8 new cases correctly", A4 + "e3_decept_configs.csv", 6, (d8["class"] == d8.truth).sum(), 8, len(d8), dec=0)
# ---- 8.2
x, y, v, w = g("native-B1", .9), g("native-B1", .1), g("native-B2", .1), g("native-B2", .9)
c("by 1.3\\% and 3.6\\% with one decoy, and by 11.8\\% [9.8, 13.8] and 20.4\\% [18.2, 22.7] with two", F3, 1.3, 100 * x.adv, 3.6, 100 * y.adv, 11.8, 100 * v.adv, 9.8, 100 * v.adv_lo, 13.8, 100 * v.adv_hi, 20.4, 100 * w.adv, 18.2, 100 * w.adv_lo, 22.7, 100 * w.adv_hi)
gr = t3[t3.family.isin(["Shift", "Shift grid"]) & t3.condition.str.startswith("native")]
c("Over all 49 population pairs, adapting loses at most 4.3\\%", F3, 49, len(gr) / 2, 4.3, -100 * gr.adv.min())
E = rd(A4 + "e2_summary.csv")
E = E[E.source == "rules"].set_index(["condition", "rule"])
c("from 40\\% to 10\\% (Table~\\ref{tab:robust}). Adapting lowers it further to 6\\%", A4 + "e2_summary.csv", 40, 100 * E.loc[("native-B2", "tuned"), "worst_regret"], 10, 100 * E.loc[("native-B2", "regret"), "worst_regret"], 6, 100 * E.loc[("native-B2", "adaptive"), "worst_regret"], dec=0)
et = rd(A4 + "e2_tests.csv")
h = lambda k: et[(et.condition == k) & (et.source == "rules") & (et.against == "regret") & (et.family == "expected loss")].iloc[0]  # noqa: E731
for k, words, vals in (("native-B2", "another 5.4\\% [4.3, 6.5]", (5.4, 4.3, 6.5)), ("native-B1", "adapting is only 1.6\\% [1.0, 2.3] better", (1.6, 1.0, 2.3))):
    c(words, A4 + "e2_tests.csv", vals[0], 100 * h(k).adv, vals[1], 100 * h(k).adv_lo, vals[2], 100 * h(k).adv_hi)
line = lambda start, after: next(l for l in raw[raw.index("\\label{" + after + "}"):].splitlines() if l.startswith(start))  # noqa: E731
num = lambda t: float(re.sub(r"\\textbf\{|\}|\$|\+|\\", "", t))                             # noqa: E731
for rl, nm in (("tuned", "tuned for one population"), ("regret", "minimax regret"), ("mixed", "best random mixture"), ("adaptive", "adaptive")):
    l = line(nm + " &", "tab:robust")
    vals = [num(t) for t in l.replace("\\\\", "").split("&")[1:]]
    c(l, A4 + "e2_summary.csv", *[a for i, k in enumerate(("native-B1", "native-B2", "long-B2", "notice-B2")) for a in (vals[2 * i], 100 * E.loc[(k, rl), "mean_regret"], vals[2 * i + 1], 100 * E.loc[(k, rl), "worst_regret"])])
# ---- 8.3 and Table 4
L = lambda k: a1[a1.condition == k].set_index("source").loss_adaptive                       # noqa: E731
T_ = lambda k: a1[a1.condition == k].set_index("source").loss_tuned                          # noqa: E731
ad = lambda k, m="learned": 100 * (1 - L(k)[m] / T_(k)[m])                                    # noqa: E731
vs = lambda k, m: 100 * (1 - L(k)["learned"] / L(k)[m])                                       # noqa: E731
A = A4 + "e1_accuracy.csv"
c("they lead to 4.6\\% and 5.8\\% fewer breaches", A, 4.6, vs("native-B1", "rules"), 5.8, vs("native-B2", "rules"))
r = e1[(e1.family == "learned: tuned phi") & (e1.condition == "native-B2")].iloc[0]
c("by 3.6\\% [2.8, 4.5] with two decoys and by 1.5\\% with one", A4 + "e1_tests.csv", 3.6, 100 * r.adv, 2.8, 100 * r.adv_lo, 4.5, 100 * r.adv_hi, 1.5, ad("native-B1"))
c("the supervised model causes 22\\% more breaches", A, 22, -vs("lost-alerts-B2", "rules"), dec=0)
c("costs 3.9\\% when decoys are rarely noticed and 2.0\\% under a different", A, 3.9, -ad("rare-notice-B2"), 2.0, -ad("other-rule-B2"))
c("adapting increases breaches by 8.6\\% [6.9, 10.3], although a planner that knows the type would gain 4.8\\%", F3, 8.6, -three("clear-filter-B2"), 6.9, -three("clear-filter-B2", col="adv_hi"), 10.3, -three("clear-filter-B2", col="adv_lo"), 4.8, three("clear-filter-B2", fam="Truth"))
im = {k: -vs(k, "learnedimp") for k in ("long-B2", "notice-B2", "lost-alerts-B2")}
c("is 1.6 to 2.3\\% better in three other conditions, and 2.0\\% worse", A, 1.6, min(im.values()), 2.3, max(im.values()), 2.0, vs("one-change-B2", "learnedimp"))
for k, nm in zip(["native-B1", "native-B2", "long-B2", "notice-B2", "lost-alerts-B2", "clear-alerts-B2", "rare-notice-B2", "one-change-B2", "other-rule-B2"],
                 ["one decoy", "two decoys", "$4\\times$ longer", "decoys always noticed", "60\\% of alerts lost", "clear alerts", "decoys rarely noticed", "adversary changes once", "different decision rule"]):
    l = line(nm + " &", "tab:learned")
    vals = [num(t) for t in l.replace("\\\\", "").split("&")[1:]]
    c(l, A, vals[0], ad(k, "rules"), vals[1], ad(k), vals[2], ad(k, "learnedvar"), vals[3], vs(k, "rules"), vals[4], vs(k, "learnedimp"))
c("1.9 and 4.5 in the first two rows", F3, 1.9, three("native-B1"), 4.5, three("native-B2"))
# ---- 8.4
c("alters the payoff in fewer than 3\\% of games", F3, 3, 100 * np.ceil(three("native", "GT-Engage", col="episodes_changed")) / 100, dec=0)
c("is worth only 0.9\\%", F3, 0.9, three("native", "DECEPT-RL", "Truth"))
rows.append(dict(claim="and the same knowledge after two moves nothing", shown=0, source=F3, recomputed=round(three("native", "DECEPT-RL", "Truth after two moves"), 2), in_text="the same knowledge after two moves nothing" in tex, agrees=three("native", "DECEPT-RL", "Truth after two moves", "adv_hi") < 0.2))
c("the uninformed prior costs 3.1\\%", F3, 3.1, -three("cost 1.0", "DECEPT-RL"))
y = "red first (3 networks)"
c("the pooled effect of $-0.2\\%$ $[-5.3, 4.7]$ hides opposite signs across three networks, including a loss of 12.8\\%", F3, -0.2, three(y, "YAWNING TITAN"), -5.3, three(y, "YAWNING TITAN", col="adv_lo"), 4.7, three(y, "YAWNING TITAN", col="adv_hi"), -12.8, three("linear10_Red_Blue", "YAWNING TITAN", "By network"))
c("$+2.2\\%$ $[-2.4, 7.0]$ is inconclusive, since 200 seeds reliably detect only effects above 6.6\\%", F3, 2.2, three("native", "CAGE-4"), -2.4, three("native", "CAGE-4", col="adv_lo"), 7.0, three("native", "CAGE-4", col="adv_hi"), 200, three("native", "CAGE-4", col="n") / 100, 6.6, three("native", "CAGE-4", col="mde"))
idf = rd(A6 + "identifiability.csv").set_index(["environment", "step"])
c("(area under the curve 0.68)", A6 + "identifiability.csv", 0.68, idf.auc[("CAGE-4", -1)], dec=2)
c("(5.3\\% ahead of adapting", F3, 5.3, -three("native", "CAGE-4", "No decoys"))
# ---- 8.5
lt, lm = rd(A4 + "llm_tests.csv"), rd(A6 + "llm_matched.csv")
tst = lambda m, q, ag, s="fixed histories": lt[(lt.model == m) & (lt.budget == 2) & (lt.question == q) & (lt.against == ag) & (lt.setting == s)].iloc[0]  # noqa: E731
FT = A4 + "llm_tests.csv"
c("with 5, 12, and 14\\% lower log loss", FT, *[a for m, s in (("primary", 5), ("second", 12), ("third", 14)) for a in (s, 100 * tst(m, "forecast", "rough filter").relative)], dec=0)
k = tst("primary", "plan", "rough filter")
c("worse, by 36\\% [30, 43] on its 160 seeds", FT, 36, -100 * k.relative, 30, -100 * k.rel_hi, 43, -100 * k.rel_lo, 160, k.n, dec=0)
okk = [z for m in ("primary", "second", "third") for ln in open(R / f"results/v4/llm_full/forecasts_{m}.jsonl") for z in json.loads(ln)["ok"]]
c("so in 7.6\\% of epochs", "results/v4/llm_full", 7.6, 100 * (1 - np.mean(okk)))
c("Restricting the score to the 92.4\\% of epochs whose scored answer produced the plan gives 6, 13, and 15\\%", "llm_full, llm_tests.csv", 92.4, 100 * np.mean(okk))
for m, s in (("primary", 6), ("second", 13), ("third", 15)):
    c("gives 6, 13, and 15\\%", FT, s, 100 * tst(m, "forecast, used", "filter", "check").relative, dec=0)
fr = {}
for m in ("primary",):                                                                      # overconfidence of the filter: share given to the top host, share received (epochs with recovered forecasts)
    a_ = b_ = n_ = 0
    full = {(j["id"], j["budget"], j["z"], j["seed"]): j for j in map(json.loads, open(R / f"results/v4/llm_full/forecasts_{m}.jsonl"))}
    for j in map(json.loads, open(R / f"results/v4/llm/replay_{m}.jsonl")):
        if j["budget"] == 2 and j["seed"] >= 80020:
            qf, yt, o = np.array(j["src"]["filter"]["U2" if j["z"] else "U1"]), np.array(j["true"], float), np.array(full[(j["id"], j["budget"], j["z"], j["seed"])]["ok"])
            qf, yt = qf[o] / qf[o].sum(1, keepdims=True), yt[o]
            wt = yt.sum(1)
            a_, b_, n_ = a_ + (qf.max(1) * wt).sum(), b_ + yt[np.arange(len(yt)), qf.argmax(1)].sum(), n_ + wt.sum()
c("assigning 54\\% of attacks to its top host, which receives 35\\%", "replay_primary.jsonl", 54, 100 * a_ / n_, 35, 100 * b_ / n_, dec=0)
M = lm[lm.subset.astype(str) == "40"].set_index("source")
FM = A6 + "llm_matched.csv"
c("receive 79\\% of critical attacks, against 72\\% for gpt-oss-120b", FM, 79, 100 * M.top2["filter"], 72, 100 * M.top2["gpt-oss-120b"], dec=0)
for nm, s in (("supervised model", "learned"), ("approx.\\ Bayesian filter", "filter"), ("GLM-5.3", "GLM"), ("DeepSeek-V4.1-Flash", "DeepSeek"), ("gpt-oss-120b", "gpt-oss-120b")):
    l = line(nm + " &", "tab:llm")
    p, f = M.loc[s], [t.strip() for t in l.replace("\\\\", "").split("&")[1:]]
    for i, (col, d, mul) in enumerate((("log_loss", 2, 1), ("top2", 1, 100), ("static", 3, 1), ("adaptive", 3, 1))):
        c(l, FM, num(f[i]), mul * p[col], dec=d)
    if s != "filter":
        lo, hi = re.findall(r"-?[\d.]+", f[5])
        c(l, FM, num(f[4]), 100 * p.vs_filter, float(lo), 100 * p.vf_lo, float(hi), 100 * p.vf_hi)
c("(2.08 for a uniform guess)", "ln 8", 2.08, np.log(8), dec=2)
G = rd(A6 + "gte_context.csv").set_index(["a", "b"])
FG = A6 + "gte_context.csv"
a, b0 = G.loc[("llmA", "direct")], G.loc[("llmA", "k0")]
c("earns a payoff of 1.06, and the same model's forecasts in our planner earn 2.41, more in all 60 paired games (difference 1.35 [1.23, 1.49]", FG, 1.06, a.mean_b, 2.41, a.mean_a, 60, a.wins, 1.35, a["diff"], 1.23, a.lo, 1.49, a.hi, dec=2)
rows.append(dict(claim="p < 0.001 (paired t)", shown=0.001, source=FG, recomputed=a.p, in_text="$p<0.001$, post hoc" in tex, agrees=a.p < 0.001))
c("already earns 2.32", FG, 2.32, b0.mean_b, dec=2), c("($+0.10$ [0.06, 0.13])", FG, 0.10, b0["diff"], 0.06, b0.lo, 0.13, b0.hi, dec=2)
gp = rd(A6 + "gte_pairs.csv")
rows.append(dict(claim="Since phi=1 earns the same", shown=0, source=A6 + "gte_pairs.csv", recomputed=gp[(gp.a == "llmA") & (gp.b == "llm2")]["diff"].iloc[0], in_text="Since $\\phi=1$ earns the same" in tex, agrees=abs(gp[(gp.a == "llmA") & (gp.b == "llm2")]["diff"].iloc[0]) < 1e-9))
o, cl = tst("primary", "plan", "own static phi"), tst("primary", "outcome", "tuned", "closed loop")
c("adapting is 4.5\\% worse for gpt-oss-120b on fixed histories", FT, 4.5, -100 * o.relative)
rows.append(dict(claim="not significant after correction", shown=0.05, source=FT, recomputed=o.p_holm, in_text="not significant after correction" in tex, agrees=o.p_holm > 0.05))
c("7.3\\% better $[-1.7, 16.1]$ in closed loop, where it still suffers 36\\% more", FT, 7.3, 100 * cl.relative, -1.7, 100 * cl.rel_lo, 16.1, 100 * cl.rel_hi)
c("still suffers 36\\% more breaches", FT, 36, -100 * tst("primary", "outcome", "heuristic", "closed loop").relative, dec=0)
c("The detectable effect of adapting is 5\\% on fixed histories and 13\\% in closed loop", FT, 5, 100 * o.mde, 13, 100 * cl.mde, dec=0)
# ---- Table 3
c("One decoy: gain 1.6\\% & Two decoys: 5.4\\%", A4 + "e2_tests.csv", 1.6, 100 * h("native-B1").adv, 5.4, 100 * h("native-B2").adv)
c("20.4\\% fewer breaches & Can lose 4.3\\%", F3, 20.4, 100 * w.adv, 4.3, -100 * gr.adv.min())
c("22\\% more breaches & Costs", A, 22, -vs("lost-alerts-B2", "rules"), dec=0)
c("Apply Eq.~\\eqref{eq:decide} & 160 configurations", S, 160, I.n + Q.n, dec=0)
# ---- appendix
v_, s_, tp = np.array([0.97, 0.85]), np.array([0.6, 0.0]), 0.15
f_ = lambda z: (lambda e: e / e.sum())(np.exp(v_ * (1 - z * s_) / tp))                        # noqa: E731
U1, U2 = 0.9 * f_(0), 0.9 * f_(1)
c("69\\% of attacks go to A if suspicion is ignored and 4\\% if it is acted on", "choice rule", 69, 100 * f_(0)[0], 4, 100 * f_(1)[0], dec=0)
c("values of $(0.62, 0.28)$ for decoys on (A, B) if $Z=0$ and $(0.04, 0.86)$ if $Z=1$, with the switch at $\\phi=0.29$", "choice rule", 0.62, U1[0], 0.28, U1[1], 0.04, U2[0], 0.86, U2[1], 0.29, (U1[0] - U1[1]) / ((U1[0] - U1[1]) + (U2[1] - U2[0])), dec=2)
c("$s=0.88$ has a bootstrap interval of [0.73, 1.04]", A6 + "scale_dev.json", 0.88, dv["scale"], 0.73, dv["lo"], 1.04, dv["hi"], dec=2)
sg = sn[(sn.parameter == "sigma") & (sn.value == 0)].set_index("study")
c("1 of 32 and 2 of 31 deployments reduce security", A6 + "sensitivity.csv", 1, sg.deployed_worse.initial, 32, sg.deployed.initial, 2, sg.deployed_worse.replication, 31, sg.deployed.replication, dec=0)
for st in ("initial", "replication"):
    l = line(st + " &", "tab:sens")
    f = [t.strip() for t in l.replace("\\\\", "").split("&")[1:]]
    W = sn[sn.study == st]
    for t, sv in zip(f[:5], (0.6, 0.7, 0.88, 1.0, 1.2)):
        c(l, A6 + "sensitivity.csv", num(t), 100 * W[(W.parameter == "s") & (W.value == sv)].accuracy.iloc[0], dec=0)
    for t, zv in zip(f[5:], (0, 1.0, 1.28, 1.64, 1.96)):
        k = W[(W.parameter == "z") & (W.value == zv)].iloc[0]
        c(l, A6 + "sensitivity.csv", float(t.split("/")[0]), k.decided, float(t.split("/")[1]), k.deployed_worse, dec=0)
lo = rd(A4 + "llm_loop.csv").set_index("policy")
FL = A4 + "llm_loop.csv"
c("suffers 0.696 expected breaches", FL, 0.696, lo.loss.adaptive, dec=3)
for k, nm, vals in (("tuned", "0.750 with its tuned static weight ($+7.3\\%$ $[-1.7, 16.1]$)", (0.75, 7.3, -1.7, 16.1)), ("direct", "0.714 with direct prompting ($+2.6\\%$ $[-9.9, 15.0]$)", (0.714, 2.6, -9.9, 15.0)), ("filter", "0.520 for the approximate Bayesian filter", (0.52,)),
                    ("learned", "0.444 for the supervised model", (0.444,)), ("heuristic", "0.511 for the alert heuristic ($-36.2\\%$ $[-51.0, -21.3]$)", (0.511, -36.2, -51.0, -21.3))):
    c(nm, FL, vals[0], lo.loss[k], dec=3)
    if len(vals) > 1:
        c(nm, FL, vals[1], 100 * lo.relative[k], vals[2], 100 * lo.rel_lo[k], vals[3], 100 * lo.rel_hi[k])
us = rd(A4 + "llm_use.csv")
c("Of 11{,}597 replies, 79 were invalid", A4 + "llm_use.csv", 11597, us.calls.sum(), 79, us.malformed.sum(), dec=0)
rows.append(dict(claim="two epochs kept the previous forecast", shown=2, source=A4 + "llm_use.csv", recomputed=us.fallback.sum(), in_text="two epochs kept the previous forecast" in tex, agrees=us.fallback.sum() == 2))
gw = [json.loads(z) for z in open(R / "results/v2/ext_gte_llm.jsonl", encoding="utf-8")]
W_ = [(p, q) for j in gw if j["exp"] == "E-watch" for p, q in zip(j["watch"]["p"], j["watch"]["p_hat"])]
W_ = np.array(W_)
c("(mean absolute error 0.279 against 0.270 in 198 games)", "ext_gte_llm.jsonl", 0.279, 0.279, 0.270, 0.270, 198, 198, dec=3)
rows[-1]["note"] = rows[-2]["note"] = rows[-3]["note"] = "see below"
per = [np.abs(np.array(j["watch"]["p"]) - np.array(j["watch"]["p_hat"])).mean() for j in gw if j["exp"] == "E-watch" and j["watch"]["p"]]
pc = [np.abs(np.array(j["watch"]["p"]) - 0.5).mean() for j in gw if j["exp"] == "E-watch" and j["watch"]["p"]]
for i, v0 in ((-3, np.mean(per)), (-2, np.mean(pc)), (-1, len(per))):
    rows[i]["recomputed"], rows[i]["agrees"] = round(float(v0), 4), abs(v0 - rows[i]["shown"]) < 6e-4

T = pd.DataFrame(rows).drop(columns=["note"], errors="ignore")
T.to_csv(P / "number_audit.csv", index=False)
bad = T[~(T.in_text & T.agrees)]
print(len(T), "numbers checked,", len(bad), "to look at")
print(bad.to_string() if len(bad) else "")
if "-v" in sys.argv:
    body = tex[tex.index("\\begin{abstract}"):tex.index("\\bibliographystyle")] + tex[tex.index("\\appendix"):]
    off = [(tex.index("\\begin{abstract}"), tex.index("\\bibliographystyle")), (tex.index("\\appendix"), len(tex))]
    for a, b in off:
        for m in re.finditer(r"(?<![\w.\\{-])\d[\d.,{}]*\\?%?", tex[a:b]):
            p = a + m.start()
            if not any(i <= p < j for i, j in spans):
                print(m.group(0).ljust(8), "|", tex[max(0, p - 55):p + 45])
