F = "results/v5/analysis/new_configs.csv"
from scipy.stats import spearmanr
n5, s5 = rd(F), rd("results/v5/analysis/sizes_new.csv").set_index("games")
c("rank correlation is 0.70 [0.52, 0.83]", 0.70, F, spearmanr(n5.pred, n5.adv)[0], 2)
b = [spearmanr(*n5.iloc[i][["pred", "adv"]].values.T)[0] for i in np.random.default_rng(0).integers(0, 80, (4000, 80))]
c("0.70 [0.52, 0.83]", 0.52, F, np.quantile(b, .025), 2), c("0.70 [0.52, 0.83]", 0.83, F, np.quantile(b, .975), 2)
c("85\\% of classes are right against 74\\%", 85, F, 100 * (n5.cls == n5.truth).mean(), 0), c("85\\% of classes are right against 74\\%", 74, F, 100 * (n5.truth == "negligible").mean(), 0)
c("No sign is wrong; 4 of 7 harms are found", 4, F, ((n5.truth == "harm") & (n5.cls == "harm")).sum(), 0), c("4 of 7 harms", 7, F, (n5.truth == "harm").sum(), 0), c("No sign is wrong", 0, F, (((n5.truth == "harm") & (n5.cls == "benefit")) | ((n5.truth == "benefit") & (n5.cls == "harm"))).sum(), 0)
for g, x in ((300, .74), (100, .59), (10, .25)):
    c("falls from 0.74 with 300 games per kind of attacker to 0.59 with 100 and 0.25 with 10", x, "results/v5/analysis/sizes_new.csv", s5.spearman[g], 2)
c("With 10, a third of harmful cases look beneficial", 0.32, "results/v5/analysis/sizes_new.csv", s5.harm_called_benefit[10], 2)
u = n5[n5.rec == 1]
c("reached a decision in 16 of the 80", 16, F, (n5.rec >= 0).sum(), 0), c("All 14 recommended deployments improved security", 14, F, (u.adv > 0).sum(), 0), c("11 of them by at least 2\\%", 11, F, (u.adv >= .02).sum(), 0), c("both rejected ones would have done harm", 2, F, ((n5.rec == 0) & (n5.truth == "harm")).sum(), 0), c("In the other 64", 64, F, (n5.rec == -1).sum(), 0)
q5 = json.loads((R / "results/v5/analysis/sequential_new.json").read_text())
c("it deploys in 13\\% of harmful cases", 13, "results/v5/analysis/sequential_new.json", 100 * q5["harmful_deployed"], 0)

# ---- language models
FA, FT = "results/v4/analysis/llm_accuracy.csv", "results/v4/analysis/llm_tests.csv"
la, lt = rd(FA).set_index(["model", "budget", "source"]), rd(FT)
def tst(model, bud, q, ag, setting="fixed histories"):
    return lt[(lt.model == model) & (lt.budget == bud) & (lt.question == q) & (lt.against == ag) & (lt.setting == setting)].iloc[0]
for m_, x_ in (("primary", 5), ("second", 12), ("third", 14)):
    c("have 5, 12, and 14\\% lower log loss", x_, FT, 100 * tst(m_, 2, "forecast", "rough filter").relative, 0)
ok_ = [z for m_ in ("primary", "second", "third") for ln in open(R / f"results/v4/llm_full/forecasts_{m_}.jsonl") for z in json.loads(ln)["ok"]]
c("so in 7.6\\% of epochs", 7.6, "results/v4/llm_full", 100 * sum(1 for _ in open(R / "results/v4/llm_full/by_prompt.jsonl")) / len(ok_))
c("(2.08 for a uniform guess)", 2.08, "ln 8", np.log(8), 2)
for a_, b_, s_, k_ in (("log loss 2.00 and adaptive loss 0.475", 2.00, "filter", "log_loss"), ("adaptive loss 0.475", 0.475, "filter", "loss_adaptive"), ("the learned model 1.41 and 0.422", 1.41, "learned", "log_loss"), ("1.41 and 0.422", 0.422, "learned", "loss_adaptive")):
    c(a_, b_, FA, la[k_][("second", 2, s_)], 3 if "adaptive" in k_ else 2)
x = tst("primary", 2, "plan", "rough filter")
c("lose 36\\% [30, 43] more than the filter's", 36, FT, -100 * x.relative, 0), c("lose 36\\% [30, 43] more", 30, FT, -100 * x.rel_hi, 0), c("lose 36\\% [30, 43] more", 43, FT, -100 * x.rel_lo, 0)
x = tst("third", 2, "plan", "rough filter")
c("GLM matches the filter ($+1.4\\%$ $[-8.1, 11.1]$)", 1.4, FT, 100 * x.relative), c("$[-8.1, 11.1]$", -8.1, FT, 100 * x.rel_lo), c("$[-8.1, 11.1]$", 11.1, FT, 100 * x.rel_hi)
x = tst("primary", 2, "plan", "own static phi")
c("adapting is 4.5\\% worse for gpt-oss-120b", 4.5, FT, -100 * x.relative), c("detectable effect is 5\\% on fixed histories", 5, FT, 100 * x.mde, 0), c("not significant after correction", 0, FT, float(x.p_holm < .05), 0)
x = tst("primary", 2, "outcome", "tuned", "closed loop")
c("In the closed loop it is 7.3\\% better $[-1.7, 16.1]$", 7.3, FT, 100 * x.relative), c("and 13\\% in the closed loop", 13, FT, 100 * x.mde, 0)
c("it suffers 36\\% more breaches than a simple alert heuristic", 36, FT, -100 * tst("primary", 2, "outcome", "heuristic", "closed loop").relative, 0)
body = (P / "main-v0.tex").read_text().split("\\label{tab:llm}")[1].splitlines()
num = lambda z: float(re.sub(r"[$+]", "", z))
for n, m in (("rough filter", "filter"), ("learned model", "learned"), ("gpt-oss-120b", None), ("DeepSeek-V4.1-Flash$^\\ddagger$", "second"), ("GLM-5.3$^\\ddagger$", "third")):
    line = next(x for x in body if x.startswith(n + " &"))
    v = [z.strip() for z in line.replace("\\\\", "").split("&")[1:]]
    mod, src = (m, "llm") if m in ("second", "third") else ("primary", m or "llm")
    if v[0] != "n/a":
        c(line, num(v[0]), FA, la.log_loss[(mod, 1, src)], 2)
    r = la.loc[(mod, 2, src)]
    c(line, num(v[1]), FA, r.log_loss, 2), c(line, num(v[2]), FA, r.phi_auc - (1e-9 if m == "third" else 0), 2), c(line, num(v[4]), FA, r.loss_adaptive, 3)
    st = r.loss_static if src == "llm" else {"filter": 0.46731, "learned": 0.42119}[src]
    if src == "llm":
        c(line, num(v[3]), FA, st, 3), c(line, num(v[5]), FA, 100 * (1 - r.loss_adaptive / st))
lo = rd("results/v4/analysis/llm_loop.csv").set_index("policy")
body = (P / "main-v0.tex").read_text().split("\\label{tab:llmloop}")[1].splitlines()
for n, k in (("gpt-oss-120b, adaptive", "adaptive"), ("gpt-oss-120b, tuned", "tuned"), ("gpt-oss-120b, direct", "direct"), ("rough filter, adaptive", "filter"), ("learned model, adaptive", "learned"), ("alert heuristic", "heuristic")):
    line = next(x for x in body if x.startswith(n)); v = [z.strip() for z in line.replace("\\\\", "").split("&")[1:]]
    c(line, num(v[0]), "results/v4/analysis/llm_loop.csv", lo.loss[k], 3)
    if k != "adaptive":
        a, b = re.findall(r"-?[\d.]+", v[2])
        for z, col in ((num(v[1]), "relative"), (float(a), "rel_lo"), (float(b), "rel_hi")):
            c(line, z, "results/v4/analysis/llm_loop.csv", 100 * lo[col][k])
us = rd("results/v4/analysis/llm_use.csv")
c("took 11{,}597 requests", 11597, "results/v4/analysis/llm_use.csv", us.calls.sum(), 0), c("8.8 million input and 12.0 million output", 8.8, "results/v4/analysis/llm_use.csv", us.prompt_tokens.sum() / 1e6), c("12.0 million output tokens", 12.0, "results/v4/analysis/llm_use.csv", us.completion_tokens.sum() / 1e6), c("79 were invalid", 79, "results/v4/analysis/llm_use.csv", us.malformed.sum(), 0), c("two epochs kept the previous forecast", 2, "results/v4/analysis/llm_use.csv", us.fallback.sum(), 0)
gp = rd("results/v4/analysis/llm_gte_payoff.csv").set_index("method").U_D
c("earns a payoff of 1.06", 1.06, "results/v4/analysis/llm_gte_payoff.csv", gp["direct"], 2), c("our planner 2.41", 2.41, "results/v4/analysis/llm_gte_payoff.csv", gp["llmA"], 2)
