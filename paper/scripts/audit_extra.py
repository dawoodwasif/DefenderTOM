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
c("With 10 games, a third of the harmful configurations look beneficial", 0.32, "results/v5/analysis/sizes_new.csv", s5.harm_called_benefit[10], 2)
u = n5[n5.rec == 1]
c("reached a decision in 16 of the 80", 16, F, (n5.rec >= 0).sum(), 0), c("All 14 recommended deployments improved security", 14, F, (u.adv > 0).sum(), 0), c("11 of them by at least 2\\%", 11, F, (u.adv >= .02).sum(), 0), c("both rejected ones would have done harm", 2, F, ((n5.rec == 0) & (n5.truth == "harm")).sum(), 0), c("In the other 64", 64, F, (n5.rec == -1).sum(), 0)
q5 = json.loads((R / "results/v5/analysis/sequential_new.json").read_text())
c("the rule deploys in 13\\% of harmful cases", 13, "results/v5/analysis/sequential_new.json", 100 * q5["harmful_deployed"], 0)
