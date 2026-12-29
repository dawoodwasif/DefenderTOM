"""Checks every reported number against the result file it comes from. python audit_numbers.py REPO PAPER_DIR
Each entry: words that must stand in main-v0.tex, the printed value, the decimals, the source, and the value computed from it now."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R, P = Path(sys.argv[1]), Path(sys.argv[2])
tex = re.sub(r"\s+", " ", (P / "main-v0.tex").read_text())
A3, A4 = "results/v3/analysis/", "results/v4/analysis/"
rd = lambda f: pd.read_csv(R / f)                                     # noqa: E731
t3, e1, a1 = rd(A3 + "confirm_tests.csv"), rd(A4 + "e1_tests.csv"), rd(A4 + "e1_accuracy.csv")
es, et, ec, pr = rd(A4 + "e2_summary.csv"), rd(A4 + "e2_tests.csv"), rd(A4 + "e3_configs.csv"), rd(A4 + "e3_predictors.csv").set_index("predictor")
sm = json.loads((R / A4 / "e3_summary.json").read_text())
rows = []


def c(words, shown, src, val, dec=1):
    ok = re.sub(r"\s+", " ", words) in tex
    rows.append(dict(claim=words, shown=shown, source=src, recomputed=round(float(val), dec + 2), in_text=ok, agrees=abs(round(float(val), dec) - shown) < 10 ** -dec * 0.51 + 1e-9 and (abs(float(val) - shown) <= 0.5001 * 10 ** -dec + 1e-9)))


def three(cond, env="CAN-Alloc", fam="Primary", col="adv"):
    g = t3[(t3.environment == env) & (t3.condition == cond) & (t3.family == fam)]
    assert len(g) == 1, (cond, len(g))
    return 100 * g[col].iloc[0]


# ---- prediction (E3)
F = A4 + "e3_predictors.csv"
c("between predicted and measured advantage is 0.80 [0.64, 0.91]", 0.80, F, pr.spearman.predicted, 2), c("0.80 [0.64, 0.91]", 0.64, F, pr.lo.predicted, 2), c("0.80 [0.64, 0.91]", 0.91, F, pr.hi.predicted, 2)
c("with a rank correlation of 0.09", 0.09, F, pr.spearman.kappa, 2), c("promises itself reaches 0.34", 0.34, F, pr.spearman.promised, 2), c("when told the attacker's kind reaches only 0.41", 0.41, F, pr.spearman.model, 2)
F = A4 + "e3_summary.json"
c("class is right in 80\\% of cases", 80, F, 100 * sm["accuracy"], 0), c("against 65\\% for always answering", 65, F, 100 * sm["always_most_common"], 0), c("mean absolute error is 1.0 percentage points", 1.0, F, 100 * sm["mean_abs_error"])
c("half that of predicting no effect", 0.5, F, sm["mean_abs_error"] / sm["mean_abs_error_zero"]), c("One prediction had the wrong sign", 1, F, sm["opposite"], 0)
c("adapting everywhere gains 0.1\\% on average", 0.1, F, 100 * sm["gain_always"]), c("where the pilot predicts harm gains 0.7\\%", 0.7, F, 100 * sm["gain_when_predicted"]), c("perfect foresight would gain 1.1\\%", 1.1, F, 100 * sm["gain_oracle"])
F = A4 + "e3_configs.csv"
h = ec[ec.truth == "harm"]
c("Of 13 harmful configurations the pilot found 9", 13, F, len(h), 0), c("Of 13 harmful configurations the pilot found 9", 9, F, (h["class"] == "harm").sum(), 0), c("and called the other 4 negligible", 4, F, (h["class"] == "negligible").sum(), 0)
w = ec[(ec["class"] == "harm") & (ec.truth == "benefit")]
c("its pilot had the widest interval of all", 1, F, float((ec.shadow_hi - ec.shadow_lo).idxmax() == w.index[0]), 0)
c("range from $-11.2\\%$ to $+9.5\\%$", -11.2, F, 100 * ec.adv.min()), c("range from $-11.2\\%$ to $+9.5\\%$", 9.5, F, 100 * ec.adv.max())
d = rd(A4 + "e3_decept_configs.csv")
c("classified 6 of 8 new cases correctly", 6, A4 + "e3_decept_configs.csv", (d["class"] == d.truth).sum(), 0), c("classified 6 of 8 new cases correctly", 8, A4 + "e3_decept_configs.csv", len(d), 0)
# ---- population shift (v3)
F = A3 + "confirm_tests.csv"
s = t3[t3.family == "Shift"]
for cond, qt, x, words in (("native-B1", .9, 1.3, "by 1.3\\% and 3.6\\% with one decoy"), ("native-B1", .1, 3.6, "by 1.3\\% and 3.6\\% with one decoy"), ("native-B2", .1, 11.8, "by 11.8\\% [9.8, 13.8]"), ("native-B2", .9, 20.4, "20.4\\% [18.2, 22.7] with two")):
    r = s[s.condition.str.startswith(cond) & (s.qt == qt)].iloc[0]
    c(words, x, F, 100 * r.adv)
    if cond == "native-B2":
        lo, hi = re.search(r"\[([\d.]+), ([\d.]+)\]", words).groups()
        c(words, float(lo), F, 100 * r.adv_lo), c(words, float(hi), F, 100 * r.adv_hi)
g = t3[t3.family.isin(["Shift", "Shift grid"]) & t3.condition.str.startswith("native")]
c("adapting never costs more than 4.3\\%", 4.3, F, -100 * g.adv.min()), c("over all 49 pairs of populations per game", 49, F, len(g) / 2, 0)
# ---- robust static policies (E2)
F = A4 + "e2_summary.csv"
E = es[es.source == "rules"].set_index(["condition", "rule"])
for rule, name in (("tuned", "tuned for one population"), ("regret", "minimax regret"), ("mixed", "best random mixture"), ("adaptive", "adaptive")):
    line = next(x for x in (P / "main-v0.tex").read_text().splitlines() if x.startswith(name + " &"))
    v = [float(z.replace("$", "")) for z in line.replace("\\\\", "").split("&")[1:]]
    for i, k in enumerate(("native-B1", "native-B2", "long-B2", "notice-B2")):
        c(line, v[2 * i], F, 100 * E.loc[(k, rule), "mean_regret"]), c(line, v[2 * i + 1], F, 100 * E.loc[(k, rule), "worst_regret"])
F = A4 + "e2_tests.csv"
for cond, v, words in (("native-B2", (5.4, 4.3, 6.5), "another 5.4\\% [4.3, 6.5]"), ("native-B1", (1.6, 1.0, 2.3), "only 1.6\\% [1.0, 2.3] better than minimax regret")):
    r = et[(et.condition == cond) & (et.source == "rules") & (et.against == "regret") & (et.family == "expected loss")].iloc[0]
    for x, k in zip(v, ("adv", "adv_lo", "adv_hi")):
        c(words, x, F, 100 * r[k])
r = e1[(e1.family == "learned: tuned phi") & (e1.condition == "native-B2")].iloc[0]
c("by 3.6\\% [2.8, 4.5] with two decoys", 2.8, A4 + "e1_tests.csv", 100 * r.adv_lo), c("by 3.6\\% [2.8, 4.5] with two decoys", 4.5, A4 + "e1_tests.csv", 100 * r.adv_hi)
# ---- learned models (E1)
F = A4 + "e1_tests.csv"
C = ["native-B1", "native-B2", "long-B2", "notice-B2", "lost-alerts-B2", "clear-alerts-B2", "rare-notice-B2", "one-change-B2", "other-rule-B2"]
N = ["one decoy", "two decoys", "$4\\times$ longer", "decoys always noticed", "60\\% of alerts lost", "clear alerts", "decoys rarely noticed", "attacker changes once", "different decision rule"]
lines = (P / "main-v0.tex").read_text()
lines = lines[lines.index("\\label{tab:learned}"):].splitlines()
for k, n in zip(C, N):
    line = next(x for x in lines if x.startswith(n + " &"))
    v = [float(re.sub(r"\\textbf\{|\}|\$", "", z)) for z in line.replace("\\\\", "").split("&")[1:]]
    L = a1[a1.condition == k].set_index("source")
    for x, src in zip(v[:3], ("rules", "learned", "learnedvar")):
        c(line, x, A4 + "e1_accuracy.csv", 100 * (1 - L.loss_adaptive[src] / L.loss_tuned[src]))
    c(line, v[3], A4 + "e1_accuracy.csv", 100 * (1 - L.loss_adaptive["learned"] / L.loss_adaptive["rules"])), c(line, v[4], A4 + "e1_accuracy.csv", 100 * (1 - L.loss_adaptive["learned"] / L.loss_adaptive["learnedimp"]))
# ---- boundaries (v3)
F = A3 + "confirm_tests.csv"
c("gained only 0.9\\%", 0.9, F, three("native", "DECEPT-RL", "Truth")), c("while one told after two moves gained nothing", -0.1, F, three("native", "DECEPT-RL", "Truth after two moves")), c("into a loss of 3.1\\%", 3.1, F, -three("cost 1.0", "DECEPT-RL"))
c("alters the payoff in fewer than 3\\% of games", 2.8, F, three("native", "GT-Engage", col="episodes_changed"))
y = "red first (3 networks)"
c("result is $-0.2\\%$ $[-5.3, 4.7]$", -0.2, F, three(y, "YAWNING TITAN")), c("$[-5.3, 4.7]$", -5.3, F, three(y, "YAWNING TITAN", col="adv_lo")), c("$[-5.3, 4.7]$", 4.7, F, three(y, "YAWNING TITAN", col="adv_hi")), c("a loss of 12.8\\% on one", 12.8, F, -three("linear10_Red_Blue", "YAWNING TITAN", "By network"))
c("$+2.2\\%$ $[-2.4, 7.0]$", 2.2, F, three("native", "CAGE-4")), c("$[-2.4, 7.0]$", -2.4, F, three("native", "CAGE-4", col="adv_lo")), c("$[-2.4, 7.0]$", 7.0, F, three("native", "CAGE-4", col="adv_hi")), c("only effects above 6.6\\%", 6.6, F, three("native", "CAGE-4", col="mde")), c("best mean score there, 5.3\\% ahead", 5.3, F, -three("native", "CAGE-4", "No decoys"))
c("adapting increases breaches by 8.6\\% [6.9, 10.3]", 8.6, F, -three("clear-filter-B2")), c("[6.9, 10.3]", 6.9, F, -three("clear-filter-B2", col="adv_hi")), c("[6.9, 10.3]", 10.3, F, -three("clear-filter-B2", col="adv_lo")), c("attacker's kind would gain 4.8\\%", 4.8, F, three("clear-filter-B2", fam="Truth"))
c("earlier confirmatory stage gave 1.9 and 4.5", 1.9, F, three("native-B1")), c("earlier confirmatory stage gave 1.9 and 4.5", 4.5, F, three("native-B2"))
q = rd(A3 + "exploratory_decept_probe.csv").groupby("move").stake.sum()
c("the first two moves carried two thirds of the stake", 0.67, A3 + "exploratory_decept_probe.csv (exploratory)", q.iloc[:2].sum() / q.sum(), 2)
# ---- pilot size and three-way rule (v5)
exec((P / "scripts/audit_extra.py").read_text()) if (P / "scripts/audit_extra.py").exists() else None
T = pd.DataFrame(rows)
T.to_csv(P / "number_audit.csv", index=False)
bad = T[~(T.in_text & T.agrees)]
print(len(T), "numbers checked,", len(bad), "to look at")
print(bad.to_string() if len(bad) else "")
