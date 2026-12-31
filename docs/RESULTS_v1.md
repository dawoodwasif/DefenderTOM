# Results without a language model (28 December 2026)

36,960 episodes, all from the frozen protocol `protocol-frozen-2`. No language model has been called. Nothing here says how DefenderToM performs. Source: `results/analysis/comparisons.csv` and `means.csv`; intervals are 95% bootstrap, paired by seed. Rows marked (exploratory) were not in the analysis plan.

## 1. Second-order beliefs can be worth a lot, but only against an attacker that acts on them

CAN-Alloc, one decoy, 500 seeds, breach probability (lower is better):

| Method | L0 random | L1 value belief | L2 suspects decoys |
|---|---|---|---|
| No deception | 0.539 | 0.838 | 0.838 |
| Random | 0.499 | 0.763 | 0.766 |
| Heuristic | 0.389 | **0.566** | 0.633 |
| EU, no opponent model (K = 0) | 0.414 | 0.663 | 0.791 |
| Bayes filter, K = 1 | 0.373 | **0.564** | 0.596 |
| Bayes filter, K = 2 | **0.370** | 0.587 | **0.580** |
| *True beliefs, K = 1* | 0.414 | 0.540 | 0.697 |
| *True beliefs, K = 2* | 0.417 | 0.565 | 0.491 |

- With true beliefs, adding the second order cuts breaches by 0.207 [0.196, 0.217] against L2 and **raises** them by 0.025 [0.016, 0.034] against L1 (exploratory).
- The Bayes filter recovers little of that: 0.016 [0.010, 0.022] better at K = 2 against L2, 0.023 [0.016, 0.030] worse against L1.
- Against L2, true K = 2 beliefs beat the heuristic by 0.142 [0.131, 0.152], the K = 2 filter by 0.053 [0.043, 0.062]. **The space between is what a language model could win.**
- Against L1 the tuned heuristic is as good as true K = 2 beliefs (difference -0.001 [-0.012, 0.010]).

## 2. On CAGE-4, decoys add nothing measurable once response is good

Official score with the shared response playbook, five decoys per 25 steps, 80 seeds:

| Method | Official attacker | Decoy avoider |
|---|---|---|
| No deception | -159.5 | -270.0 |
| Random | -156.3 | -284.0 |
| Heuristic | -161.6 | -327.3 |
| Bayes filter, K = 2 | -164.9 | -277.6 |
| *True beliefs, K = 2* | -170.0 | -305.7 |

- No planned comparison is significant after correction. Heuristic against no decoys: -2.1 [-14.8, 9.9] on the official attacker.
- Even true beliefs do not beat the heuristic under this rule: -8.4 [-22.1, 5.1]. **So the CAGE-4 outcome comparison (C1) will probably show no gain for any language model.** With 30 seeds only differences of about 30 points (official) and over 100 (avoider) are detectable.
- Budgets of 2 and 10 decoys and degraded alerts do not change this.
- With no response at all, the K = 2 filter is worse than the simple heuristic (-862 [-1258, -483] official, -798 [-1222, -362] avoider). The one-epoch rule gives up on hosts the attacker has already mapped.
- Attack success (root on an operational server) is 0.61 to 0.88 for every method. It does not separate them. The 7-10% and 27% of the old AAMAS study are **not reproduced and not comparable**: different playbook, budget, attackers and success definition.

## 3. The released CAGE-4 attacker ignores the decoys it detects

It stores detections under the hostname and looks them up by IP address. In three 500-step episodes it attacked hosts on its own decoy list 294 times out of 760 attacks and never once used the decoy-avoiding exploit. A second-order belief cannot help against it by construction. Repairing the lookup did not change the outcome of our methods (experiment C1R).

## 4. Bayes filter belief accuracy on CAGE-4 (identical histories)

| Quantity | Attacker | Base rate | Brier | Best constant | Skill | AUC |
|---|---|---|---|---|---|---|
| Host mapped | official | 0.64 | 0.140 | 0.230 | 0.39 | 0.76 |
| Host mapped | avoider | 0.69 | 0.118 | 0.214 | 0.45 | 0.79 |
| Suspects a decoy | official | 0.23 | 0.168 | 0.178 | 0.05 | 0.55 |
| Suspects a decoy | avoider | 0.48 | 0.232 | 0.249 | 0.07 | 0.58 |

First-order beliefs can be read from alerts. **Second-order beliefs almost cannot**, because probing for decoys raises no alert. This is the test (C4L) where a language model could show something new on the official simulator.

## What this means for the paper

- The strongest supportable story so far is *when* belief modelling helps, not that it wins on CAGE-4.
- A1 against L2 is the decisive language-model test. With 60 seeds it can detect a difference of about 0.04; the space above the heuristic is 0.14.
- CAN-Alloc and L2 were built by us. A win only there needs that limit stated plainly.
