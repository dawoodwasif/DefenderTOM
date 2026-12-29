# Protocol v4: three final experiments without language models

Written after the development runs and **before any run on the seeds below**. Frozen with git tag `protocol-v4-frozen`. Machine-readable: `configs/confirm_v4.yaml`; the fingerprint of the configuration, the code and the trained models is stored in every result. v1, v2 and v3 code and results are untouched.

The adaptive method is unchanged from v3: switching filter, prior 0.5, hazard 0.02, one setting everywhere.

## E1. Learned opponent models

**Question.** Does adapting still help when the opponent's decision rule is unknown?

| Belief source | Knows the attacker's rule | Training labels |
|---|---|---|
| `rules` | yes, the published rule and its constants | none |
| `filter` | no, only a rough idea of contacts | none |
| `learned` | no | opponent kind of each training game; exploit attempts from the simulator's log (**privileged, training only**) |
| `learnedvis` | no | opponent kind; exploit attempts *as seen by the defender's sensors* |
| `learnedvar` | no | as `learned`, but trained on randomly varied games |
| `learnedimp` | no | exploit attempts only for the forecast; no opponent kind, no U_1/U_2, **no phi** |

At decision time every learned model reads alerts, decoy hits, its own placements, which hosts are critical, and the step number. Nothing else. A test checks this. The kind of a training game is a label a red team has: it knows which agent it ran.

Model choice (development): on held-out histories a small neural network (two layers of 64 units per host, shared weights) forecast targets better than gradient-boosted trees and a conditional logit (`results/v4/explore/model_choice.csv`). A linear model is as good for the opponent's kind.

Conditions: nine, in `confirm_v4.yaml`. "Other rule": the attacker chooses less sharply (temperature 0.4 instead of 0.15) and *no* source is told, so the known rule is wrong too.
Policies for each source: phi = 0, 0.1, ..., 1; phi tuned for the condition on tuning seeds; adaptive; plain Bayes; true Z (reference).

**Predictions.** (P1) With `learned`, adaptive beats its tuned phi where decoys are always noticed, by at least 2%, and is better by a smaller amount (0 to 3%) in the two native games. (P2) `learned` adaptive beats `rules` adaptive by at least 2% in both native games. (P3) In stationary games like the training games, the model without phi is as good as explicit adaptation (within 2%). (P4) `learned` adaptive does not beat its tuned phi, and may lose, where the deployment differs from training (rarely noticed decoys, other rule). (P5) `learnedvar` stays within 2% of its tuned phi everywhere: varied training removes the harm, and with it most of what adapting could add.

## E2. Robust static policies

**Question.** Does robust tuning give the same protection as adapting?
Rules, each choosing from the same tuning seeds: tuned at share q; phi = 0.5; tuned for uniformly weighted shares; minimax loss; minimax regret; and the best *randomised* mixture for minimax regret. Adaptive with prior 0.5; also adaptive with its prior chosen by the same rules, so that both sides use the same information. All 7 x 7 pairs of training and deployment shares; conditions native-B1, native-B2, long-B2, notice-B2; sources `rules` and `learned`.
Regret is measured against the best fixed phi for each population on the evaluation seeds, the same reference for everyone.
**Primary tests:** adaptive against minimax-regret phi, on expected loss over uniformly weighted populations and on worst-case regret (paired bootstrap over seeds), 8 tests each, Holm within each family.
**Predictions.** Adaptive has the lower worst-case regret in the two-decoy conditions, by at least 2 points. With one decoy the difference is small. By Theorem 7(a), "uniform" picks the policy tuned at 50%.

## E3. Predicting when adapting helps

**Question.** Does the theory tell in advance where adapting pays?
Diagnostic: the shadow value S of Theorem 9, estimated in a pilot in which the tuned fixed phi plays and the adaptive method only watches. Exploit attempts are inferred from the defender's own sensors with public miss and false alarm rates. Prediction = scale x S, with scale 0.88 fitted on 60 development configurations. Classes: benefit (at least +2%), harm (at most -2%), negligible.
**80 new configurations** drawn at random (budget, horizon, sensor quality, alert loss, chance of noticing, schedule, population, belief source). Order: pilots, predictions written to `predictions.json`, committed to git, *then* outcomes on other seeds.
**Primary measures:** Spearman correlation of prediction and outcome with bootstrap interval (predicted: above 0.6); share of correct classes against always naming the most common class; number of opposite errors (benefit predicted, harm found, or the reverse; predicted: at most 2 of 80).
Compared with single quantities: disagreement rate, sensitivity, error of phi, share of the loss that falls after phi is reliable, and the value the model itself promises.
**DECEPT-RL:** 8 new configurations of decoy cost and horizon (both are fields of the released configuration; other values are extensions). Exploit attempts are not separable there, so the planner's own value of both actions under the pilot opponent's kind is used, scale 2.0 from 8 development configurations.

| Quantity | CAN-Alloc | DECEPT-RL | GT-Engage | YAWNING TITAN | CAGE-4 |
|---|---|---|---|---|---|
| Boundary crossing, disagreement | yes | yes | yes, about 0.5% (v3) | yes | yes |
| Value of a plan from the defender's own sensors | yes | no, only through the model | no | no | no, attacks and decoys interact over many steps |
| Responsiveness of the opponent exists | yes | yes | not a parameter | no, red ignores decoys | in our variant only |
| Used for prospective prediction | **yes** | **yes** | no: known v3 outcomes would make it retrospective | no | no: outcome noise about 6% |

## Seeds

| Use | Seeds |
|---|---|
| Training of the learned models / their validation | 100 to 314 million / 150, 250, 350 and 360 million blocks |
| DECEPT-RL moves: training, validation | 2.00 to 2.02 million; 2.10 to 2.12 million |
| Development | 6000s, 30300s, 711000s to 713000s |
| E1, E2 tuning / confirmatory | 8000-8499 / 60000-61999 |
| E3 tuning, pilot / outcome | 8500-8799, 9000-9299 / 90000-91999 |
| DECEPT-RL tuning / confirmatory | 730000s / 910000s |
| DECEPT-RL E3 tuning, pilot / outcome | 731000s, 732000s / 920000s |
| Language models: replay / closed loop | 80000s / 81000s |

## Statistics

The seed is the unit; both opponent kinds of a seed are averaged (50% population) unless the population is varied. Paired differences, 95% percentile bootstrap, paired t test, Holm within the families listed in `dtom/robust/analysis.py`. Smallest effect that matters: 2% (CAN-Alloc, DECEPT-RL). All cells are reported, including harm. No method, scale or threshold changes after the freeze.

## Changes made during development, all before the freeze

1. The first learned model was trained on 60-step games and lost all skill in longer ones. Retrained on 60- and 240-step games. First results kept in `results/v4/explore/first_version`.
2. The first version of the shadow value ignored false exploit alarms and favoured plans that move decoys away from where they are. Corrected; the correlation on the development block rose from 0.57 to 0.82. Both versions are in `predict_dev2.jsonl`.
3. `learnedvar` was added after `learned` lost in the changed conditions.
