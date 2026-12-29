# Stage 2: confirmatory results (protocol v3)

The protocol was frozen (tag `protocol-v3-frozen`) before any of these seeds was used: method, hazard, fixed-phi baselines, conditions, seeds, tests and smallest effect that matters. Positive numbers favour the adaptive method. Tables below are written from `results/v3/analysis/confirm_tests.csv` by `scripts/results_v3_doc.py`.

## Adaptive against the best fixed phi, tuned for each condition

20 primary tests: **7 better, 2 worse**, 2 better by less than the size that matters, 7 no difference, 2 cannot tell. *Every clear gain is in CAN-Alloc.*

| Condition | Seeds | Tuned phi | Advantage, % [95% CI] | p (Holm) | against phi = 0.5 | knowing Z | Verdict |
|---|---|---|---|---|---|---|---|
| **Native settings** | | | | | | | |
| CAN-Alloc: 2 decoys | 1000 | 0.3 | +4.5 [3.0, 6.1] | <0.001 | +7.4 | +7.0 | **better** |
| CAGE-4: native | 200 | 1.0 | +2.2 [-2.4, 7.0] | 1.000 | +1.0 |  | cannot tell |
| CAN-Alloc: 1 decoy | 1000 | 0.4 | +1.9 [1.0, 2.8] | <0.001 | +2.3 | +3.2 | better, below the size that matters |
| CAN-Alloc: 1 decoy, rough beliefs | 1000 | 0.4 | +0.6 [0.3, 1.0] | 0.003 | +0.7 | +1.7 | better, below the size that matters |
| YAWNING TITAN: blue first (3 networks) | 50 | 0.1 | +0.0 [0.0, 0.0] | 1.000 | +0.0 |  | no difference |
| CAN-Alloc: 3 decoys | 1000 | 0.0 | +0.0 [0.0, 0.0] | 1.000 | +0.0 | +0.0 | no difference |
| GT-Engage: native | 1000 | 1.0 | -0.0 [-0.0, 0.0] | 0.778 | +0.0 |  | no difference |
| DECEPT-RL: native | 500 | 0.9 | -0.1 [-0.3, 0.0] | 0.778 | +0.1 | +0.9 | no difference |
| YAWNING TITAN: red first (3 networks) | 200 | 0.1 | -0.2 [-5.3, 4.7] | 1.000 | +3.4 |  | cannot tell |
| CAN-Alloc: 2 decoys, rough beliefs | 1000 | 0.0 | -0.4 [-1.7, 0.9] | 1.000 | +2.3 | +6.0 | no difference |
| **Extensions (ours)** | | | | | | | |
| CAN-Alloc: decoys always noticed | 1000 | 0.3 | +11.7 [10.1, 13.4] | <0.001 | +16.6 | +22.2 | **better** |
| CAN-Alloc: 60% of alerts lost | 1000 | 0.3 | +4.9 [3.4, 6.4] | <0.001 | +6.7 | +9.1 | **better** |
| CAN-Alloc: one change | 1000 | 0.3 | +4.9 [3.0, 7.0] | <0.001 | +5.7 | +9.2 | **better** |
| CAN-Alloc: 4x longer | 1000 | 0.4 | +3.4 [2.5, 4.2] | <0.001 | +4.4 | +4.8 | **better** |
| CAN-Alloc: random changes, 4x longer | 1000 | 0.6 | +3.3 [2.1, 4.6] | <0.001 | +2.7 | +5.2 | **better** |
| CAN-Alloc: gradual change | 1000 | 0.3 | +3.2 [1.0, 5.3] | 0.039 | +3.9 | +6.6 | **better** |
| CAN-Alloc: decoys rarely noticed, 1 decoy | 1000 | 0.3 | +0.1 [-0.6, 0.8] | 1.000 | +0.5 | -1.2 | no difference |
| CAN-Alloc: several changes, 1 decoy | 1000 | 0.3 | +0.1 [-1.1, 1.2] | 1.000 | +0.6 | +4.5 | no difference |
| DECEPT-RL: costly decoys | 500 | 0.9 | -3.1 [-3.8, -2.5] | <0.001 | +9.2 | +0.7 | **worse** |
| CAN-Alloc: clear alerts, rough beliefs | 1000 | 0.0 | -8.6 [-10.3, -6.9] | <0.001 | +0.5 | +4.8 | **worse** |

"Knowing Z" is the advantage of a planner told the opponent type. The size that matters was set in advance: 2% (CAN-Alloc, DECEPT-RL), 1% (GT-Engage), 5% (YAWNING TITAN, CAGE-4). Opponents are half responsive, half not, where the environment has both kinds.

**Predictions made before the run.** P1 (a gain in five named conditions): all five hold. P2 (gain under a shifted population): holds above 2% in three of four cases. P3 (no effect with three decoys, GT-Engage, YAWNING TITAN with blue first): holds. P4 listed conditions without a prediction; "one change" and "gradual change" turned out as gains there, and the two harms are there as well.

**Check, not a test:** even the best of the 11 fixed values picked in hindsight on the confirmatory seeds stays behind the adaptive method, by 4.5% (two decoys), 2.8% (long), 11.7% (always noticed) and 4.9% (lost alerts). The gain is not caused by an unlucky tuning choice.

## Deployed against a different population than tuned for

| CAN-Alloc | Tuned at | Deployed at | Tuned phi | Advantage, % |
|---|---|---|---|---|
| 1 decoy | 10% | 90% | 0.3 | +3.6 [2.3, 4.9] |
| 1 decoy | 90% | 10% | 0.4 | +1.3 [0.2, 2.3] |
| 2 decoys | 10% | 90% | 0.2 | +11.8 [9.8, 13.8] |
| 2 decoys | 90% | 10% | 0.8 | +20.4 [18.2, 22.7] |

Percentages are the share of responsive opponents. Both methods were tuned on the same wrong data. The full 7 x 7 grid is `fig_v3_shift`. Its worst cells are -3% (one decoy) and -4% (two decoys), where no opponent is responsive and the fixed policy was tuned for that.

## The other questions

- **Can phi be inferred?** Accuracy (AUC of the final phi) is 0.78 with one decoy, 0.84 with two, 0.83 in the long game and 0.94 when decoys are always noticed.
- **Does the gain grow over time?** No. Over the four quarters of the long game it is 5.6, 4.2, 2.7 and 1.6%.
- **After a change of behaviour** phi crosses 0.5 in the right direction after 2 epochs (median). In 13% of episodes it never does before the end (plain Bayes 31%).
- **Against the tuned heuristic:** better by 3.4% (one decoy), 5.9% (two), 8.6% (long), 22.7% (always noticed), 16.8% (lost alerts). Worse by 2.5% when decoys are rarely noticed and by 9.0% with clear alerts and rough beliefs.
- **Against the v2 estimator:** equal or slightly worse. The switching filter is not an improvement in stationary games.
- **GT-Engage** has a published payoff that hardly depends on phi. **DECEPT-RL** decides most of its value before phi can be learned: the truth at the start is worth 0.9%, the truth after two moves nothing. **YAWNING TITAN** with red first is mixed by network (+2.0, -12.8, +8.9%) and does not separate from zero; with blue first every policy is perfect.
- **CAGE-4:** +2.2% [-2.4, 7.0] against the tuned phi = 1.0 and +1.0% [-1.1, 3.2] against phi = 0.5, 200 seeds. Smallest effect detectable with 80% power: 6.6%. **Placing no decoys at all has the best mean score** (-217.6 against -229.1 for adaptive; adaptive -5.3% [-11.4, 1.1], not significant). In this setup we cannot show that decoys help on CAGE-4, whichever policy places them.
- **Cost:** updating phi adds no measurable time in any environment except YAWNING TITAN (52 against 43 ms per episode).

A planner told Z is not a strict upper limit. It plans one epoch at a time, and the adaptive method is occasionally level with or slightly ahead of it.

## How the run was handled

CAN-Alloc, GT-Engage and YAWNING TITAN finished first and were read while DECEPT-RL and CAGE-4 were still running. Nothing in the protocol, the method or the analysis rules was changed after that. P-values are Holm-corrected within each family (20 primary tests; 4 shift tests; the hedge, heuristic and any-source comparisons separately) and were recomputed when the last episode was in.
