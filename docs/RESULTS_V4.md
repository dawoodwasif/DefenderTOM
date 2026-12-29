# Results of protocol v4 (three final experiments without language models)

Frozen before the confirmatory seeds were used (tag `protocol-v4-frozen`). Positive numbers favour the first-named method. Bold: significant after Holm and at least as large as the effect set in advance (2%). Tables are filled from `results/v4/analysis` by `scripts/results_v4_doc.py`.

## E1. Does adapting still help without the attacker's rule? Yes, if training resembles deployment.

**Expected critical breaches of the adaptive method with each belief source** (lower is better; 2,000 seeds, half responsive opponents)

| Condition | Known rule | Rough filter | Learned | Learned, visible labels | Learned, varied training | Learned, no phi |
|---|---|---|---|---|---|---|
| 1 decoy | 0.882 | 0.880 | 0.841 | 0.842 | 0.851 | 0.843 |
| 2 decoys | 0.441 | 0.466 | 0.415 | 0.415 | 0.423 | 0.414 |
| 4x longer | 2.377 | 2.505 | 2.285 | 2.288 | 2.302 | 2.248 |
| decoys always noticed | 0.389 | 0.469 | 0.401 | 0.402 | 0.388 | 0.393 |
| 60% of alerts lost | 0.472 | 0.555 | 0.577 | 0.577 | 0.480 | 0.564 |
| clear alerts | 0.426 | 0.451 | 0.381 | 0.382 | 0.387 | 0.377 |
| decoys rarely noticed | 0.412 | 0.431 | 0.407 | 0.406 | 0.393 | 0.406 |
| opponent changes once | 0.487 | 0.498 | 0.467 | 0.465 | 0.472 | 0.476 |
| different decision rule | 0.465 | 0.454 | 0.453 | 0.453 | 0.440 | 0.450 |

"Learned" models never see the attacker's rule. "Visible labels" are trained only on what the defender's sensors showed plus the kind of opponent in each training game: no simulator log. "No phi" is a model that is never told that kinds of opponents exist.

**Advantage of adapting over the best tuned fixed phi with the same source, %**

| Condition | Learned | Learned, visible labels | Learned, varied training | Known rule (descriptive) |
|---|---|---|---|---|
| 1 decoy | +1.5 [1.0, 2.0] | +1.4 [0.9, 1.9] | -0.1 [-0.4, 0.3] | +1.6 [1.0, 2.3] |
| 2 decoys | **+3.6 [2.8, 4.5]** | **+3.9 [3.0, 4.8]** | +0.8 [0.1, 1.5] | +4.7 [3.6, 5.7] |
| 4x longer | +0.9 [0.4, 1.4] | +0.7 [0.2, 1.2] | -0.2 [-0.6, 0.2] | +2.6 [2.0, 3.2] |
| decoys always noticed | **+6.9 [6.0, 7.8]** | **+7.2 [6.4, 8.1]** | +1.1 [0.5, 1.7] | +12.6 [11.4, 13.8] |
| 60% of alerts lost | +1.5 [0.5, 2.5] | **+2.5 [1.4, 3.7]** | **+2.0 [1.2, 2.8]** | +3.9 [2.8, 5.0] |
| clear alerts | **+2.6 [1.7, 3.5]** | **+2.2 [1.4, 3.1]** | +0.9 [0.3, 1.5] | +3.8 [2.7, 4.8] |
| decoys rarely noticed | **-3.9 [-5.0, -2.9]** | **-3.5 [-4.5, -2.4]** | -0.2 [-1.0, 0.5] | +0.6 [-0.2, 1.4] |
| opponent changes once | +0.0 [-1.2, 1.2] | -0.2 [-1.4, 1.1] | +0.4 [-0.4, 1.2] | +2.3 [0.9, 3.7] |
| different decision rule | **-2.0 [-3.0, -1.0]** | **-2.4 [-3.3, -1.4]** | -0.7 [-1.4, 0.1] | -0.8 [-2.0, 0.4] |

**The learned adaptive method against others, %**

| Condition | vs known rule | vs learned without phi | vs heuristic |
|---|---|---|---|
| 1 decoy | **+4.6 [3.8, 5.5]** | +0.2 [-0.3, 0.7] | **+8.2 [7.3, 9.0]** |
| 2 decoys | **+5.8 [4.4, 7.2]** | -0.2 [-1.1, 0.6] | **+11.8 [10.4, 13.2]** |
| 4x longer | **+3.9 [3.2, 4.5]** | -1.6 [-2.2, -1.1] | **+12.2 [11.6, 12.8]** |
| decoys always noticed | **-3.0 [-4.6, -1.5]** | **-2.2 [-3.1, -1.4]** | **+20.0 [18.7, 21.3]** |
| 60% of alerts lost | **-22.2 [-24.2, -20.1]** | **-2.3 [-3.3, -1.2]** | -0.6 [-2.2, 1.0] |
| clear alerts | **+10.5 [9.1, 12.0]** | -1.0 [-1.8, -0.1] | **+9.5 [8.2, 10.8]** |
| decoys rarely noticed | +1.2 [-0.4, 2.7] | -0.3 [-1.2, 0.6] | **-4.5 [-6.1, -2.8]** |
| opponent changes once | **+4.2 [2.5, 5.9]** | +2.0 [0.8, 3.1] | **+7.6 [5.8, 9.4]** |
| different decision rule | **+2.5 [1.0, 4.0]** | -0.7 [-1.5, 0.1] | +0.2 [-1.3, 1.8] |

- **The rule is not needed.** In both native games the learned model leads to fewer breaches than the published rule itself (4.6 and 5.8%), and adapting still beats its own best fixed phi, by 1.5% and 3.6%. The rule forecasts the attacker's next choice of target; the learned model forecasts the attacks of the whole epoch, which is what a decoy placement needs.
- **No hidden data is needed for training.** Labels from the defender's sensors give the same result as the simulator's log (0.842 against 0.841, 0.415 against 0.415).
- **It breaks when deployment differs from training.** With 60% of alerts lost, a model trained on full alerts is 22% worse than the known rule. Where decoys are rarely noticed or the attacker follows another rule, adapting does harm (-3.9 and -2.0%).
- **Training on varied games removes the harm, and most of the gain.** It stays between -0.7 and +2.0% everywhere, and its loss is within 3% of the best source in all nine conditions.
- **A model without any phi does as well.** It is level with the explicit method in the native games, better by 1.6 to 2.3% in three conditions, and worse only when the opponent changes its behaviour (by 2.0%). Theory expects this in stationary games (THEORY.md, section 9). It has itself learned to adapt from history, so it is a second way of adapting, not a static policy.

**DECEPT-RL**, with move probabilities learned from observed moves:

| DECEPT-RL | Comparison of adaptive | Advantage, % |
|---|---|---|
| native | known rule: vs tuned phi | +0.1 [0.0, 0.2] |
| native | learned: vs tuned phi | +0.2 [0.1, 0.4] |
| native | learned: vs phi = 0.5 | +0.3 [0.2, 0.4] |
| native | learned vs known rule | +0.1 [-0.0, 0.3] |
| cost 1.0 | known rule: vs tuned phi | -3.2 [-4.2, -2.2] |
| cost 1.0 | learned: vs tuned phi | -2.4 [-3.2, -1.5] |
| cost 1.0 | learned: vs phi = 0.5 | +0.7 [0.2, 1.2] |
| cost 1.0 | learned vs known rule | +1.7 [1.1, 2.5] |

As in v3: nothing to gain natively, and harm with costly decoys. The learned model does not change that, because timing is the problem there. GT-Engage, YAWNING TITAN and CAGE-4 were left out of E1 for the reasons in `PROTOCOL_V4.md`.

## E2. Is robust static tuning enough? No, except with one decoy.

Regret (%) against the best fixed phi for each population, over seven populations from 0 to 100% responsive opponents. Everything was chosen on tuning seeds.

**Beliefs from the known rule**

| Policy | 1 decoy: mean / worst regret | 2 decoys: mean / worst regret | 4x longer: mean / worst regret | decoys always noticed: mean / worst regret |
|---|---|---|---|---|
| phi tuned at each share | 5.3 / 33.9 | 8.7 / 40.1 | 5.5 / 43.8 | 32.3 / 139.4 |
| phi = 0.5 | 2.4 / 7.9 | 5.5 / 16.2 | 3.2 / 10.1 | 17.2 / 33.0 |
| phi tuned for uniform shares | 1.8 / 5.3 | 3.2 / 8.9 | 2.0 / 4.5 | 14.5 / 54.0 |
| minimax loss phi | 2.0 / 3.8 | 5.5 / 16.2 | 2.8 / 7.5 | 14.5 / 54.0 |
| minimax regret phi | 1.8 / 5.3 | 4.2 / 10.2 | 2.0 / 4.5 | 17.2 / 33.0 |
| best random mix of phi | 1.9 / 4.3 | 3.8 / 8.1 | 2.3 / 5.6 | 16.9 / 33.6 |
| **adaptive** | 0.2 / 4.5 | -1.4 / 6.1 | -0.7 / 3.2 | -0.7 / 17.3 |
| adaptive, prior tuned at each share | 0.2 / 5.2 | -0.5 / 9.4 | -0.6 / 3.2 | 0.6 / 21.3 |
| adaptive, minimax-regret prior | 0.2 / 4.2 | -1.0 / 4.6 | -0.6 / 3.0 | 0.0 / 16.4 |
| learned model without phi | -4.3 / 0.6 | -7.3 / -0.3 | -6.1 / -1.8 | 0.7 / 31.2 |

**Beliefs from the learned model**

| Policy | 1 decoy: mean / worst regret | 2 decoys: mean / worst regret | 4x longer: mean / worst regret | decoys always noticed: mean / worst regret |
|---|---|---|---|---|
| phi tuned at each share | 3.4 / 18.1 | 10.3 / 51.4 | 6.6 / 43.8 | 16.2 / 71.6 |
| phi = 0.5 | 1.7 / 4.1 | 4.7 / 10.3 | 2.2 / 6.4 | 10.1 / 28.4 |
| phi tuned for uniform shares | 2.1 / 4.3 | 4.7 / 10.3 | 2.2 / 6.4 | 8.2 / 20.4 |
| minimax loss phi | 2.9 / 7.8 | 4.6 / 11.3 | 4.8 / 12.9 | 8.2 / 20.4 |
| minimax regret phi | 2.1 / 4.3 | 4.7 / 10.3 | 2.5 / 5.3 | 8.0 / 17.7 |
| best random mix of phi | 2.1 / 4.2 | 4.7 / 10.6 | 2.4 / 5.0 | 8.1 / 15.9 |
| **adaptive** | 0.5 / 3.0 | 1.0 / 6.6 | 1.3 / 5.1 | 0.7 / 9.0 |
| adaptive, prior tuned at each share | 0.7 / 4.5 | 1.3 / 10.1 | 1.4 / 5.7 | 1.4 / 13.0 |
| adaptive, minimax-regret prior | 0.5 / 3.0 | 1.1 / 5.2 | 1.3 / 5.1 | 0.7 / 9.0 |
| learned model without phi | 0.7 / 2.9 | 0.7 / 4.8 | -0.3 / 2.4 | -1.5 / 6.1 |

Negative regret means better than every fixed phi. For "tuned at each share", all 49 pairs of training and deployment shares enter.

**Primary tests, adaptive (prior 0.5) against the static rules**

| Condition | Beliefs | vs minimax regret phi: mean loss, % | worst regret, points | vs best random mix: mean loss, % | worst regret, points |
|---|---|---|---|---|---|
| 1 decoy | known rule | +1.6 [1.0, 2.3] | +0.8 [-0.0, 1.6] | +1.7 [1.1, 2.3] | -0.2 [-0.9, 0.6] |
| 1 decoy | learned | +1.5 [1.0, 2.0] | +1.2 [0.0, 2.9] | +1.5 [1.0, 2.0] | +1.2 [0.0, 2.8] |
| 2 decoys | known rule | **+5.4 [4.3, 6.5]** | **+4.1 [2.6, 5.6]** | **+5.1 [4.1, 6.1]** | +2.0 [0.8, 3.5] |
| 2 decoys | learned | **+3.6 [2.8, 4.5]** | **+3.7 [1.1, 6.3]** | **+3.7 [2.8, 4.6]** | **+4.0 [1.4, 6.5]** |
| 4x longer | known rule | **+2.6 [2.0, 3.2]** | +1.3 [0.6, 2.3] | **+2.9 [2.4, 3.5]** | **+2.4 [1.2, 3.7]** |
| 4x longer | learned | +1.2 [0.7, 1.6] | +0.2 [-0.8, 1.5] | +1.1 [0.7, 1.5] | -0.0 [-0.5, 0.7] |
| decoys always noticed | known rule | **+15.5 [14.3, 16.8]** | **+15.8 [14.0, 19.2]** | **+15.3 [14.2, 16.4]** | **+16.3 [14.4, 18.5]** |
| decoys always noticed | learned | **+6.7 [5.8, 7.6]** | **+8.7 [5.9, 11.2]** | **+6.8 [6.0, 7.6]** | **+6.9 [5.7, 8.8]** |

**What a wrong training population costs**

| Policy (known rule) | 1 decoy: matched / all pairs / extra | 2 decoys: matched / all pairs / extra | 4x longer: matched / all pairs / extra | decoys always noticed: matched / all pairs / extra |
|---|---|---|---|---|
| phi tuned at each share | 0.1 / 5.3 / +5.2 | 0.2 / 8.7 / +8.5 | 0.2 / 5.5 / +5.3 | 0.0 / 32.3 / +32.3 |
| adaptive, prior tuned at each share | -0.1 / 0.2 / +0.3 | -1.6 / -0.5 / +1.1 | -0.7 / -0.6 / +0.1 | -2.6 / 0.6 / +3.1 |

Matched: trained and deployed at the same share. Extra: the price of not knowing the share.

- Robust tuning is a real improvement over tuning for a wrong population (worst regret 10% instead of 40% with two decoys). A reviewer who asks for it is right.
- Adapting is better still: 2.6 to 15.5% lower mean loss with two decoys and the known rule, and 4 to 16 points lower worst regret in the standard and "always noticed" games.
- **Not everywhere.** With one decoy the difference is below 2%. In the four times longer game with the learned model it is 1.2% in mean loss and nothing in the worst case.
- The strongest static policy, a random mix of phi values chosen by linear programming, does not change the picture.
- "Uniform shares" always picks the phi tuned at 50%, as Theorem 7 says it must.
- With matched training and deployment, a tuned fixed phi is within 0.2% of the best fixed one. Adapting is 0.1 to 2.6% better even then.

## E3. Can the defender tell in advance whether adapting will help? Yes.

80 new configurations, drawn at random. The tuned fixed policy played a pilot of 300 games per opponent kind; the adaptive method only watched. Predictions were written and committed before the first outcome.

| Predicted \ measured | benefit | negligible | harm |
|---|---|---|---|
| benefit | 11 | 8 | 0 |
| negligible | 3 | 44 | 4 |
| harm | 1 | 0 | 9 |

**80% of the classes are right** (always saying "negligible": 65%). Among the 56 configurations whose measured effect is clearly inside one class, 95%. One prediction has the wrong sign: a 30-step game with 66% of alerts lost. Its pilot had the widest interval of all 80 (-38 to +7%), so a defender who reads the interval would have run a longer pilot.

| Quantity | Rank correlation with the measured effect |
|---|---|
| **shadow value (the diagnostic)** | 0.80 [0.64, 0.91] |
| the planner's own value, with the opponent's kind known | 0.41 [0.18, 0.61] |
| the value the model promises itself | 0.34 [0.10, 0.56] |
| how often the plans differ | 0.09 [-0.16, 0.34] |
| decision sensitivity | 0.59 [0.38, 0.76] |
| error of phi | -0.57 [-0.71, -0.38] |
| share of loss after phi is reliable | 0.48 [0.28, 0.65] |

- Mean error of the prediction: 1.0 percentage points. Predicting "no effect" every time: 2.1.
- Adapting *everywhere* gains 0.1% on average over these configurations, because gains and harms cancel. Using the pilot to switch it off where harm is predicted gains 0.7%. Perfect knowledge would give 1.1%.
- **What does not predict:** how often plans differ says nothing about the sign, and the value promised by the defender's own model is a poor guide, because a wrong model promises too much. Scoring plans against observed attacks is what makes the test work.
- Weak spots: 4 of 13 harmful configurations were called negligible, and with the learned model only 64% of the classes are right (several effects lie just around 2%).
- **DECEPT-RL:** 6 of 8 new configurations right, none with the wrong sign, rank correlation 0.83 [0.24, 1.00]. Few cases; read it as support, not proof.

## Predictions made before the run

| | Prediction | Outcome |
|---|---|---|
| E1 | adaptive gains at least 2% where decoys are always noticed; 0 to 3% in the native games | held (6.9%; 1.5 and 3.6%, the last a little above the range) |
| E1 | learned beats the known rule by at least 2% in both native games | held |
| E1 | model without phi within 2% in stationary games like the training games | held |
| E1 | no gain, possibly harm, with rarely noticed decoys and another rule | held: harm in both |
| E1 | varied training: within 2% of its tuned phi everywhere | held |
| E2 | worst-case regret at least 2 points lower in the two-decoy conditions | held in 4 of 6 cases, not in the longer game |
| E3 | rank correlation above 0.6, at most 2 opposite errors | held: 0.80, 1 |
