# Results of protocol v4 (three final experiments without language models)

Frozen before the confirmatory seeds were used (tag `protocol-v4-frozen`). Positive numbers favour the first-named method. Bold: significant after Holm and at least as large as the effect set in advance (2%). Tables are filled from `results/v4/analysis` by `scripts/results_v4_doc.py`.

## E1. Does adapting still help without the attacker's rule? Yes, if training resembles deployment.

**Expected critical breaches of the adaptive method with each belief source** (lower is better; 2,000 seeds, half responsive opponents)

{{LOSS}}

"Learned" models never see the attacker's rule. "Visible labels" are trained only on what the defender's sensors showed plus the kind of opponent in each training game: no simulator log. "No phi" is a model that is never told that kinds of opponents exist.

**Advantage of adapting over the best tuned fixed phi with the same source, %**

{{ADAPT}}

**The learned adaptive method against others, %**

{{VERSUS}}

- **The rule is not needed.** In both native games the learned model leads to fewer breaches than the published rule itself (4.6 and 5.8%), and adapting still beats its own best fixed phi, by 1.5% and 3.6%. The rule forecasts the attacker's next choice of target; the learned model forecasts the attacks of the whole epoch, which is what a decoy placement needs.
- **No hidden data is needed for training.** Labels from the defender's sensors give the same result as the simulator's log (0.842 against 0.841, 0.415 against 0.415).
- **It breaks when deployment differs from training.** With 60% of alerts lost, a model trained on full alerts is 22% worse than the known rule. Where decoys are rarely noticed or the attacker follows another rule, adapting does harm (-3.9 and -2.0%).
- **Training on varied games removes the harm, and most of the gain.** It stays between -0.7 and +2.0% everywhere, and its loss is within 3% of the best source in all nine conditions.
- **A model without any phi does as well.** It is level with the explicit method in the native games, better by 1.6 to 2.3% in three conditions, and worse only when the opponent changes its behaviour (by 2.0%). Theory expects this in stationary games (THEORY.md, section 9). It has itself learned to adapt from history, so it is a second way of adapting, not a static policy.

**DECEPT-RL**, with move probabilities learned from observed moves:

{{DECEPT}}

As in v3: nothing to gain natively, and harm with costly decoys. The learned model does not change that, because timing is the problem there. GT-Engage, YAWNING TITAN and CAGE-4 were left out of E1 for the reasons in `PROTOCOL_V4.md`.

## E2. Is robust static tuning enough? No, except with one decoy.

Regret (%) against the best fixed phi for each population, over seven populations from 0 to 100% responsive opponents. Everything was chosen on tuning seeds.

**Beliefs from the known rule**

{{ROBUST_rules}}

**Beliefs from the learned model**

{{ROBUST_learned}}

Negative regret means better than every fixed phi. For "tuned at each share", all 49 pairs of training and deployment shares enter.

**Primary tests, adaptive (prior 0.5) against the static rules**

{{ROBUST_TESTS}}

**What a wrong training population costs**

{{SHIFT}}

Matched: trained and deployed at the same share. Extra: the price of not knowing the share.

- Robust tuning is a real improvement over tuning for a wrong population (worst regret 10% instead of 40% with two decoys). A reviewer who asks for it is right.
- Adapting is better still: 2.6 to 15.5% lower mean loss with two decoys and the known rule, and 4 to 16 points lower worst regret in the standard and "always noticed" games.
- **Not everywhere.** With one decoy the difference is below 2%. In the four times longer game with the learned model it is 1.2% in mean loss and nothing in the worst case.
- The strongest static policy, a random mix of phi values chosen by linear programming, does not change the picture.
- "Uniform shares" always picks the phi tuned at 50%, as Theorem 7 says it must.
- With matched training and deployment, a tuned fixed phi is within 0.2% of the best fixed one. Adapting is 0.1 to 2.6% better even then.

## E3. Can the defender tell in advance whether adapting will help? Yes.

80 new configurations, drawn at random. The tuned fixed policy played a pilot of 300 games per opponent kind; the adaptive method only watched. Predictions were written and committed before the first outcome.

{{CONF}}

**80% of the classes are right** (always saying "negligible": 65%). Among the 56 configurations whose measured effect is clearly inside one class, 95%. One prediction has the wrong sign: a 30-step game with 66% of alerts lost. Its pilot had the widest interval of all 80 (-38 to +7%), so a defender who reads the interval would have run a longer pilot.

{{PRED}}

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
