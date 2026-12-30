# Numerical and theoretical consistency audit

## Numbers
`scripts/audit_numbers.py`: 362 printed values recomputed from result files, 0 mismatches (`number_audit.csv`). All numbers not covered are parameters or symbols; they were compared by eye with `dtom/envs/alloc.py`, `configs/confirm_v4.yaml`, `configs/llm_v4.yaml` and the protocols.

| Point | Finding |
|---|---|
| Outcome metric | Sum over exploits of the success chance, that is the expected number of breaches (`dtom/robust/game.py`). Used in all controlled results |
| Percent or points | "%" is relative to the static loss. "Points" is used for accuracy gains, prediction error and sigma |
| Statistical or practical significance | 1.5% and 1.9% with one decoy are significant but below the 2% threshold, and the text says so for 1.5% |
| Negligible or inconclusive | GT-Engage, native DECEPT-RL: interval inside the threshold. YAWNING TITAN with attacker first, CAGE-4: inconclusive |
| Seeds | Shift maps 1,000; Tables 4 and 5: 2,000; language models 160 or 40 test seeds; closed loop 40; CAGE-4 200 |
| Known rule, one and two decoys | 1.9 and 4.5 (first confirmatory stage, Figure 6) and 1.6 and 4.7 (second stage, Table 4). Different seeds, both given |

## New post-hoc analyses (stored results only)

| Analysis | Result |
|---|---|
| Accuracy above the majority class | +15.0 [2.5, 27.5] and +11.3 [0.0, 22.5] points |
| Scale s refitted per study | 0.78 and 0.60 against 0.88. The score is optimistic about magnitudes |
| z = 1.0 instead of 1.64 | 4 of 31 deployments in the replication reduce security |
| GT-Engage, planner with model forecasts against direct prompting | +1.35 [1.23, 1.49], 60 of 60 games. A planner **without any opponent model** already earns 2.32 of the 2.41 |
| Coverage by the two top-ranked critical hosts | Supervised 83%, filter 79%, GLM 79%, DeepSeek 75%, gpt-oss 72% |

The static weight of the supervised model in Table 2 is an exact tie on the tuning seeds (0.3 and 0.5). 0.5 is used, as in v0, which makes adapting look worse (+3.6% instead of more).

## Theory
All statements were checked on 20,000 random finite instances with exact expectations (`scripts/v1_theory_check.py`): no violation.

| Statement | Change |
|---|---|
| Theorem 1 | States that forecasts must be correct. The crossing condition is necessary and sufficient; osc > 0 and disagreement of plans are only necessary |
| Proposition 1 | v0 needed plans that do not depend on evidence. This is unnecessary: with an almost-sure bound on the stakes the result holds for history-dependent forecasts, and against the best static weight |
| Theorem 2 | Nonnegative value is guaranteed for epsilon = 0 and a calibrated estimate. The proof now conditions on H first, which v0 skipped |
| Theorem 3 | Limited to exactly two plans. With a hedging third plan the floor was undercut in 68% of random instances, so a general claim would be false |
| Theorem 4 | Concerns the cumulative score S. The normalized, scaled estimate and its sampling error are explicitly not covered |
| Scope | Theorems 1 to 3 and Proposition 1: one epoch. No long-run optimality is claimed |
