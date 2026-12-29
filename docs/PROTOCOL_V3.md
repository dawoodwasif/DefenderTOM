# Confirmatory protocol v3

Written after the exploratory stage and **before any run on the seeds below**. Frozen with git tag `protocol-v3-frozen`; the machine-readable version is `configs/confirm_v3.yaml`, and its fingerprint (with the code it uses) is stored in every result. Any later change counts as new exploratory work and needs new seeds.

## 1. The adaptive method under test

One estimator with one setting everywhere: the **two-state switching Bayes filter** (`switch`, THEORY.md section 6), prior 0.5, flip chance 0.02 per observation step (0.004 in CAGE-4, whose planning epoch is five times longer). It is *not* tuned per condition, while the main fixed baseline is.

Why this one. Over the 39 exploratory CAN-Alloc cells with a decision to make (`rules` beliefs), its mean advantage over the condition-tuned fixed phi was 2.4%, the same as the v2 estimator (2.3%), and its worst cell was the mildest (0.2% worse, against 0.6% for v2 and 1.9% for plain Bayes). It is also the exact posterior for an opponent that changes at a constant rate. Plain Bayes, the v2 estimator and online expert aggregation (`hedge`) run alongside it as alternatives and are reported whatever they show.

## 2. Fixed baselines

All are chosen from tuning data (CAN-Alloc seeds 7000-7499, external 710000+, CAGE-4 1300-1339), 11 values each:
- **C-tuned**: best phi for each condition separately, population 50/50. This is the *strongest deployable* static baseline and the main comparator.
- **B**: best phi per environment. **A**: one phi for all environments (smallest mean relative regret).
- **Any-source**: best pair of belief source and phi, against adaptive with its own best belief source.
- Fixed K = 1, K = 2, phi = 0.5; the tuned heuristic; the v2 hybrid gate with the new estimator.
- **Privileged, diagnostic only:** the true Z (`truth`), and the best phi in hindsight per opponent type.

## 3. Hypotheses

| | Statement | Conditions | Test |
|---|---|---|---|
| **P1** | Adaptive beats C-tuned fixed phi where the decision is sensitive, evidence accrues and the population is mixed | native-B2, long-B2, notice-B2, lost-alerts-B2, random-long-B2 | superiority |
| **P2** | Adaptive beats a fixed phi tuned for the wrong population | native-B1 and native-B2, tuned at 10% and deployed at 90% responsive, and the reverse | superiority |
| **P3** | Adaptive makes no meaningful difference where theory says it cannot | native-B3 (one sensible plan), GT-Engage (phi does not change the action), YAWNING TITAN with blue first | 95% CI inside +-MPE |
| **P4** | Boundary: no benefit, or harm | native-B1, both filter-belief native cells, one-change, gradual, multiple, rare-notice, clear-filter, DECEPT-RL (native and cost 1.0), YAWNING TITAN red first, CAGE-4 | reported with CI; no direction claimed |

P1 to P4 are fixed now. A condition is not moved between rows later.

## 4. Outcomes

*Primary*, one per environment: CAN-Alloc expected critical breaches (sum over exploits of the success chance; equals the v2 outcome to first order and does not saturate in long episodes); DECEPT-RL return; GT-Engage native payoff; YAWNING TITAN ground-truth score; CAGE-4 reward.
*Secondary*: v2 breach probability; Brier score of phi over time; share of epochs in which the plan differs from K = 1/K = 2 and from phi = 0.5; regret against the true Z; adaptation delay after a change; planning time.

## 5. Unit, population and samples

The seed is the unit. For stationary conditions the outcome of a seed is the mean over the responsive and the unresponsive opponent on the same random numbers, that is a 50% population without the extra noise of drawing the type. Other populations are weighted means of the same runs. DECEPT-RL: half avoider, a quarter each of the other two. CAGE-4: half official, half avoider.

| Environment | Seeds | n |
|---|---|---|
| CAN-Alloc, 14 conditions | 50000-50999 | 1,000 |
| DECEPT-RL | 900000-900499 | 500 per attacker |
| GT-Engage | 900000-900999 | 1,000 |
| YAWNING TITAN | 900000-900199 | 200 per red-first network, 50 per blue-first |
| CAGE-4 | 2000-2199 | 200 per attacker |

No seed was used before. CAGE-4 is sized by cost: with the v2 variances, 200 seeds can detect about 6 to 7% of the mean score, more than the 5% we would call meaningful. A null result there is therefore not evidence of equality.

## 6. Tests

Paired t-test on seed-level differences (n is large; a sign-flip permutation test is reported as a check), two-sided, alpha = 0.05. 95% bootstrap intervals (10,000 resamples), effect size d_z, minimum detectable effect at 80% power.
**Holm correction** within each family:
1. *Primary*: adaptive against C-tuned in all conditions of all environments (native and extension, P1, P3 and P4 together).
2. *Shift*: the P2 comparisons.
3. *Hedge control*: adaptive against phi = 0.5 in all conditions.
4. *Any source*: adaptive against any-source fixed phi.
5. *Heuristic*: adaptive against the tuned heuristic in CAN-Alloc.

**Minimum meaningful effect (MPE)**, relative to the baseline's mean: CAN-Alloc and DECEPT-RL 2%, GT-Engage 1%, YAWNING TITAN and CAGE-4 5%. A benefit is called *supported* only if it is significant after Holm **and** its estimate reaches the MPE.

## 7. What is native and what is not

Native: the released DECEPT-RL (horizon 30, decoy cost 0.2), GT-Engage, YAWNING TITAN and CAGE-4 settings, and the v2 CAN-Alloc game with one to three decoys. Everything else is an **extension**: other horizons, sensors, notice rates and decoy costs, and every schedule in which responsiveness changes. The changes are drawn before the episode from their own random stream and never depend on the defender. The avoider in CAGE-4 is our v1 attacker, not part of the challenge.
