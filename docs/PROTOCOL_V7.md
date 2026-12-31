# Protocol v7: supplementary experiments E1 to E7 (written 31 December 2026, before any of these runs)

Requested in the co-author comments of 30 December. All outcomes of the 160 configurations were already known, so everything here is **supplementary and descriptive**, not a new prospective test. Nothing is retuned: s = 0.88, z = 1.64, sigma = 0.0095, prior 0.5, h = 0.02. Every result is reported, whatever its sign. Code: `scripts/v7_run.py`. Output: `results/v7`.

"160 configurations" = 80 of the initial study + 80 of the replication, reported separately. Pilot = the committed pilot (same seeds, replayed), 300 games per opponent type, unless stated. Outcomes: the same 2,000 paired seeds per configuration as before.

## E1 Retuned static policy
The pilot scores twelve shadow plans: phi_0 in {0, 0.1, ..., 1} and the adaptive policy (prior 0.5).
Options: **keep** the static policy; **retune** to the phi_0 with the best score (ties: keep the current value); **adapt** always; **diagnostic** (adapt only if Eq. (9) says deploy); **best of all** (switch to the highest-scoring of the twelve, but only if its margin clears zero).
Report: expected breaches relative to keep, mean over configurations with bootstrap interval; for each option also the number of configurations made worse by at least 2%.
(a) 160 configurations. Their static policy is tuned on the deployment population, so little gain from retuning is expected.
(b) Four shifts of Section 8.2 (tuned at 10% met by 90% and the reverse, one and two decoys), known rule; also supervised model and Bayesian filter. 20 independent pilots at seeds 140000+; losses from the stored 2,000 seeds of stage v4. Main comparison of E1: adapt against retune in (b), known rule.

## E2 Wrong sensor rates
Replayed pilots of the 160 configurations are rescored with assumed values of alpha, beta or a that are wrong by -20, -10, -5, +5, +10, +20% (one at a time; probabilities capped at 1). alpha is the effective alert rate of an attempt, after alert loss. beta is zero in games without alert loss, where a relative error does nothing, so beta is also shifted by +-0.01 and +-0.02 (not below 0). The opponent model is left unchanged, so only the score is affected.
Then the margin is widened: a recommendation counts only if it holds for every combination of alpha, beta and a within +-rho of the assumed values (rho = the size of the error; for beta +-rho relative). Report accuracy, decisions, harmful and worsening deployments, with and without the wider margin.

## E3 Strategic attacker
(a) A responsive attacker that has noticed its first decoy hides this for D steps and then acts on its suspicion for the rest of the game. *Indifferent*: it ignores its suspicion while hiding. *Returning*: it re-targets the host it suspects most while hiding. D in {10, 20, 30} of 60 steps. Standard games with one and two decoys, half of the attackers responsive and all of these strategic, three opponent models. The static phi_0 stays tuned for honest attackers. Seeds 150000, 2,000 per type. Report the advantage of adapting and the losses.
    Diagnostic: the 160 configurations with all responsive attackers *returning*, D = 20, in both pilot and deployment.
(b) Pilot and deployment differ. The configurations with fixed types (51 + 48). Cases: every attacker looks unresponsive in the pilot and is responsive afterwards; the reverse; each attacker switches type (share q becomes 1 - q). Report deployments that turn out harmful (<= -2%) or worse (< 0).

## E4 Pilot without known types
Pools of 3,000 games per type (stage v5). A pilot draws 600 games at random from the population of the configuration, unweighted. Configurations whose attackers change type during the game already had an unstratified pilot, of 300 games; for them both 300 and 600 are reported. One draw (random seed 4) gives Table 1 again; the mean over 200 draws shows its spread.

## E5 Stronger baselines for the diagnostic
Fitted on the 60 development configurations only, applied to the 160: majority class per opponent model; ridge regression and random forest on the configuration features (no pilot); the model's own value estimate, scaled on development data. Report accuracy, balanced accuracy, and rank correlation, also by opponent model. Simulated deployment under the opponent model is not run: for the known rule it equals the outcome simulation itself (the rule is the attacker), for the other two models it needs a generative model of whole games that they do not provide.

## E6 Particles
Known rule with 512 and 2,048 particles instead of 128, adaptive policy, seeds 60000 to 61999, both standard games, against the stored supervised model on the same seeds.

## E7 Measurable conditions
From each pilot: relevance (loss at stake between the phi = 0 and phi = 1 plans), timing (share of the loss after phi is within 0.25 of the type), decision (share of epochs in which the adaptive plan differs), calibration (Brier score of phi). Rule: benefit if relevance, timing and decision exceed their cut-offs and the Brier score is below its cut-off; harm if relevance and decision exceed theirs and the Brier score does not; otherwise negligible. Cut-offs: grid of development quintiles, highest balanced accuracy on the 60 development configurations; ties broken by the first in order. Then applied once to the 160.
Timing and calibration need the type, so this is an explanation, not a tool for a live defender.

## Notes added after the freeze
- Before any result: the replication pilots are the first 300 games of blocks of 3,000 (stage v5). The random numbers of the particle filters depend on the block size, so the blocks are replayed whole and cut to 300 games. This returns the committed predictions exactly.
