# Adaptive depth: inferring whether the opponent acts on its suspicion

## 1. The question behind K = 1 or K = 2

Fixed depth-2 reasoning assumes that an attacker who suspects a decoy stays away from it. Fixed depth 1 assumes that it does not care. Both are assumptions about the opponent, not facts. Let Z = 1 if this opponent acts on decoy suspicion and Z = 0 if not, and

    phi_t = P(Z = 1 | o(1:t)),      o(1:t) = everything the defender has seen up to t.

**Decision rule** (r, m, a, w and D as in `METHODOLOGY.md`; m_t a separate factor, so U_1 below already contains 1 - m):

    U_t(h) = w(h) D(n_h) r_t(h) (1 - m_t(h)) (1 - phi_t a_t(h))

**Why this form.** Under the behaviour model P(contact with h | Z) = r(h) if Z = 0 and r(h)(1 - a(h)) if Z = 1, the posterior expected contact rate is

    (1 - phi) r + phi r (1 - a) = r (1 - phi a).

So U_t(h) = (1 - phi_t) U_1(h) + phi_t U_2(h): the posterior mean of the two fixed-depth utilities. Consequences, all tested in `tests/test_adaptive.py`:

- phi = 0 gives fixed K = 1 and phi = 1 gives fixed K = 2. Fixed depth is the special case of being certain about the opponent.
- U is additive over hosts, so the greedy top-k plan is optimal for one epoch *under this model*, as before.
- For two hosts with v = w D r (1 - m), the preferred host changes only at phi_c = (v_h - v_g) / (v_h a_h - v_g a_g). **If phi_c lies outside (0, 1) for every pair that competes for the last decoy, knowing phi is worth nothing.** This is why inferring phi well and gaining from it are different questions, and we report both.

What is assumed: Z is one property of the opponent in an episode (up to forgetting), the same for all hosts; a contact is independent of Z given r and a. phi is a probability over two behaviour models. It is not a full recursive belief, and this is not an I-POMDP solution.

## 2. Estimating phi from what the defender sees

M0 and M1 are the two behaviour models. Each predicts the defender's next observation o_t. The log posterior odds are

    l_t = g l_{t-1} + (1 - g) l_0 + log p(o_t | o(1:t-1), M1) - log p(o_t | o(1:t-1), M0),     phi_t = 1 / (1 + exp(-l_t)).

With g = 1 this is exactly Bayes' rule for two hypotheses. g < 1 forgets old evidence at a fixed rate, which limits the harm of a misspecified likelihood and lets phi follow a change. l_0 = 0 (phi_0 = 0.5).

**Identifiability.** If a_t(h) = 0 for every host, M0 and M1 predict the same observations and l_t does not move. Evidence arises only where suspicion exists *and* a contact would have been likely without it. The expected gain in log odds per step under the true model is the Kullback-Leibler divergence between the two predictions, which is close to zero when alerts are rare. phi is then decided by the prior. We report this instead of hiding it.

**Two details that matter in practice.**

1. *Not counting one surprise twice.* If the attacker returns to a host we thought it suspected, either Z = 0 or it never noticed the decoy. M1 therefore keeps its own awareness posterior a1(h) and lowers it after such a contact. Without this, unnoticed decoys push phi to 0 for every attacker.
2. *Nuisance variables.* A quiet attacker must not look like a cautious one. Both models are averaged over unknown nuisance settings with their running posterior weights: attacker activity (five scales of the contact rate) in CAGE-4, targeting style (uniform, or drawn to critical hosts) in CAN-Alloc. Without this step phi went to 0.99 for every CAGE-4 attacker on tuning seeds, including the one that ignores suspicion.

| Environment | Observation o_t | p(o_t \| M) |
|---|---|---|
| CAN-Alloc | scan alerts, exploit alerts, decoy hits per host | sum over the hidden target of (target prior under M) x (published alert rates) |
| CAGE-4 | connection or process alert per host and step | product over hosts of alert probability from (contact rate under M) x 0.7 + false alarms |
| GT-Engage | the attacker's visible action | average over a particle set of attacker types and beliefs of the public choice rule, with p as estimated (M1) or as if the asset were real (M0) |
| DECEPT-RL | the attacker's visible move | average over intent of the move probabilities, avoiding decoys (M1) or not (M0) |
| YAWNING TITAN | visible change of node states | public target rule, avoiding decoyed nodes (M1) or not (M0) |

Constants were set on tuning seeds (`scripts/tune_phi.py`, `results/tuning/`). In CAN-Alloc the grid preferred ever faster forgetting, which says that the evidence is weak; we took 0.8 per epoch and did not follow the grid to its edge.

## 3. The methods

| Name | r, m, a from | phi from | Heuristic gate |
|---|---|---|---|
| Fixed K = 1 (`filter1`, `llm1`) | filter / model | 0 | no |
| Fixed K = 2 (`filter2`, `llm2`) | filter / model | 1 | no |
| phi fixed at 0.5 (`filterH`) | filter | 0.5 | no |
| **Adaptive Bayesian** (`filterA`) | filter | likelihood, section 2 | no |
| **Adaptive LLM** (`llmA`) | language model | stated by the language model ("acts"), pooled over time like the other beliefs | no |
| **Hybrid adaptive** (`hybridA`) | language model | likelihood, section 2 | keeps the heuristic plan unless the belief plan is 25% better |
| `filterhybA` | filter | likelihood | same gate |

`filterH` is a control: it separates *learning* phi from merely *hedging* between the two depths. The K = 2 prompt asks for "acts" in every depth-2 method, so `llm2`, `llmA` and `hybridA` see the same prompt and differ only in how phi is used. `llm2` ignores it.
