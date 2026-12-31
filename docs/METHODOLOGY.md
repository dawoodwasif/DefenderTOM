# DefenderToM: method, exactly as implemented (protocol v2)

The adaptive part (phi) is derived in `ADAPTIVE_DEPTH.md`, the external environments are described in `EXTERNAL_ENVIRONMENTS.md`.

## 1. Problem

Time is split into epochs of W steps. In each epoch the defender may place at most B decoys on hosts H. It never sees the attacker's state. At epoch t it holds a history o(1:t): its own alerts, the results of its own analysis actions, and its own past actions.

This is a **budgeted allocation problem with an estimated opponent model**. It is not an I-POMDP solution: there is no nested belief over full models, no value function over interactive states, and no claim of equilibrium or long-horizon optimality. "Depth" means only which of the attacker's beliefs the defender estimates.

## 2. Belief quantities

For each host h and epoch t:

| Symbol | Meaning | Order |
|---|---|---|
| r(h) | probability that the attacker goes after h (scans or exploits it) in the next W steps, leaving decoy suspicion aside | intent |
| m(h) | probability that the attacker already holds a service map of h | first: what the attacker believes about the network |
| a(h) | probability that the attacker believes h carries a decoy | second: what the attacker believes about the defender |

m matters because of how the simulator works: a decoy only helps if it was running when the attacker scanned the host. In CAN-Alloc there is no map, so m = 0.

An estimator returns (r, m, a) and a confidence c in [0,1]. Each value is pulled toward a base rate p0: p' = c p + (1 - c) p0. The Bayes filter and the reference controllers use c = 1.

## 3. Decision rule (the same for every method)

    U_K(h) = w(h) * D(n_h) * [ r(h) * (1 - m(h)) ]^(K >= 1) * [ 1 - phi * a(h) ]^(K >= 2)
    D(n)   = (n+1)/(n+1+m0) - n/(n+m0),   m0 = 2.5

w(h) is the public loss weight and n_h the number of live decoys. D is the gain in the chance that an exploit picks a decoy instead of one of about m0 real services. The defender places decoys on the top hosts by U_K, up to its remaining budget, skipping hosts with U <= 0. U is additive over hosts, so this greedy choice is optimal for one epoch (tested by enumeration). It does not plan beyond the epoch.

- **K = 0**: no opponent model. Only w and D matter.
- **K = 1**: adds r and m.
- **K = 2**: adds a. When a = 0, K = 2 equals K = 1.
- **Adaptive**: phi = phi_t, the inferred probability that this opponent acts on its suspicion. Fixed K = 1 and K = 2 are its limits.

With phi = 1, a host the attacker surely believes to be decoyed is worth nothing: the attacker already stays away. **This is right only for attackers that act on their suspicion.** If they do not, K = 2 withholds decoys from hosts that are still under attack. The experiments test both cases.

A depth-1 method predicts an attack on h with probability r(h), a depth-2 method with r(h)(1 - phi a(h)). Belief accuracy is scored on these predictions.

## 4. Belief estimators

**Language model.** At each epoch start the model gets a fixed description of public mechanics and one line per host with its event history. It returns JSON with whole percentages for every host. The K = 1 prompt asks for r and m, the K = 2 prompt also for a and for one number for the attacker as a whole, "acts" (its phi). Output is validated strictly. Invalid output gets at most two repair requests; after that the previous belief stays and the event is counted.

**Temporal update (language model).** The new estimate is pooled with the carried belief in log-odds:

    logit p(t) = (1 - omega) logit p(t-1) + omega logit q(t),   omega = 0.7

Between calls only the defender's own actions change the belief: a completed Restore sets m(h) to about 0. No filter output enters this path.

**Bayes filter (B3).** CAGE-4: a factored filter. m(h) grows with a scan hazard that rises with recent confirmed activity in the zone and after a restore, and is updated by Bayes' rule from connection and process alerts using published sensor rates. a(h) grows with the chance that a mapped host was probed and flagged: 1 - 0.5^n x 0.9^2.5 for n decoys next to about 2.5 ordinary services, because a probe finds a decoy with probability 0.5 and mistakes an ordinary service for one with probability 0.1. CAN-Alloc: recursive Bayes over the attacker's current target with a fixed switching rate, plus an awareness track driven by decoy hits. Its four hazard constants were calibrated offline on tuning seeds 1100-1111 against simulator ground truth, which makes B3 a strong baseline; the language models get no such calibration. At run time the filter reads alerts only. In CAN-Alloc the posterior pi(h) over the current target becomes a forecast for the epoch as r(h) = 1 - (1 - pi(h))^(1 + W/3).

**Reference controllers.** They read the attacker's own records and use the same rule. They bound what better beliefs could buy *with this decision rule*; they are not optimal policies and are never compared as deployable methods.

## 5. Hybrid (B7, and `hybridA`)

Let P_H and P_B be the heuristic and belief plans for the epoch. Use P_B only if U(P_B) > (1 + margin) U(P_H), with margin = 0.25; otherwise keep the heuristic plan.

## 6. What keeps the comparison fair

- One response playbook (firewall policy, confirm alerts, restore, sweep) runs under every CAGE-4 method. Methods differ only in decoy placement.
- All methods share the observation, budget, allocator, horizon and seeds. The filter and the language model get the same sensor rates.
- Belief quality and decision quality are separated in two ways: every belief source feeds the same rule, and experiment C4 scores all estimators on identical histories produced by one fixed policy.
- Tuning used seeds 1000-1039 and 1100-1111 (CAGE-4), 5000-5299 (CAN-Alloc) and 700000-702499 (external), no language model, and no report seeds. It chose the heuristics ("static" for CAGE-4, "alerts" for CAN-Alloc). The hybrid margin made almost no difference and stayed at its initial 0.25.
- The defender's inputs are plain data built from the official blue observation vector. Tests walk that object and scan the policy code for any access to ground truth.

## 7. Environments

**CAGE-4 (primary).** The official simulator, commit 8c3c50c, bundled unmodified; 500 steps, five blue agents acting every step, W = 25, B = 5 decoys per epoch. Differences from the official challenge: one coordinator decides for all five blue agents (no message limits), and decoys have a budget. Scores are therefore not leaderboard entries. Two shims change no behaviour (tested): a stub for an unused library and a faster reward path.

Attackers:
- *official*: the released FiniteStateRedAgent, untouched. **It records decoys it detects under the hostname but looks them up by IP address, so its detections never change its behaviour.** A second-order belief cannot help against it by construction.
- *repaired*: the same agent with that lookup repaired.
- *avoider*: repaired, plus it avoids suspected hosts (90% of the time) and probes for decoys more often. Defined by us, before any defender was evaluated.

**CAN-Alloc (secondary).** An abstract allocation game with eight hosts, three critical, 60 steps, W = 5. It is **not** the earlier CAN-Defender simulator and not a model of a CAN bus. It exists because the outcome there depends on placement alone and the attacker's beliefs are exactly known. Attackers: L0 random, L1 acts on value beliefs, L2 also acts on decoy suspicion. The outcome is the exact probability of at least one critical breach given the attempts made.

## 8. Statistics

- Primary outcomes, fixed in advance: breach probability (CAN-Alloc) and the official score (CAGE-4). Attack success (root on an operational server) and the other metrics are secondary.
- The seed is the unit. Comparisons are paired by seed: mean difference, 95% bootstrap interval (10,000 resamples), Wilcoxon signed-rank test, d_z. Holm correction runs within each family and experiment (`configs/analysis.yaml`).
- "Significant" needs Holm p < 0.05 and an interval that excludes zero. Every comparison also reports the difference detectable with 80% power, so that a null result can be read.

## 9. Known limits

1. Greedy one-epoch planning. It does not value luring an attacker toward harmless hosts.
2. phi is one number per opponent and episode. It is not host-specific, and its estimate is only as good as the two behaviour models it compares.
3. In CAGE-4 the alerts carry almost no information about phi (`RESULTS.md`, section 2).
4. The number of ordinary services per host (2.5) is a public average, not what the defender observed on that host.
5. The avoider attacker and CAN-Alloc were built by us. Only the official attacker is an external test.
6. Simulation only: no human or language-model attackers.
