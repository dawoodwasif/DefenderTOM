# External public environments

All three run as released, in their own Python environment. Nothing in them is edited, no opponent is added, and no scenario is changed. `scripts/fetch_external.py` downloads the pinned commits. They are not in this ZIP because of their licences.

| | GT-Engage | DECEPT-RL | YAWNING TITAN ("Beyond Rewards") |
|---|---|---|---|
| Commit | 3f8cfc937e9c | 7da4b098e691 | b9a04b39191d |
| Licence | AGPL-3.0 | **none stated** | MIT |
| Tested with | numpy 1.26.4 | gymnasium 1.0.0, stable-baselines3 2.4.0, torch 2.5.1 | gym 0.21.0, stable-baselines3 1.6.2, torch 1.13.1 (the repository's pins) |
| Defender's action | one of 46 MITRE Engage actions | place a decoy on a node, or wait | restore a node, place a decoy, or scan |
| Opponents used | 20,736 catalogue attackers, grouped by risk attitude | shortest path, random walk, decoy avoider | one red agent, on 6 published settings |
| Native outcome | discounted defender payoff `U_D_global` | episode return; detection rate | ground-truth score of the repository's evaluation script |
| First-order belief measurable? | attacker type and next action: yes | intent, from moves: yes | next target: yes |
| Second-order belief measurable? | **yes: the attacker's own p(honeypot)** | decoys are visible to the attacker, so awareness is certain; only phi is unknown | **no: red has no belief about decoys** |
| True phi | not a parameter; we score whether p would change the attacker's choice in that game | 1 for the avoider, 0 for the others | 0 by construction |
| Role | second-order accuracy, depth, payoff | does phi_t recover the opponent; does it pay | decoy allocation; does adaptive reasoning stay out of the way |

## What our adapters add, and what they do not

**Shared by all three (transferable):** a Bayesian opponent model, reasoning depth K, and phi_t as in `ADAPTIVE_DEPTH.md`.
**Specific to each (not transferable):** the action set, and a planner that maximises the environment's own outcome. The one-epoch utility of the main experiments does not fit games where an action pays off later, so within an environment every one of our methods uses the *same* planner and differs only in the opponent model.

- **GT-Engage:** rollout to the horizon with 256 sampled attackers. K = 0 takes the best payoff now. K = 1 infers the type and assumes the attacker treats the asset as real. K = 2 tracks p and assumes it acts on p.
- **DECEPT-RL:** exact dynamic programme over attacker position and decoy set. The hypotheses are intent (goal or wander) x acts on decoys (no or yes). Ties between equally good moves are split evenly, because the released code's tie-breaking order would otherwise give the attacker's identity away. `info["attacker_policy"]` is never read.
- **YAWNING TITAN:** dynamic programme over compromised nodes and live decoys, with the repository's ground-truth score as cost, on the first six nodes from the entry. A deeper compromise is restored first.

## Things a reader must know

1. **The released GT-Engage defender is privileged.** `Game.step` hands it the attacker's true belief history. We run it unchanged and mark it, and also run it with our estimate in place of the true belief.
2. **It is not a payoff maximiser.** It samples actions from a softmax over technical scores with random weights. Beating it says little about reasoning depth. The fair comparisons are K = 0, K = 1, K = 2, phi = 0.5 and the best single action.
3. **The planners know the public rules.** PPO has to learn them, and in DECEPT-RL it does not see the graph's edges, which the published degree heuristic and our planners do. "Better than PPO" is therefore not a claim about reasoning depth either.
4. **YAWNING TITAN, Blue_Red order:** `step()` returns the observation taken *before* the defender's action, so all defenders see the network one step late. We left this and let the planners predict the missing step.
5. **PPO in YAWNING TITAN** uses the repository's reward (`simple_positive`), network and hyperparameters, with three training seeds and 100,000 to 300,000 steps instead of the published 1 to 2 million. Its ground-truth score did not change after the first 50,000 steps in any run (`models/yt/*.json`). With red moving first, always restoring already earns the maximum training reward, while the ground-truth score counts the compromise in between. That gap between reward and ground truth is the subject of the repository's own paper.
6. **PPO in DECEPT-RL** was trained with the repository's three scripts unchanged, one seed each as published.
7. **Replays.** 60 stored YAWNING TITAN episodes per method were run again: ten of the eleven methods reproduce exactly. The *random* baseline does not (scores shift by a few points of about -350 to -900), because the released red agent goes through a Python set whose order changes from process to process. This does not touch any other number. 40 sampled episodes each of GT-Engage and DECEPT-RL reproduced exactly.

## Blockers and what was done instead

| Item | Blocker | Consequence |
|---|---|---|
| Diamond topology with 5 and 10 nodes | `GenerateDiamondNetwork` ignores `num_nodes` and always builds 4 nodes. The comment in the code says so | Diamond is run with its native 4 nodes, line networks with 5 and 10. We did not build a new topology |
| "Balanced" turn order | The order alternates and is not in the observation | Left out; both fixed orders are run |
| Second-order beliefs in YAWNING TITAN | Red's target rule does not look at decoys | Reported as allocation and restraint only |
| DECEPT-RL licence | None in the repository | Fetched by script, never bundled. Ask the author before redistributing |
| Weights & Biases logging | Needs an account | Training runs without it; nothing else changed |
