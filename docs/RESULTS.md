# Results without a language model, protocol v2 (28 December 2026)

53,260 episodes on CAGE-4 and CAN-Alloc, 58,240 in the external environments, 60 KEEP reference episodes. All seeds are new. **No language model has been called**, so nothing here says how the LLM versions perform. Intervals are 95% bootstrap, paired by seed; "significant" is after Holm correction. Source files are in `results/analysis`.

## In short

1. **Second-order reasoning is a bet on the opponent.** It helps against attackers that act on suspicion and hurts against those that do not. This now holds in CAN-Alloc and in DECEPT-RL, an environment we did not build.
2. **phi can be inferred when the attacker's choices are visible, and hardly at all from alerts.** Good in DECEPT-RL and YAWNING TITAN, moderate in GT-Engage, partial in CAN-Alloc, useless in CAGE-4.
3. **Adaptive depth avoids most of the loss from the wrong bet, but never clearly beats the right fixed depth.** It also rarely beats simply fixing phi at 0.5. The one clear gain from *learning* phi is CAN-Alloc with two decoys against L1.
4. **CAGE-4 still shows no effect of any decoy method** once incident response is good.

## 1. Can phi be inferred? (`phi.csv`, `fig_phi`)

Final estimate, prior 0.5. AUC compares opponents that act on suspicion with those that do not (0.5 is chance).

| Environment | Acts on suspicion | Does not | AUC | Reading |
|---|---|---|---|---|
| DECEPT-RL | avoider 0.91 | shortest path 0.09, random walk 0.19 | 0.98 | works within about five moves |
| YAWNING TITAN | none exists | red first 0.08 to 0.12, blue first 0.50 | – | right where decoyed and free targets compete; with blue first there is never such a choice, so phi stays at the prior |
| GT-Engage | suspicion matters 0.66 | suspicion idle 0.50 | 0.78 | moderate, from at most five actions |
| CAN-Alloc | L2 0.52 | L1 0.23, L0 0.58 | 0.63 | recognises L1. Cannot tell L2 from a random attacker, who also "stays away" by chance |
| CAGE-4 | avoider 0.65 | official 0.62 | 0.75 | **a systematic drift upward for every attacker**; the difference is too small to use |

In CAN-Alloc and CAGE-4 the average Brier score is no better than always saying 0.5.

## 2. Adaptive against fixed depth

**CAN-Alloc, breach probability (lower is better), 500 seeds**

| | L0 | L1 | L2 | L1, two decoys | L2, two decoys |
|---|---|---|---|---|---|
| Heuristic | 0.400 | **0.570** | 0.628 | **0.306** | 0.427 |
| Fixed K = 1 | 0.375 | 0.578 | 0.585 | 0.325 | 0.404 |
| Fixed K = 2 | 0.372 | 0.598 | **0.570** | 0.409 | **0.364** |
| phi fixed at 0.5 | 0.375 | 0.585 | 0.577 | 0.378 | 0.375 |
| **Adaptive** | 0.375 | 0.581 | 0.578 | 0.360 | 0.373 |
| Heuristic + adaptive | 0.377 | 0.575 | 0.578 | 0.312 | 0.403 |
| *True beliefs, K = 1* | 0.420 | 0.539 | 0.686 | | |
| *True beliefs, K = 2* | 0.417 | 0.561 | 0.474 | | |

- Against L1, adaptive beats K = 2 by 0.017 [0.012, 0.023] and loses to K = 1 by 0.003 [0.001, 0.006].
- Against L2, adaptive beats K = 1 by 0.007 [0.003, 0.011] and loses to K = 2 by 0.008 [0.004, 0.012].
- With one decoy it does not differ significantly from phi = 0.5 against any attacker. With two decoys against L1 it does: 0.018 [0.014, 0.023] better.
- **The tuned heuristic still beats adaptive against L1**, by 0.011 with one decoy and 0.054 with two. Adaptive beats it against L0 and L2.
- With true beliefs, K = 2 is worth 0.212 [0.201, 0.224] against L2. The filter recovers 0.015 of that. The rest is what better belief estimates could win.
- With 30% or 60% of alerts lost the pattern is the same. With three decoys all methods cover the three critical hosts and are equal.
- The prior of phi matters little: from 0.1 to 0.9, breach moves by at most 0.009 (`phi_prior_sensitivity.csv`).

**DECEPT-RL, episode return (higher is better), 500 games**

| | Shortest path | Random walk | Avoids decoys |
|---|---|---|---|
| Degree-greedy (published) | 2.41 | 3.93 | 1.81 |
| Best published PPO for each column | 3.26 | 4.35 | 2.39 |
| Planner, K = 0 | 4.17 | **4.89** | 4.84 |
| Planner, K = 1 | **4.22** | 4.80 | 4.74 |
| Planner, K = 2 | 4.21 | 4.61 | **5.09** |
| Planner, phi = 0.5 | 4.20 | 4.84 | 4.96 |
| **Planner, adaptive** | 4.20 | 4.84 | 4.97 |

- Against the avoider adaptive beats K = 1 by 0.236 [0.194, 0.282] and loses to K = 2 by 0.118 [0.101, 0.136].
- phi is learned almost perfectly here, yet adaptive gains only 0.013 [0.008, 0.019] over phi = 0.5. A likely reason, not tested separately: the first moves decide much of the game, and phi is still near 0.5 then.
- **All planners detect the attacker equally often** (0.92, 0.96, 0.90). Depth changes how long the attacker is delayed and how many decoys are used, not whether it is caught.
- All planners beat all published baselines. That is the value of knowing the public rules and the graph, not of reasoning depth: K = 0 does it too.

**YAWNING TITAN, ground-truth score (0 is perfect), 200 games**

| | Line 5, red first | Line 10, red first | Diamond 4, red first | All three, blue first |
|---|---|---|---|---|
| PPO (published set-up) | -90.1 | -90.1 | -90.1 | **0** |
| Planner, K = 0 | -174.4 | -174.5 | -149.2 | -144 to -206 |
| Planner, K = 1 | -34.2 | **-33.4** | -39.3 | **0** |
| Planner, K = 2 | -56.1 | -52.2 | -38.8 | **0** |
| **Planner, adaptive** | **-33.7** | -39.3 | -39.6 | **0** |

- This is the restraint test: red never reacts to decoys. Assuming that it does (K = 2) costs about 20 points on both line networks. Adaptive recovers all of that on line 5 and most of it on line 10, where it stays 5.9 [2.4, 9.6] behind K = 1.
- Fixing phi at 0.5 does as well as adaptive in all of these (-33.7, -38.7, -38.0).
- With blue first, one rule (always decoy the entry node) is perfect. PPO, K = 1, K = 2 and adaptive all find it, so these settings cannot separate methods.
- **PPO is better on its own training reward** (100 against 75 to 82 with red first). The planners optimise the repository's ground-truth score, PPO the published reward.

**GT-Engage, native defender payoff, 1,000 games per risk group**

| Published policy (sees true belief) | Published policy, our estimate | Best single action | K = 0 | K = 1 | K = 2 | Adaptive |
|---|---|---|---|---|---|---|
| 0.70 | 0.70 | 2.61 | 2.54 | 2.663 | 2.665 | 2.665 |

- **Reasoning depth makes no practical difference to the payoff** (0.002, not significant). One cheap deception action is nearly optimal whatever the attacker thinks. The large gap to the published policy arises because that policy samples from technical scores and does not maximise payoff. Do not present it as a win.
- The three risk groups replay the same games with one attacker trait changed and give almost the same numbers; they are not three independent tests.
- Beliefs can be scored here. Our estimate of the attacker's p has a mean error of 0.243 against 0.270 for always saying 0.5 (difference -0.028 [-0.032, -0.024]), correlation 0.39. Better than chance, far from accurate.
- Second-order beliefs do improve the forecast of the attacker's next action: log loss 0.611 at K = 2 against 0.666 at K = 1 (-0.055 [-0.067, -0.043]); adaptive 0.621.

**CAGE-4, official score (higher is better), 60 seeds**

| | Official | Avoider | Official, lookup repaired (40 seeds) |
|---|---|---|---|
| No decoys | -156.3 | -261.4 | -162.8 |
| Heuristic | -164.4 | -317.2 | -174.7 |
| Fixed K = 1 | -166.2 | -294.2 | -165.4 |
| Fixed K = 2 | -164.4 | -298.6 | -169.6 |
| Adaptive | -163.9 | -309.3 | -169.2 |
| *True beliefs, K = 2* | -160.9 | -273.0 | |

- None of the 37 planned comparisons is significant. In every column **no decoys has the best mean** among methods that could be deployed. Only differences above about 14 points (official) and 55 (avoider) were detectable between adaptive and fixed depth.
- KEEP, with its authors' weights, scores -191.4 on our 30 official-attacker seeds; its paper reports -193.7. That supports our set-up. The shared response playbook without decoys scores -162.5 on the same seeds, but it uses one coordinator for all agents, which the challenge does not allow, so this is not a claim to beat KEEP.

## 3. Worst-case loss (descriptive, added after seeing the results)

Largest loss against the better of the two fixed depths, over the opponents of each environment (`regret.csv`). Lower is better.

| | K = 1 | K = 2 | phi = 0.5 | Adaptive |
|---|---|---|---|---|
| CAN-Alloc, one decoy (breach) | 0.015 | 0.021 | 0.007 | 0.008 |
| CAN-Alloc, two decoys (breach) | 0.040 | 0.084 | 0.053 | **0.035** |
| DECEPT-RL (return) | 0.354 | 0.189 | 0.131 | **0.118** |
| YAWNING TITAN (score) | **0.5** | 21.9 | 5.3 | 5.9 |
| CAGE-4 (score, all differences within noise) | 1.8 | 4.4 | 12.8 | 15.1 |

This is the fairest argument for adaptive depth: insurance against the wrong assumption. Most of the insurance comes from hedging, and learning adds a little on top.

## 4. Effect of the v2 corrections

Counting false identifications raised the filter's skill for "the attacker suspects a decoy" against the avoider from 0.07 to 0.37 (different seeds). Against the official attacker it stayed near zero (0.05 to 0.01). It did not change any CAGE-4 conclusion.

## What the language-model runs can still decide

- Whether a model estimates second-order beliefs better than the filter (GT-Engage, C4L). There is room: 0.212 available, 0.015 recovered.
- Whether a model's own "acts" is a better phi than the likelihood estimate.
- Not whether decoys help on CAGE-4. Expect no effect there.
