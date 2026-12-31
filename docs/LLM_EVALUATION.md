# Language-model evaluation, protocol v4

Nothing here has been run. No call to any gateway was made while preparing it. The pipeline was tested with a stand-in model only (`python run_llm.py check`).

## What changed since v3, and why

- **The prompt asks for two forecasts**: where the next exploits go if the attacker ignores its suspicion, and if it acts on it, plus the probability that it acts. v2 asked for contact and awareness and multiplied them, which counts suspicion twice when the contact estimate already contains avoidance (found in v3). The new question is the one the theory needs: U_1, U_2 and phi.
- **The model is told that the attacker's way of choosing targets is unknown.** It gets the public mechanics and the alert history, as the rough filter and the learned model do.
- **One answer serves every variant.** K = 1, K = 2, phi = 0.5, tuned phi and adaptive phi all use the same two forecasts, so on a fixed history these comparisons need no further calls. Under v2, each variant had its own calls.
- **Fixed histories come first.** Every belief source reads the same 12 epochs of the same games. This removes the noise that comes from different plans creating different games.
- **A1 and A7 keep their names** (one and two decoys), with new prompts, seeds and steps. The v3 grid in `configs/experiments.yaml` still runs but is superseded.

## Three steps

1. **Replay.** Histories come from a reference policy that uses no language model (rough filter, phi = 0.5). The model forecasts at each epoch. 20 seeds are for tuning, the rest for tests.
2. **Select.** On the tuning seeds only: the best fixed phi for the language model, and which reading of phi to use (the model's own number, or the likelihood of the alerts under its two forecasts, passed to the same switching filter as everywhere else). Written once to `select_<model>.json` and not overwritten.
3. **Play.** Closed loop on fresh seeds with these settings: adaptive, tuned fixed phi, and direct prompting. Two decoys only.

## Which numbers answer which question

| Question | Comparison | Where |
|---|---|---|
| 1. Better opponent forecasts without the decision rule? | log loss of the forecast: LLM against the rough filter, same histories | replay |
| 2. Adaptive better than matched fixed phi? | LLM adaptive against LLM with tuned phi and with 0.5 | replay (all phi), play |
| 3. Do better forecasts improve defence? | expected loss of the plans on the same histories; closed-loop loss against rough filter, direct prompting and heuristic | replay, play |
| 4. Better than a small trained model? | LLM against `learned`: log loss, loss of the plans, closed-loop loss | replay, play |
| 5. Do results hold for other model families? | the same replay with the second and third model | replay |

`python run_llm.py report` writes `accuracy.csv` and `tests.csv` (paired by seed, 95% bootstrap intervals, Holm over all tests, smallest detectable effect for each).

GT-Engage keeps the v2 pipeline: belief accuracy on 200 games against the attacker's own belief, payoff on 60 games. Its payoff hardly depends on phi, so read it for accuracy.

## Workload

| | Calls at most | Input tokens | Output tokens | Hours |
|---|---|---|---|---|
| Primary: replay (A7 180 seeds, A1 60 seeds) | 5,520 | 5.8 M | 9.1 M | 5.8 |
| Primary: play (A7, 40 seeds) | 2,720 | 2.9 M | 4.5 M | 2.9 |
| Primary: GT-Engage | 2,020 | 2.4 M | 3.2 M | 2.1 |
| Second and third model: replay (A7, 60 seeds), each | 1,380 | 1.4 M | 2.3 M | 1.5 |
| **Total** | **13,020** | **13.9 M** | **21.4 M** | **10.8** (models in parallel) |

At 950 calls per hour and model, 20 s per call, 8 workers and 1,500 reasoning tokens per call. Measure your own latency and run `python run_llm.py estimate --latency N`. v3 needed 16,420 calls. The primary model needs 570 calls per hour to stay below 18 h.

## What this can and cannot show

**Power, computed before any call** (`scripts/power_llm.py`, with the learned model standing in for the language model, development seeds). Smallest effects detectable with 80% power, two decoys:

| Comparison | Size of the effect for the learned model | Fixed histories, 100 / 200 seeds | Closed loop, 50 / 200 seeds |
|---|---|---|---|
| Adaptive against phi = 0.5 | 3.9% (fixed histories), 1.6% (closed loop) | 4.9% / 3.4% | 8.2% / 4.1% |
| Better against worse opponent model (learned against filter) | 13.2%, 8.6% | 8.2% / 5.8% | 11.8% / 5.9% |

So the closed loop **cannot** show an advantage of adapting over a fixed phi of the size seen elsewhere, with any affordable number of calls. That is why most calls go to fixed histories (160 test seeds, about 3.8% detectable) and the closed loop has 40 seeds. Treat the closed loop as a check of direction and of large differences, such as language model against direct prompting. If question 2 comes out inconclusive, say so; do not add seeds until it turns significant.

- Loss on fixed histories is the one-epoch value of the plans (THEORY.md, section 10), not an episode outcome.
- Outputs of the second and third model are compared on fixed histories only.
- A language model may have read the public GT-Engage code. CAN-Alloc is unpublished.
