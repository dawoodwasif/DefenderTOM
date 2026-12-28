# Status, protocol v2

**Done:** v1 archived unchanged; prompt sentence removed; false identification in filter and prompt; adaptive phi with five variants; GT-Engage, DECEPT-RL and YAWNING TITAN running as released; KEEP reference; all non-LLM runs on fresh seeds; statistics, figures, tables; 64 tests (two need the YAWNING TITAN environment).

**Yours to run:** the language-model stage. Nothing here says anything about language models yet.

| Part | What it decides | Model | Episodes | Calls at most |
|---|---|---|---|---|
| A1 | adaptive, fixed K = 1, fixed K = 2, direct, hybrid on CAN-Alloc | primary | 720 | 8,640 |
| GT-Engage | accuracy of second-order beliefs on 200 games; payoff on 60 games | primary | 440 | 2,020 |
| C4L | belief and phi accuracy on CAGE-4 | all three | 120 | 2,400 |
| A6 | do other models agree | second, third | 160 | 1,920 |
| C1 | CAGE-4 outcome, K = 2 and adaptive | primary | 120 | 2,400 |
| **Total** | | | **1,560** | **17,380** (v1: 21,600) |

By model: primary 13,860, second 1,760, third 1,760. At the cautious setting of 950 calls per hour that is about 15 h for the primary model and 2 h for each of the others, which can run at the same time. Tokens: about 24 M in and 30 M out if a model spends 1,500 reasoning tokens per call. Caching lowers the count, because `llm2`, `llmA` and `hybridA` share a prompt until their histories differ. Measure your seconds per call first and rerun `--stage estimate --latency N`.

**Not tested:** the real gateway, and Windows. Everything was run on Linux with Python 3.10.
