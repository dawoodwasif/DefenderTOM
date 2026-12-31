# Language-model results

Source: the files of 30 December 2026. 960 games of the controlled game and 440 of GT-Engage, all complete, one protocol fingerprint (dd04514290cabe62), no duplicates. `select` reproduces from the tuning seeds, and a sample of 40 histories regenerates exactly. Analysis: `python scripts/llm_tables.py`, tables `results/v4/analysis/llm_*.csv`.

## The forecast score: a storage bug, found and repaired

`replay` stored the language models' forecasts after they had been multiplied by criticality, so ordinary hosts were saved as zero. The log loss in `results/v4/llm/accuracy.csv` and the log-loss rows of `tests.csv` are therefore **wrong for language models and must not be used**.

The full forecasts were recovered from the response cache without any call (`scripts/export_llm_forecasts.py`, `results/v4/llm_full/`), so the planned score, log loss over all eight hosts, is used again.

- Every one of the 8,640 epochs is scored with a recorded answer of the model to exactly its prompt.
- For 7,985 epochs this is the answer the game itself used; each agrees with the critical part stored during the run.
- For the other 655 (7.6%) it is not. Both games of a seed had sent the identical prompt at almost the same time, the server gave two answers although the temperature was 0, and the cache kept one per prompt. That one scores both games (`scripts/match_identical_prompts.py`; prompts rebuilt and compared by hash, none without an answer, none with two). The full version of the answer behind these plans was not kept. The rule was set after the runs.
- With two decoys the models then beat the filter by 5, 12 and 14%. Checks: only the 7,985 epochs, 6, 13 and 15%; the known critical part of the original answer with the rest spread evenly, 5, 12 and 14%; critical hosts only, 7, 15 and 19%.
- Plans, phi and the closed loop never used the stored values of ordinary hosts and are unaffected.

A uniform guess has log loss 2.08. The rough filter reaches 2.01 with two decoys, so beating it is a low bar. The filter is overconfident: it gives its top host 54% of the attacks on average, and that host gets 35% (on the 7,985 epochs).

## Answers to the five questions (Holm over all 29 tests)

| Question | Answer |
|---|---|
| 1. Better forecasts than the rough filter? | Two decoys: yes, by 5, 12 and 14% for the three models (corrected p = 0.002, <0.001, <0.001). One decoy, gpt-oss-120b: +5.8% [0.9, 10.8], corrected p = 0.29. Exploratory: worse than the known rule (-21%) for gpt-oss-120b, unclear for the other two |
| 2. Adaptive better than its own static phi? | No. Fixed histories, two decoys: -4.5% [-8.0, -1.0], corrected p = 0.18. Closed loop: +7.3% [-1.7, 16.1], unclear. Better than phi = 0.5 by 6.4% |
| 3. Better defense than the filter? | gpt-oss-120b much worse (-36%; closed loop -34%). DeepSeek -7.8%, GLM +1.4%, both unclear |
| 4. As good as the learned model? | No. Forecasts 21 to 39% worse. Plans 57% (gpt-oss) and 21% (DeepSeek) worse; GLM -11%, not significant after correction |
| 5. Does it generalize over models? | The forecast result does. The plan result depends on the model: GLM reaches the filter |

Exploratory: gpt-oss plans are no better than decoys on random critical hosts (-1.6% [-5.2, 2.0]). Its top-ranked critical host drew 38% of the attempts on critical hosts, the filter's 51%, on the 40 seeds shared by all models.
