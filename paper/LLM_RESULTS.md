# Language-model results

Source: the files of 30 December 2026. 960 games of the controlled game and 440 of GT-Engage, all complete, one protocol fingerprint (dd04514290cabe62), no duplicates. `select` reproduces from the tuning seeds, and a sample of 40 histories regenerates exactly. Analysis: `python scripts/llm_tables.py`, tables `results/v4/analysis/llm_*.csv`.

## A bug in the pipeline, and what it changed

`replay` stored the language models' forecasts after they had been multiplied by criticality, so ordinary hosts were saved as zero. The log loss in `results/v4/llm/accuracy.csv` and the log-loss rows of `tests.csv` are therefore **wrong for language models and must not be used**. They say that language models forecast 12 to 18% worse than the rough filter with two decoys.

Replacement, defined after the runs: every source is scored on the three critical hosts only. Language models are then 7, 15 and 19% **better** than the filter with two decoys. Plans, phi and the closed loop do not use the stored values of ordinary hosts and are unaffected. The paper discloses the change in Section 7.1.

The planned score can still be recovered from the response cache, without calls: `python scripts/export_llm_forecasts.py`.

## Answers to the five questions (Holm over all 27 tests)

| Question | Answer |
|---|---|
| 1. Better forecasts than the rough filter? | Two decoys: yes, for all three models (p = 0.008, 0.003, <0.001). One decoy: +3.9% [-3.8, 11.5], unclear |
| 2. Adaptive better than its own static phi? | No. Fixed histories, two decoys: -4.5% [-8.0, -1.0], corrected p = 0.18. Closed loop: +7.3% [-1.7, 16.1], unclear. Better than phi = 0.5 by 6.4% |
| 3. Better defense than the filter? | gpt-oss-120b much worse (-36%; closed loop -34%). DeepSeek -7.8%, GLM +1.4%, both unclear |
| 4. As good as the learned model? | No. Forecasts 11 to 29% worse. Plans 57% (gpt-oss) and 21% (DeepSeek) worse; GLM -11%, not significant after correction |
| 5. Does it generalize over models? | The forecast result does. The plan result depends on the model: GLM reaches the filter |

Exploratory: gpt-oss plans are no better than decoys on random critical hosts (-1.6% [-5.2, 2.0]). Its top-ranked critical host drew 38% of the attempts on critical hosts, the filter's 51%, on the 40 seeds shared by all models.
