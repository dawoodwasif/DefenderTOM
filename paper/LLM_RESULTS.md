# Language-model results

Source: the files of 30 December 2026. 960 games of the controlled game and 440 of GT-Engage, all complete, one protocol fingerprint (dd04514290cabe62), no duplicates. `select` reproduces from the tuning seeds, and a sample of 40 histories regenerates exactly. Analysis: `python scripts/llm_tables.py`, tables `results/v4/analysis/llm_*.csv`.

## The forecast score: a storage bug, found and repaired

`replay` stored the language models' forecasts after they had been multiplied by criticality, so ordinary hosts were saved as zero. The log loss in `results/v4/llm/accuracy.csv` and the log-loss rows of `tests.csv` are therefore **wrong for language models and must not be used**.

The full forecasts were recovered from the response cache without any call (`scripts/export_llm_forecasts.py`, `results/v4/llm_full/`), so the planned score, log loss over all eight hosts, is used again.

- 7,985 of 8,640 forecasts were recovered. Every recovered one agrees with the critical part stored during the run.
- The other 655 (7.6%) were overwritten: both attackers of a seed had shown the same alerts, the same prompt was sent twice at almost the same time, and the server gave two answers although the temperature was 0. All 655 fall in such epochs, none elsewhere (0 of 6,136). They are left out for every source alike.
- Check 1: filling the lost epochs in (critical part known, rest spread evenly) gives 5, 12 and 14% instead of 6, 13 and 15%.
- Check 2: critical hosts only, the replacement score of an earlier draft, gives 7, 15 and 19%.
- Plans, phi and the closed loop never used the stored values of ordinary hosts and are unaffected.

A uniform guess has log loss 2.08. The rough filter reaches 2.02 with two decoys, so beating it is a low bar. The filter is overconfident: it gives its top host 54% of the attacks on average, and that host gets 35%.

## Answers to the five questions (Holm over all 29 tests)

| Question | Answer |
|---|---|
| 1. Better forecasts than the rough filter? | Two decoys: yes, by 6, 13 and 15% for the three models (corrected p < 0.001). One decoy, gpt-oss-120b: +7.7% [2.7, 12.5], corrected p = 0.054. Exploratory: worse than the known rule (-20%) for gpt-oss-120b, unclear for the other two |
| 2. Adaptive better than its own static phi? | No. Fixed histories, two decoys: -4.5% [-8.0, -1.0], corrected p = 0.16. Closed loop: +7.3% [-1.7, 16.1], unclear. Better than phi = 0.5 by 6.4% |
| 3. Better defense than the filter? | gpt-oss-120b much worse (-36%; closed loop -34%). DeepSeek -7.8%, GLM +1.4%, both unclear |
| 4. As good as the learned model? | No. Forecasts 20 to 38% worse. Plans 57% (gpt-oss) and 21% (DeepSeek) worse; GLM -11%, not significant after correction |
| 5. Does it generalize over models? | The forecast result does. The plan result depends on the model: GLM reaches the filter |

Exploratory: gpt-oss plans are no better than decoys on random critical hosts (-1.6% [-5.2, 2.0]). Its top-ranked critical host drew 38% of the attempts on critical hosts, the filter's 51%, on the 40 seeds shared by all models.
