# Pending language-model results and where they go

Search `main-v0.tex` for `\pending` and `\pc` (a red dash in a table). Nothing in the abstract, the introduction or the contributions depends on these.
All values come from `python run_llm.py report`, which writes `accuracy.csv` and `tests.csv` in the results folder of your runs.

| Tag | Where in the paper | What to insert | Source |
|---|---|---|---|
| LLM-A1 | Table 4, column "1 decoy"; Section 8.5, first placeholder | forecast log loss for one decoy: gpt-oss-120b, rough filter, learned model | `accuracy.csv`, budget 1, `forecast_log_loss` |
| LLM-A7 | Table 4, column "2 decoys" and AUC; Section 8.5, first placeholder | the same for two decoys, plus `phi_auc` | `accuracy.csv`, budget 2 |
| LLM-FIXED | Table 4, last three columns; Section 8.5 | loss with the tuned static weight and with adaptive phi, advantage and interval | `accuracy.csv` (`loss_adaptive`), `tests.csv`, question "2 adaptive vs fixed", setting "fixed histories" |
| LLM-LEARNED | Table 4, row "learned model"; Section 8.5 | log loss and plan loss against the learned model | `tests.csv`, question "4 vs learned model" |
| LLM-GENERALIZATION | Table 4, rows DeepSeek and GLM; Section 8.5 | the same columns for 60 seeds | `accuracy.csv`, other models |
| LLM-CLOSED-LOOP | Appendix C, Table 6 | expected breaches and paired differences, 40 seeds | `tests.csv`, setting "closed loop" |
| LLM-GTE | Appendix C, "Transfer" | error of the estimated attacker belief on 200 games, payoff on 60 | GT-Engage part of the v2 pipeline |
| LLM-COST | Appendix C, "Cost" | calls, tokens, median latency, invalid replies, fallbacks | `use` record of each run |

The tuned static loss for the language model (`loss_phi=` columns) is written only for 0, 0.5 and 1; for the selected weight use the baseline of the matching row in `tests.csv` (relative difference and difference give the baseline).

## How to phrase what comes out

- **LLM better than the rough filter, adaptive no better than static:** a general model forecasts well, and responsiveness adds nothing on these histories. This fits Section 8.3 (implicit model).
- **No difference anywhere:** say what effect the test could have detected (about 3.8% on fixed histories, 8 to 9% in closed loop).
- **LLM worse than the learned model:** a small model trained on the task is the better and cheaper choice.
- **LLM adaptive better by at least 2% with a significant test:** only then consider a fifth contribution and one sentence in the abstract. Fixed histories alone support a claim about plans, not about whole games.
- Do not add seeds until a result turns significant.
- After inserting text, check that the main part still ends on page 16.
