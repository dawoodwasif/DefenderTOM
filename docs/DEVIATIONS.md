# Changes after the first freeze

The protocol was first frozen at tag `protocol-frozen` and the report runs were started. They were stopped after the
CAN-Alloc main comparison (A1) and 28 CAGE-4 episodes, for one reason:

- **The Bayes filter answered a different question from the one it was scored on.** In CAN-Alloc it returned the
  probability that a host is the *current target*; the score asks whether the host is worked on *within the epoch*. In
  CAGE-4 its hand-set hazards over-predicted attacks (mean forecast about 0.40 against 0.23 observed on one tuning episode).
  Both made the classical baseline look worse calibrated than it is.
- **Fix.** CAN-Alloc: the posterior is converted to an epoch forecast. The conversion keeps the ranking of
  the attack forecast, so `filter1` is almost unaffected (rounding only); `filter2` and `filterhyb` multiply it by a second term and can change. CAGE-4: four hazard constants were calibrated on tuning seeds 1100-1111.
- The A1 outcomes had been seen when this was decided. No comparison, outcome, attacker, seed or budget was changed.

All earlier report results were deleted and every experiment was rerun under tag `protocol-frozen-2`.

Later, without touching any protocol file: the order of experiments in `configs/experiments.yaml` was changed (same jobs), and the
response figure was redrawn as paired differences.

# Protocol v2 (28 December 2026)

v1 is kept unchanged as `archive/DefenderToM_v1_frozen.zip` (its results also in `results/v1`). v1 numbers are not mixed with v2 numbers anywhere.

Changes from v1, all made before any v2 report seed was run (tag `protocol-v2-frozen`):

- **Prompt:** the sentence "Most hosts are quiet most of the time" is gone. The false identification rate of a probe (0.1) is stated. Depth-2 prompts also ask for "acts". No language model had been called before this change.
- **Filter:** awareness now includes false identification. The hazard constant was checked again and stayed at 0.01.
- **New methods:** `filterA`, `filterhybA`, `filterH`, `llmA`, `hybridA`.
- **Fresh seeds:** CAGE-4 from 200, CAN-Alloc from 20000, external environments from 800000.
- **Smaller CAGE-4 grid:** `random`, K = 0 and the response-strength study C8 are not repeated. They do not use the corrected filter, except for the one filter row in C8.

Made while developing the phi estimator, on tuning seeds only: (1) separate awareness under M1, (2) averaging over attacker activity and targeting style. Both were added because the first version was wrong in a visible way (phi = 0.99 for every CAGE-4 attacker, phi below 0.3 for the CAN-Alloc attacker that does act on suspicion).

After the freeze, no protocol file was changed. The external runner first failed to save the 1,200 adaptive YAWNING TITAN episodes because of a number format; the save was fixed and the same episodes were run. The regret summary and the phi-prior sensitivity were added after seeing results and are marked descriptive.

# Protocol v3 (29 December 2026)

v2 is unchanged: same results in `results/v2` and `results/nonllm`, same fingerprints. v3 is separate code (`dtom/adapt/`) with separate seeds and results (`results/v3/`).

- **Two stages.** The exploratory study chose the method; the confirmatory protocol was then frozen (tag `protocol-v3-frozen`). No hashed file was changed afterwards.
- **Dropped before the freeze, on tuning or exploratory seeds:** a slow particle filter with a mixed population, and a forecast that also counts attacks already under way. Neither was better.
- **Interim look.** CAN-Alloc, GT-Engage and YAWNING TITAN results were read while DECEPT-RL and CAGE-4 were still running. Nothing was changed because of it.
- **Analysis code** was written before the confirmatory run and tested on tuning seeds. Changed afterwards: division by zero for YAWNING TITAN with blue first (score 0 for every policy), the row "expert aggregation" removed outside CAN-Alloc (it is implemented there only and equals phi = 0.5 elsewhere), figure layout.
- **CAGE-4** was stopped once and resumed to use two processor cores. Finished episodes were kept, none was repeated or dropped.
- **Language-model grid** changed before any call: see `STATUS.md`. The non-LLM side of A7 (500 seeds) was run under the v2 code and seeds rules and added to `results/nonllm`; no v2 number changed.

# Protocol v4 (29 December 2026)

v1, v2 and v3 are unchanged: same results, same fingerprints. v4 is separate code (`dtom/robust/`), separate seeds and separate results (`results/v4/`). The adaptive method is the one of v3.

- Development changes before the freeze are listed at the end of `PROTOCOL_V4.md`.
- E3 predictions were written and committed to git before the first outcome was computed (see `git log -- results/v4/confirm` in the working repository; time stamps are also inside both files).
- The language-model stage was redesigned before any call to a model: new prompt, fixed histories first, fewer calls (`LLM_EVALUATION.md`). The v3 grid remains in `configs/experiments.yaml` and is no longer the recommended one.


## Language-model runs (30 December 2026)

`replay` stored language-model forecasts for critical hosts only. The full forecasts were recovered afterwards from the response cache, and the planned log loss over all hosts is reported. All epochs are scored. In 7.6% of them the recorded answer to the identical prompt is used, which is not the answer behind the plan (`docs/RESULTS_LLM.md`). The static weights of the filter and the learned model in Table 4 were chosen afterwards by the same rule and the same tuning seeds.
