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
