"""Write docs/RESULTS_V3.md: fixed text plus tables filled from the confirmatory result files."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dtom.adapt.analysis import AN
from dtom.adapt.figures import NICE

t = pd.read_csv(AN / "confirm_tests.csv")
k = ["environment", "condition"]
P = t[t.family == "Primary"]
side = {n: t[t.family == f].drop_duplicates(k).set_index(k).adv for n, f in (("h", "Hedge control"), ("z", "Truth"))}
CEN = set(P[(P.environment == "CAN-Alloc") & (P.adv_lo > 0) & (P.adv > .02)].condition)


def verdict(r):
    if r.p_holm < .05 and abs(r.adv) >= r.mpe:
        return "**better**" if r.adv > 0 else "**worse**"
    if r.p_holm < .05:
        return "better, below the size that matters" if r.adv > 0 else "worse, below the size that matters"
    return "no difference" if max(abs(r.adv_lo), abs(r.adv_hi)) < r.mpe else "cannot tell"


MPE = {"CAN-Alloc": .02, "DECEPT-RL": .02, "GT-Engage": .01, "YAWNING TITAN": .05, "CAGE-4": .05}
P = P.assign(mpe=P.environment.map(MPE)); P["verdict"] = [verdict(r) for r in P.itertuples()]


def pv(p):
    return "<0.001" if p < .001 else f"{p:.3f}"


rows = []
for nat, name in ((True, "**Native settings**"), (False, "**Extensions (ours)**")):
    rows.append(f"| {name} | | | | | | | |")
    for r in P[P.native == nat].sort_values("adv", ascending=False).itertuples():
        g = lambda d: f"{100 * d[(r.environment, r.condition)]:+.1f}" if (r.environment, r.condition) in d.index else ""  # noqa: E731,B023
        rows.append(f"| {r.environment}: {NICE.get(r.condition, r.condition)} | {r.n} | {r.against.split('=')[-1].rstrip(')')} | {100 * r.adv:+.1f} [{100 * r.adv_lo:.1f}, {100 * r.adv_hi:.1f}] | {pv(r.p_holm)} | {g(side['h'])} | {g(side['z'])} | {r.verdict} |")
n = P.verdict.value_counts()
S = "\n".join(f"| {NICE[r.condition.split(':')[0]]} | {100 * r.qt:.0f}% | {100 * r.qd:.0f}% | {r.against.split(' ')[0].replace('phi=', '')} | {100 * r.adv:+.1f} [{100 * r.adv_lo:.1f}, {100 * r.adv_hi:.1f}] |" for r in t[t.family == "Shift"].itertuples())
cage = P[P.environment == "CAGE-4"].iloc[0]
none = t[(t.environment == "CAGE-4") & (t.family == "No decoys")].iloc[0]
kfix = t[(t.environment == "CAGE-4") & (t.family == "Hedge control")].iloc[0]
text = f"""# Stage 2: confirmatory results (protocol v3)

The protocol was frozen (tag `protocol-v3-frozen`) before any of these seeds was used: method, hazard, fixed-phi baselines, conditions, seeds, tests and smallest effect that matters. Positive numbers favour the adaptive method. Tables below are written from `results/v3/analysis/confirm_tests.csv` by `scripts/results_v3_doc.py`.

## Adaptive against the best fixed phi, tuned for each condition

{len(P)} primary tests: **{n.get('**better**', 0)} better, {n.get('**worse**', 0)} worse**, {n.get('better, below the size that matters', 0)} better by less than the size that matters, {n.get('no difference', 0)} no difference, {n.get('cannot tell', 0)} cannot tell. *Every clear gain is in CAN-Alloc.*

| Condition | Seeds | Tuned phi | Advantage, % [95% CI] | p (Holm) | against phi = 0.5 | knowing Z | Verdict |
|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

"Knowing Z" is the advantage of a planner told the opponent type. The size that matters was set in advance: 2% (CAN-Alloc, DECEPT-RL), 1% (GT-Engage), 5% (YAWNING TITAN, CAGE-4). Opponents are half responsive, half not, where the environment has both kinds.

**Predictions made before the run.** P1 (a gain in five named conditions): all five hold. P2 (gain under a shifted population): holds above 2% in three of four cases. P3 (no effect with three decoys, GT-Engage, YAWNING TITAN with blue first): holds. P4 listed conditions without a prediction; "one change" and "gradual change" turned out as gains there, and the two harms are there as well.

**Check, not a test:** even the best of the 11 fixed values picked in hindsight on the confirmatory seeds stays behind the adaptive method, by 4.5% (two decoys), 2.8% (long), 11.7% (always noticed) and 4.9% (lost alerts). The gain is not caused by an unlucky tuning choice.

## Deployed against a different population than tuned for

| CAN-Alloc | Tuned at | Deployed at | Tuned phi | Advantage, % |
|---|---|---|---|---|
{S}

Percentages are the share of responsive opponents. Both methods were tuned on the same wrong data. The full 7 x 7 grid is `fig_v3_shift`. Its worst cells are -3% (one decoy) and -4% (two decoys), where no opponent is responsive and the fixed policy was tuned for that.

## The other questions

- **Can phi be inferred?** Accuracy (AUC of the final phi) is 0.78 with one decoy, 0.84 with two, 0.83 in the long game and 0.94 when decoys are always noticed.
- **Does the gain grow over time?** No. Over the four quarters of the long game it is 5.6, 4.2, 2.7 and 1.6%.
- **After a change of behaviour** phi crosses 0.5 in the right direction after 2 epochs (median). In 13% of episodes it never does before the end (plain Bayes 31%).
- **Against the tuned heuristic:** better by 3.4% (one decoy), 5.9% (two), 8.6% (long), 22.7% (always noticed), 16.8% (lost alerts). Worse by 2.5% when decoys are rarely noticed and by 9.0% with clear alerts and rough beliefs.
- **Against the v2 estimator:** equal or slightly worse. The switching filter is not an improvement in stationary games.
- **GT-Engage** has a published payoff that hardly depends on phi. **DECEPT-RL** decides most of its value before phi can be learned: the truth at the start is worth 0.9%, the truth after two moves nothing. **YAWNING TITAN** with red first is mixed by network (+2.0, -12.8, +8.9%) and does not separate from zero; with blue first every policy is perfect.
- **CAGE-4:** {100 * cage.adv:+.1f}% [{100 * cage.adv_lo:.1f}, {100 * cage.adv_hi:.1f}] against the tuned phi = 1.0 and {100 * kfix.adv:+.1f}% [{100 * kfix.adv_lo:.1f}, {100 * kfix.adv_hi:.1f}] against phi = 0.5, {cage.n} seeds. Smallest effect detectable with 80% power: {100 * cage.mde:.1f}%. **Placing no decoys at all has the best mean score** ({none.baseline:.1f} against {none.adaptive:.1f} for adaptive; adaptive {100 * none.adv:+.1f}% [{100 * none.adv_lo:.1f}, {100 * none.adv_hi:.1f}], not significant). In this setup we cannot show that decoys help on CAGE-4, whichever policy places them.
- **Cost:** updating phi adds no measurable time in any environment except YAWNING TITAN (52 against 43 ms per episode).

A planner told Z is not a strict upper limit. It plans one epoch at a time, and the adaptive method is occasionally level with or slightly ahead of it.

## How the run was handled

CAN-Alloc, GT-Engage and YAWNING TITAN finished first and were read while DECEPT-RL and CAGE-4 were still running. Nothing in the protocol, the method or the analysis rules was changed after that. P-values are Holm-corrected within each family (20 primary tests; 4 shift tests; the hedge, heuristic and any-source comparisons separately) and were recomputed when the last episode was in.
"""
open("docs/RESULTS_V3.md", "w", encoding="utf-8").write(text)
print(text)
