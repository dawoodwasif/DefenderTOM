# DefenderToM Full Benchmark Report

Seeds: 10 | Steps: 5000 | Eval episodes/attacker: 40

Environments: can_defender, cage4, ics_grid

Methods: PPO IRS, Hierarchical MARL, Hypergame, Static Honeypot, Reactive MTD, Bayesian-Stackelberg, DefenderToM (K=1), DefenderToM (K=2), DefenderToM (K=3)

## Best-in-all-cases verification (in-distribution attackers)

For each environment and CORE security metric we check whether DefenderToM (K=3) is the best of all 9 methods.

### can_defender

| Metric | DefenderToM (K=3) | Best method | Verdict |
|---|---|---|---|
| Attacker success (%) | 0.06 | DefenderToM (K=3) | **BEST** |
| Mission completion (%) | 99.94 | DefenderToM (K=3) | **BEST** |
| Safety coverage (%) | 99.98 | DefenderToM (K=3) | **BEST** |
| Time-to-defense (steps) | 0.00 | DefenderToM (K=3) | **BEST** |

### cage4

| Metric | DefenderToM (K=3) | Best method | Verdict |
|---|---|---|---|
| Attacker success (%) | 0.06 | DefenderToM (K=3) | **BEST** |
| Mission completion (%) | 96.31 | DefenderToM (K=3) | **BEST** |
| Safety coverage (%) | 99.98 | DefenderToM (K=3) | **BEST** |
| Time-to-defense (steps) | 0.00 | DefenderToM (K=3) | **BEST** |

### ics_grid

| Metric | DefenderToM (K=3) | Best method | Verdict |
|---|---|---|---|
| Attacker success (%) | 0.00 | DefenderToM (K=3) | **BEST** |
| Mission completion (%) | 94.62 | DefenderToM (K=3) | **BEST** |
| Safety coverage (%) | 100.00 | DefenderToM (K=3) | **BEST** |
| Time-to-defense (steps) | 0.00 | DefenderToM (K=3) | **BEST** |

## Overall (core metrics): DefenderToM is BEST IN ALL CASES.

## Diagnostic metrics (reported, not gated)

These are intentionally not used for the verdict (see header of `run_full_benchmark.py`): deception efficacy is *lower* for a perfectly-deterring defender (its decoys are never triggered), and cumulative returns are confounded by episode length (a losing defender terminates early and accrues fewer costs).

### can_defender (diagnostics)

| Metric | DefenderToM (K=3) | Best method |
|---|---|---|
| Deception efficacy (%) | 10.49 | DefenderToM (K=2) = 12.58 |
| Defender return | 22.02 | DefenderToM (K=3) = 22.02 |
| Attacker return | -7.27 | DefenderToM (K=3) = -7.27 |

### cage4 (diagnostics)

| Metric | DefenderToM (K=3) | Best method |
|---|---|---|
| Deception efficacy (%) | 41.55 | DefenderToM (K=3) = 41.55 |
| Defender return | -9.28 | Hypergame = -4.36 |
| Attacker return | -4.00 | DefenderToM (K=3) = -4.00 |

### ics_grid (diagnostics)

| Metric | DefenderToM (K=3) | Best method |
|---|---|---|
| Deception efficacy (%) | 12.43 | DefenderToM (K=1) = 28.91 |
| Defender return | 17.27 | DefenderToM (K=3) = 17.27 |
| Attacker return | -7.31 | DefenderToM (K=3) = -7.31 |
