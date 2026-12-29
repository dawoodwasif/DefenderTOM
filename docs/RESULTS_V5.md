# Results of protocol v5 (pilot size and three-way recommendation)

Tables: `results/v5/analysis`. The rule was fixed and the recommendations for 80 new configurations were committed (601fa77) before the first outcome. The chained run stopped once before the outcomes because the commit had no git identity in that shell; the commit was made by hand and the outcomes were started after it.

## Replication on 80 new configurations (prespecified)

| | First set (v4) | New set (v5) |
|---|---|---|
| Rank correlation, committed predictions | 0.80 [0.64, 0.91] | 0.70 [0.52, 0.83] |
| Right classes / always "negligible" | 80% / 65% | 85% / 74% |
| Harmful configurations found | 9 of 13 | 4 of 7 |
| Wrong sign | 1 | 0 |

The correlation is lower than in the first set. Both numbers are reported in the paper.

## Pilot size, new configurations (means over disjoint pilots)

| Games per kind | Rank correlation | Right classes | Harm found | Harm called benefit | Mean error, points |
|---|---|---|---|---|---|
| 10 | 0.25 | 53% | 50% | 32% | 4.1 |
| 25 | 0.37 | 63% | 50% | 26% | 2.5 |
| 50 | 0.47 | 71% | 50% | 18% | 1.8 |
| 100 | 0.59 | 79% | 50% | 11% | 1.3 |
| 200 | 0.69 | 84% | 50% | 5% | 1.0 |
| 300 | 0.74 | 86% | 53% | 4% | 0.9 |
| 3000 | 0.85 | 93% | 57% | 0% | 0.7 |

Pilots below 100 games are not reliable. Even 3,000 games miss 3 of 7 harms: these are errors of the score itself, not of sampling.

## Three-way rule, new configurations

- 300 games, one look: a decision in 16 of 80. 14 deployments, all with a positive effect, 11 of them at least 2%. 2 rejections, both harmful. 64 "collect more", of which 56 have a negligible effect.
- Growing pilot with a look at every size: 40% decided, gain 0.5%, but **deployed in 13% of harmful cases** (0% on the development configurations). Repeated looks inflate errors. The paper recommends a fixed length.
- Gains over the static policy: always adapt 0.3%, avoid predicted harm 0.5%, adapt only on predicted benefit 0.5%, rule 0.5%, perfect hindsight 0.8%.

## Predictions made before the run

| | Prediction | Outcome |
|---|---|---|
| V1 | rank correlation at 300 games above 0.6 | held (0.70 for the committed pilot, 0.74 on average) |
| V2 | lower at 10 games | held (0.25) |
| V3 | the rule deploys in at most 5% of harmful cases | held for one look at 300 games (2.9%), **failed for the growing pilot (12.9%)** |
| V4 | positive gain, below avoiding predicted harm | held (0.51% against 0.54%) |
