# Protocol v5: pilot size and a three-way recommendation

Two low-cost analyses of the shadow-mode diagnostic (E3 of protocol v4). No earlier method, scale, threshold, seed or result changes. Code: `dtom/robust/deploy.py`. Results: `results/v5/`.

## Status of each part

| Part | Status |
|---|---|
| Pilot size on the 60 development configurations | exploratory |
| Pilot size on the 80 configurations of v4 | **exploratory**: their outcomes were known when this analysis was designed. The pilots are new games |
| Choice of the three-way rule | tuned on the 60 development configurations only |
| Three-way rule on the 80 v4 configurations | descriptive: outcomes were known |
| Three-way rule and pilot size on **80 new configurations** (draw seed 2028) | **prespecified follow-up**: rule fixed and recommendations written and committed before any outcome is computed |

## A. How many pilot games are needed?

For every configuration the tuned fixed policy plays 3,000 fresh games per opponent kind while the adaptive method only watches. They are cut into disjoint pilots of 10, 25, 50, 100, 200 and 300 games per kind. Within one size no game is used twice, so pilots of one size are independent. Pilots of different sizes reuse the same games and are therefore dependent: no test between sizes is made.
Reported for each size, averaged over the disjoint pilots: rank correlation with the measured effect, share of right classes, share of harmful configurations found, share of harmful configurations called beneficial, mean absolute error. Intervals: bootstrap over configurations with one randomly chosen pilot each, so they include both the choice of configurations and the luck of a single pilot.

## B. Deploy, keep the static policy, or collect more evidence

With the prediction p, its sampling error se (delta method) and the error that remains with an unlimited pilot (model_sd, from the development configurations), let s = z sqrt(se^2 + model_sd^2). Deploy if p - s > a. Keep the static policy if p + s < b. Otherwise collect more games. z, a and b are chosen on the development configurations: highest realised gain among the rules that deploy in harmful configurations at most 2% of the time, for a pilot that grows from 10 to 300 games and keeps the static policy if still undecided.
Reported: share of decisions reached, deployments in harmful configurations, beneficial configurations missed, realised gain over the static policy. Comparison: never adapt, always adapt, avoid predicted harm, adapt only on predicted benefit, perfect hindsight.

## Seeds

Pools: development 100000 to 102999, v4 configurations 110000 to 112999, new configurations 120000 to 122999. New configurations: tuning of the fixed phi 8800 to 8999, outcomes 130000 to 131999.

## Rule fixed on the development configurations (before the new configurations were simulated)

z = 1.64, model_sd = 0.00947, a = b = 0 (`models/deploy_rule.json`; search table `results/v5/analysis/rule_search_dev.csv`). In words: deploy if the one-sided 95% bound of the predicted advantage is above zero, keep the static policy if it is below zero, otherwise collect more games.
**Predictions for the 80 new configurations.** (V1) Rank correlation at 300 games above 0.6. (V2) It is lower at 10 games than at 300. (V3) The rule deploys in at most 5% of harmful cases. (V4) Its gain is positive, and below the gain of simply avoiding predicted harm in the reach of its decisions, because it leaves unclear cases to the static policy.
