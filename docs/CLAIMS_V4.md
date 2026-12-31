# What can be claimed after protocol v4, and what a reviewer will still ask

## Strongest defensible claims

1. **The value of adaptive opponent modelling follows three conditions and one safeguard**: the opponent acts on its suspicion, this can be learned before the decisions that matter, and it changes those decisions; the opponent model must be right enough. Proven for a planning epoch, and the experiments sort themselves accordingly, gains, nulls and harm alike.
2. **It does not need the attacker's decision rule.** In the controlled game a small model trained on alerts, with only the kind of opponent in each training game as extra label, gives fewer breaches than the published rule (4.6 and 5.8%), and adapting on top of it beats its best fixed phi (1.5 and 3.6%).
3. **It is more than robust tuning.** Against the fixed phi with the smallest worst-case regret, adaptive has 5.4% lower mean loss (2 decoys, known rule) and a worst regret of 6 instead of 10%. No static policy, not even a randomised one, closed the gap in the two-decoy games with known rules.
4. **A defender can find out in advance.** A pilot in which the adaptive method only watches predicted the effect in 80 new configurations with rank correlation 0.80. 80% of classes were right (65% by always guessing the most common), with one wrong sign. This is the most novel result and the best answer to "when should I use this?".
5. **It can hurt, predictably.** The pilot found 9 of 13 harmful configurations.

## Do not claim

- A gain on any public benchmark over the best tuned fixed policy. There is none.
- That an explicit phi beats a learned model without one. In stationary games it does not; in three of nine conditions the model without phi was 1.6 to 2.3% better. The explicit form was better when the opponent changed (2.0%), and it is what makes the theory, the prior and the pilot test possible.
- That a learned model works under any conditions. Trained on nominal games it fails with lost alerts (22% worse than the known rule). Training on varied games repairs this and leaves little for phi to add.
- Long-run optimality, or that the pilot test is a guarantee. Only "plans never differ, so nothing changes" is a theorem.
- Novelty of the switching filter. Anything about language models.

## What reviewers will still ask, most serious first

1. **"The benefit exists only in your own game."** True. Answer with the framing (controlled evidence for the mechanism, public benchmarks for its limits), with the prospective test, and with the statement that none of the four public benchmarks, as released, meets all three conditions. Do not soften it.
2. **"Why phi at all, if a black-box model does as well?"** New with v4. Answer: the model without phi is itself adaptive, so the result supports adaptation; phi adds a prior that can be set without retraining, better behaviour under change, and a diagnosis. Be ready to have contribution 2 read as a framework, not as a performance gain.
3. **"Training labels need the kind of opponent."** Yes: a red team or a simulator supplies them. Without such labels only the model without phi can be trained.
4. **"Effects are small."** 1.5 to 5% in the native games. Lead with robustness and prediction.
5. **"One bit of responsiveness, two kinds of opponent."** Partial responsiveness appears only in the changing-opponent conditions.
6. **"The pilot costs 300 games per kind."** With fewer alerts it needs more; the one wrong sign had the widest interval. We did not study how short a pilot can be.
7. **"The theory covers one epoch."** Theorem 9 links it to episodes, but its bound is loose. The link is empirical.
8. **CAGE-4:** no decoys at all had the best mean score in our setup (v3).
