# Status, protocol v3

**Done:** v1 and v2 results unchanged; exploratory study (H1 to H8); protocol v3 frozen and run on new seeds; theory with proofs; figures and tables; all without language models.

**Yours to run:** the language-model stage. Nothing here says anything about language models yet.

| Part | What it decides | Model | Calls at most |
|---|---|---|---|
| A1 | adaptive, fixed K = 1, fixed K = 2, direct, hybrid; CAN-Alloc, 1 decoy, 30 seeds | primary | 6,480 |
| A7 | the same with 2 decoys, the game in which adapting is worth most | primary | 3,600 |
| C4L | accuracy of beliefs and of phi on CAGE-4 | all three | 2,400 |
| GT-Engage | accuracy of second-order beliefs on 200 games; payoff on 60 | primary | 2,020 |
| A6 | do other models agree | second, third | 1,920 |
| **Total** | | | **16,420** |

By model: primary 12,900, second 1,760, third 1,760. At a cautious 950 calls per hour the primary model needs about **13.6 h** and the others 2 h each at the same time, so the whole stage stays **below 18 h** as long as the primary model reaches 720 calls per hour. If it is slower, stop after A1, A7 and GT-Engage.

What changed since v2, before any language-model call: 30 instead of 40 seeds in A1, the new part A7, and no language models in the CAGE-4 outcome comparison C1, which cannot separate methods at an affordable size (`docs/RESULTS.md`, `docs/RESULTS_V3.md`). The old grid is `archive/experiments_v2.yaml`.

**What to expect.** The language-model methods use the model's own beliefs in the v2 utility, not the public attacker rules. The gains of `RESULTS_V3.md` do not carry over automatically. With 30 seeds only large differences will show; treat this stage as a test of belief quality first.

**Not tested:** the real gateway, and Windows. Everything was run on Linux with Python 3.10.
