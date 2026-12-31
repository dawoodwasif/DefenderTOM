"""Paper figures and LaTeX tables of protocol v4, from result files only. python -m dtom.robust.figures"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..report import save, tex_table
from .analysis import AN, SRC
from .confirm import CFG

AD, FX, HF, GR, RE, OK = "#A23B72", "#1F6F8B", "#777777", "#B8B8B8", "#222222", "#B8860B"
NICE = {"native-B1": "1 decoy", "native-B2": "2 decoys", "long-B2": "4x longer", "notice-B2": "decoys always noticed", "lost-alerts-B2": "60% of alerts lost", "clear-alerts-B2": "clear alerts",
        "rare-notice-B2": "decoys rarely noticed", "one-change-B2": "opponent changes once", "other-rule-B2": "different decision rule"}


def fig_sources(acc):
    """Loss of each belief source with its tuned fixed phi and with adaptive phi."""
    C = ["native-B1", "native-B2", "notice-B2", "lost-alerts-B2", "rare-notice-B2", "other-rule-B2"]
    S = ["rules", "filter", "learned", "learnedvar", "learnedimp"]
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.0), sharey=True)
    for a, c in zip(ax.flat, C):
        g = acc[acc.condition == c].set_index("source")
        for y, s in enumerate(S):
            r = g.loc[s]
            if s != "learnedimp":
                a.plot([r.loss_tuned, r.loss_adaptive], [y, y], color=GR, lw=1.5, zorder=1)
                a.plot(r.loss_tuned, y, "s", color=FX, ms=5, label="best tuned fixed $\\phi$" if y == 0 else None)
            a.plot(r.loss_adaptive, y, "o" if s != "learnedimp" else "D", color=AD if s != "learnedimp" else OK, ms=5.5, label={"rules": "adaptive $\\phi$", "learnedimp": "no explicit $\\phi$"}.get(s))
        a.set_title(NICE[c], fontsize=9, loc="left")
        a.set_yticks(range(len(S)), [SRC[s] for s in S], fontsize=8)
        a.margins(x=0.12)
        a.grid(axis="x", color="#e8e8e8", lw=0.6)
        a.set_axisbelow(True)
    ax[0, 0].invert_yaxis()
    for a in ax[1]:
        a.set_xlabel("Expected critical breaches", fontsize=8)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8)
    fig.subplots_adjust(left=0.2, right=0.985, top=0.94, bottom=0.2, hspace=0.42, wspace=0.12)
    save(fig, AN, "fig_v4_sources")


def fig_robust(g):
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True)
    L = [("tuned", 0.1, "tuned at 10%", FX, ":", "v"), ("tuned", 0.9, "tuned at 90%", FX, "--", "^"), ("half", 0.5, "$\\phi$ = 0.5", HF, ":", "D"), ("regret", 0.5, "minimax regret $\\phi$", RE, "-", "s"), ("mixed", 0.5, "best random mix", OK, "-", "P"), ("adaptive", 0.5, "adaptive", AD, "-", "o")]
    for i, s in enumerate(("rules", "learned")):
        for j, c in enumerate(("native-B2", "notice-B2")):
            a = ax[i, j]
            for r, q, lab, col, ls, m in L:
                d = g[(g.condition == c) & (g.source == s) & (g.rule == r) & (g.tuned_at == q)]
                a.plot(100 * d.deployed_at, 100 * d.regret, color=col, ls=ls, marker=m, ms=4, lw=2 if r == "adaptive" else 1.2, label=lab, zorder=3 if r == "adaptive" else 2)
            a.axhline(0, color=GR, lw=0.8)
            a.set_title(f"{NICE[c]}, {SRC[s]}", fontsize=9, loc="left")
            a.set_xticks([0, 25, 50, 75, 100])
    for a in ax[:, 0]:
        a.set_ylabel("Regret (%)")
    for a in ax[1]:
        a.set_xlabel("Responsive opponents met (%)")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=8, columnspacing=1.0, handlelength=2.2)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.95, bottom=0.17, hspace=0.25, wspace=0.14)
    save(fig, AN, "fig_v4_robust")


def fig_predict(d, r, s):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(width_ratios=[1.45, 1]))
    a = ax[0]
    a.axhspan(-2, 2, color="#eeeeee", lw=0)
    a.axvspan(-2, 2, color="#eeeeee", lw=0)
    lim = 100 * max(d.predicted.abs().max(), d.adv.abs().max()) * 1.08
    a.plot([-lim, lim], [-lim, lim], color=GR, lw=0.8, ls="--")
    for src, c, m in (("rules", AD, "o"), ("learned", FX, "s"), ("filter", OK, "^")):
        g = d[d.source == src]
        a.errorbar(100 * g.predicted, 100 * g.adv, 196 * g.se, fmt=m, color=c, ms=4, lw=0.7, alpha=0.85, label=SRC[src])
    x0, x1 = 100 * d.predicted.min(), 100 * d.predicted.max()
    a.set_xlim(x0 - 1.5, x1 + 1.5)
    a.set_ylim(100 * (d.adv - 2.2 * d.se).min() - 1, 100 * (d.adv + 2.2 * d.se).max() + 1)
    a.set_xlabel("Predicted from the pilot (%)")
    a.set_ylabel("Measured advantage of adapting (%)")
    a.legend(fontsize=8, loc="upper left")
    a.set_title(f"{len(d)} new configurations", fontsize=9, loc="left")
    N = {"predicted": "shadow value (ours)", "model": "model value, known kind", "promised": "model's own promise", "kappa": "plan disagreement", "osc": "decision sensitivity", "brier": "accuracy of $\\phi$", "late": "loss after $\\phi$ is reliable"}
    b, r = ax[1], r.copy()
    i = r.predictor == "brier"
    r.loc[i, ["spearman", "lo", "hi"]] = -r.loc[i, ["spearman", "hi", "lo"]].to_numpy()
    r = r.sort_values("spearman")
    y = np.arange(len(r))
    b.hlines(y, r.lo, r.hi, color=[AD if p == "predicted" else HF for p in r.predictor], lw=1.5)
    b.scatter(r.spearman, y, color=[AD if p == "predicted" else HF for p in r.predictor], s=24, zorder=3)
    b.axvline(0, color=GR, lw=0.8)
    b.set_yticks(y, [N[p] for p in r.predictor], fontsize=8)
    b.set_xlabel("Rank correlation with the\nmeasured advantage (95% CI)")
    b.set_xlim(min(-0.1, r.lo.min() - 0.05), 1)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.92, bottom=0.2, wspace=0.62)
    save(fig, AN, "fig_v4_predict")


def pct(r, k="adv"):
    return f"{100 * getattr(r, k):+.1f} [{100 * getattr(r, k + '_lo'):.1f}, {100 * getattr(r, k + '_hi'):.1f}]"


def tables(e1, acc, su, e2, s, m, r):
    rows = []
    for c in CFG["alloc"]["conditions"]:
        a = acc[acc.condition == c].set_index("source")
        f = lambda fam: e1[(e1.condition == c) & (e1.family == fam)].iloc[0]  # noqa: E731,B023
        rows.append([NICE[c]] + [f"{a.loc[x].loss_adaptive:.3f}" for x in ("rules", "filter", "learned", "learnedvar", "learnedimp")] + [pct(f(f"{x}: tuned phi")) for x in ("rules", "learned", "learnedvar")])
    (AN / "tab_v4_sources.tex").write_text(tex_table(rows, ["Condition", "Known rule", "Rough", "Learned", "Varied", "No $\\phi$", "Known rule", "Learned", "Varied"], "lrrrrrrrr",
        "Learned opponent models in CAN-Alloc. Columns 2 to 6: expected critical breaches of adaptive DefenderToM with each belief source (lower is better; the last has no explicit $\\phi$). Columns 7 to 9: advantage of adaptive over the best tuned fixed $\\phi$ with the same source, \\%, with 95\\% interval.", "tab:v4sources"), encoding="utf-8")
    N = {"tuned": "tuned at each share", "half": "$\\phi=0.5$", "uniform": "uniform shares", "minimax": "minimax loss", "regret": "minimax regret", "mixed": "random mix", "adaptive": "\\textbf{adaptive}", "adaptive tuned": "adaptive, tuned prior", "adaptive regret": "adaptive, minimax-regret prior", "implicit": "learned, no $\\phi$"}
    rows = []
    for k, n in N.items():
        x = [n]
        for c in ("native-B1", "native-B2", "long-B2", "notice-B2"):
            q = su[(su.condition == c) & (su.source == "rules") & (su.rule == k)].iloc[0]
            x += [f"{100 * q.mean_regret:.1f}", f"{100 * q.worst_regret:.1f}"]
        rows.append(x)
    (AN / "tab_v4_robust.tex").write_text(tex_table(rows, ["Policy", "1 decoy: mean", "worst", "2 decoys: mean", "worst", "4x longer: mean", "worst", "Always noticed: mean", "worst"], "lrrrrrrrr",
        "Regret (\\%) over seven populations from 0 to 100\\% responsive opponents, beliefs from the known rule. For policies tuned at a share, over all pairs of training and deployment shares. Everything was chosen on tuning seeds.", "tab:v4robust"), encoding="utf-8")
    rows = [[k] + [str(int(v)) for v in m.loc[k]] for k in m.index]
    (AN / "tab_v4_predict.tex").write_text(tex_table(rows, ["Predicted", "benefit", "negligible", "harm"], "lrrr", f"Prediction from the pilot (rows) against the measured effect of adapting (columns) in {s['configs']} new configurations. Benefit and harm: at least 2\\% either way.", "tab:v4predict"), encoding="utf-8")


def main():
    e1, acc, g, su, e2 = (pd.read_csv(AN / f"{x}.csv") for x in ("e1_tests", "e1_accuracy", "e2_grid", "e2_summary", "e2_tests"))
    d, r, m, s = pd.read_csv(AN / "e3_configs.csv"), pd.read_csv(AN / "e3_predictors.csv"), pd.read_csv(AN / "e3_confusion.csv", index_col=0), json.loads((AN / "e3_summary.json").read_text())
    fig_sources(acc)
    fig_robust(g)
    fig_predict(d, r, s)
    tables(e1, acc, su, e2, s, m, r)
    print("figures and tables written to", AN)


if __name__ == "__main__":
    main()
