"""Figures of the paper, drawn from the result files of the repository. python make_figures.py REPO OUT [names]
Text sizes and widths are for the LNCS text width (4.8 in). Colours are told apart in greyscale by marker, dash or label as well."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

AD, FX, HF, OK, RE, LG = "#A23B72", "#1F6F8B", "#6B6B6B", "#9A6A00", "#222222", "#D9D9D9"
plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "mathtext.fontset": "dejavusans", "axes.linewidth": 0.7, "legend.frameon": False, "savefig.bbox": "standard"})
W = 4.8


def letter(a, s, dx=-0.02, dy=1.03):
    a.text(dx, dy, s, transform=a.transAxes, fontweight="bold", fontsize=8.5, ha="right", va="bottom")


def box(a, x, y, w, h, t, fc="white", ec=RE, fs=7, ls="-", weight=None, color=RE):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.045", fc=fc, ec=ec, lw=0.9, ls=ls))
    a.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.25, fontweight=weight, color=color)


def arrow(a, p, q, color=RE, ls="-", rad=0.0, lw=0.9):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=lw, color=color, ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def canvas(h):
    fig = plt.figure(figsize=(W, h))
    a = fig.add_axes([0, 0, 1, 1])
    a.set_xlim(0, W), a.set_ylim(0, h), a.axis("off")
    return fig, a


# ---- Figure 1: worked example with the choice rule of CAN-Alloc (softmax, temperature 0.15) for two critical hosts
def example():
    v, sus, temp, absorb = np.array([0.97, 0.85]), np.array([0.6, 0.0]), 0.15, 0.9
    f = lambda z: (lambda e: e / e.sum())(np.exp(v * (1 - z * sus) / temp))                              # noqa: E731
    U1, U2 = absorb * f(0), absorb * f(1)                                                                # value of a decoy on host A, B
    xc = (U1[0] - U1[1]) / ((U1[0] - U1[1]) + (U2[1] - U2[0]))
    static = max(0.5 * (U1 + U2))
    gain = lambda acc: 0.5 * (acc * U1[0] + (1 - acc) * U1[1] + acc * U2[1] + (1 - acc) * U2[0]) - static  # noqa: E731
    return dict(U1=U1, U2=U2, xc=xc, static=static, good=gain(0.85), wrong=gain(0.3))


def fig1(R):
    e = example()
    fig = plt.figure(figsize=(W, 1.6))
    a = fig.add_axes([0.0, 0.02, 0.27, 0.86])
    a.set_xlim(0, 1.3), a.set_ylim(0, 1.45), a.axis("off")
    box(a, 0.40, 1.13, 0.52, 0.22, "Attacker", fc="#F1F1F1")
    box(a, 0.04, 0.42, 0.55, 0.36, "Host A\nvaluable", fc="#F6E9F0", ec=AD)
    box(a, 0.72, 0.42, 0.55, 0.36, "Host B\nless so", fc="#E6F0F3", ec=FX)
    arrow(a, (0.55, 1.13), (0.33, 0.80), color=AD), arrow(a, (0.77, 1.13), (0.99, 0.80), color=FX)
    a.text(0.31, 0.19, "decoy was\nnoticed here", ha="center", va="center", fontsize=7, color=AD)
    a.text(0.99, 0.19, "no decoy\nseen yet", ha="center", va="center", fontsize=7, color=FX)
    a.text(0.01, 1.41, "a", fontweight="bold", fontsize=8.5, va="center")
    b = fig.add_axes([0.375, 0.22, 0.235, 0.62])
    x = np.array([0, 1])
    b.plot(x, [e["U1"][0], e["U2"][0]], color=AD, lw=1.6), b.plot(x, [e["U1"][1], e["U2"][1]], color=FX, lw=1.6, ls="--")
    b.axvline(e["xc"], color=HF, lw=0.8, ls=":")
    b.text(0.02, 0.70, "decoy on A", color=AD, fontsize=7), b.text(0.99, 0.55, "decoy on B", color=FX, fontsize=7, ha="right")
    b.text(e["xc"] + 0.03, 0.02, "plan flips", color=HF, fontsize=7)
    b.set_xlim(0, 1), b.set_ylim(0, 0.92), b.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]), b.set_yticks([0, 0.3, 0.6, 0.9])
    b.set_xlabel(r"P(attacker acts on suspicion), $\phi$"), b.set_ylabel("Attacks absorbed")
    letter(b, "b", -0.22)
    c = fig.add_axes([0.80, 0.22, 0.185, 0.62])
    L = ["conditions hold", "suspicion ignored", "learned too late", "a decoy for each", "wrong model"]
    V = [e["good"], 0, 0, 0, e["wrong"]]
    for i, z in enumerate(V):
        c.plot([0, z], [i, i], color=OK if z < 0 else AD, lw=1.6), c.plot(z, i, "D" if z < 0 else "o", color=OK if z < 0 else AD if z > 0 else HF, ms=4.5)
    c.axvline(0, color=RE, lw=0.7), c.set_yticks(range(5), L), c.invert_yaxis(), c.set_xlim(-0.28, 0.28), c.set_ylim(4.5, -0.5), c.set_xticks([-0.2, 0, 0.2])
    c.set_xlabel("Gain from adapting"), c.tick_params(axis="y", length=0), c.spines["left"].set_visible(False)
    letter(c, "c", -0.62)
    return fig


def fig2(R):
    fig, a = canvas(1.62)
    a.set_ylim(0.12, 1.74)
    box(a, 0.04, 0.72, 0.84, 0.56, "Defender's view\nalerts, decoy hits,\nown placements", fc="#F1F1F1", fs=6.8)
    a.add_patch(FancyBboxPatch((1.08, 0.36), 1.42, 1.36, boxstyle="round,pad=0,rounding_size=0.05", fc="#FAFAFA", ec=HF, lw=0.8, ls="--"))
    a.text(1.79, 1.62, "Belief source", ha="center", va="center", fontsize=7.5, fontweight="bold")
    box(a, 1.15, 1.23, 1.28, 0.29, r"$U_1$: attacks if suspicion" "\nis ignored", fc="#E6F0F3", ec=FX, fs=6.8)
    box(a, 1.15, 0.84, 1.28, 0.29, r"$U_2$: attacks if suspicion" "\ndrives behavior", fc="#F6E9F0", ec=AD, fs=6.8)
    box(a, 1.15, 0.45, 1.28, 0.29, r"$\phi_t=P(Z=1\,|\,H_t)$" "\nresponsiveness", fc="#FFF6E0", ec=OK, fs=6.8)
    arrow(a, (0.88, 1.0), (1.08, 1.0))
    box(a, 2.76, 0.78, 1.0, 0.5, "Weigh and optimize\n" r"$(1-\phi_t)\,U_1+\phi_t\,U_2$", fs=6.8)
    for y in (1.375, 0.985, 0.595):
        arrow(a, (2.43, y), (2.76, 1.03 + (y - 0.985) * 0.35))
    box(a, 3.98, 0.78, 0.78, 0.5, "Decoy plan\nfor next epoch", fc="#F1F1F1", fs=6.8)
    arrow(a, (3.76, 1.03), (3.98, 1.03))
    a.plot([4.37, 4.37, 0.46], [0.78, 0.17, 0.17], color=RE, lw=0.9)
    arrow(a, (0.46, 0.17), (0.46, 0.72))
    a.text(3.35, 0.255, "network and attacker (hidden from the defender)", ha="center", va="center", fontsize=6.8, color=HF)
    a.text(3.28, 1.55, "Sources: known rules, rough filter,\nlearned model, language model", ha="left", va="center", fontsize=6.8, color=HF)
    a.plot([2.5, 3.24], [1.55, 1.55], color=HF, lw=0.7, ls=":")
    return fig


def fig3(R):
    fig, a = canvas(1.5)
    a.set_ylim(0.1, 1.6)
    a.text(0.68, 1.53, "1  Pilot", ha="center", fontsize=7.5, fontweight="bold", va="center")
    a.text(2.19, 1.53, "2  Score both plans", ha="center", fontsize=7.5, fontweight="bold", va="center")
    a.text(4.02, 1.53, "3  Decide", ha="center", fontsize=7.5, fontweight="bold", va="center")
    box(a, 0.04, 0.92, 1.28, 0.44, "Static policy plays\nplan $B_t$ (executed)", fc="#E6F0F3", ec=FX)
    box(a, 0.04, 0.22, 1.28, 0.44, "Adaptive policy watches\nplan $A_t$ (never executed)", fc="#F6E9F0", ec=AD, ls="--", fs=6.8)
    arrow(a, (0.68, 0.92), (0.68, 0.66)), a.text(0.73, 0.79, "same alerts", fontsize=6.8, va="center", color=HF)
    box(a, 1.60, 0.36, 1.18, 0.86, "Attacks seen by the\ndefender's sensors,\ncorrected for misses\nand false alarms", fc="#F1F1F1", fs=6.8)
    arrow(a, (1.32, 1.14), (1.60, 1.0), color=FX), arrow(a, (1.32, 0.44), (1.60, 0.58), color=AD, ls="--")
    a.text(2.19, 0.19, "which plan covered more?", ha="center", fontsize=6.8, color=HF, va="center")
    arrow(a, (2.78, 0.79), (3.0, 0.79))
    a.text(3.24, 0.79, "$\\hat p$\n$\\pm$ error", ha="center", va="center", fontsize=7)
    for y, t, f, c in ((1.09, "clearly above 0\ndeploy adaptive", "#F6E9F0", AD), (0.63, "too wide to tell\ncollect more games", "#FFF6E0", OK), (0.17, "no clear gain, or harm\nkeep static policy", "#E6F0F3", FX)):
        box(a, 3.62, y, 1.14, 0.36, t, fc=f, ec=c, fs=6.8)
        arrow(a, (3.46, 0.79 + (y - 0.63) * 0.25), (3.62, y + 0.18), color=HF)
    return fig


def fig4(R):
    d, p = pd.read_csv(R / "results/v4/analysis/e3_configs.csv"), pd.read_csv(R / "results/v4/analysis/e3_predictors.csv").set_index("predictor")
    s = {k: pd.read_csv(R / f"results/v5/analysis/sizes_{k}.csv") for k in ("v4", "new") if (R / f"results/v5/analysis/sizes_{k}.csv").exists()}
    fig = plt.figure(figsize=(W, 2.45))
    a = fig.add_axes([0.095, 0.145, 0.44, 0.78])
    for lo, hi, c in ((2, 14, "#F6E9F0"), (-14, -2, "#FFF6E0")):
        a.fill_between([lo, hi], lo, hi, color=c, lw=0, zorder=0)
    a.fill_between([-2, 2], -2, 2, color="#EFEFEF", lw=0, zorder=0)
    a.axhline(0, color=HF, lw=0.5), a.axvline(0, color=HF, lw=0.5), a.plot([-14, 14], [-14, 14], color=HF, lw=0.7, ls=":")
    for src, m, c, l in (("rules", "o", AD, "known rule"), ("filter", "s", FX, "rough filter"), ("learned", "^", OK, "learned model")):
        g = d[d.source == src]
        a.errorbar(100 * g.predicted, 100 * g.adv, yerr=196 * g.se, fmt="none", ecolor=c, elinewidth=0.5, alpha=0.5)
        a.plot(100 * g.predicted, 100 * g.adv, m, color=c, ms=3.4, mec="white", mew=0.3, label=l)
    a.set_xlim(-13, 13), a.set_ylim(-13, 13), a.set_xlabel("Predicted advantage from pilot (%)"), a.set_ylabel("Measured advantage (%)")
    a.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.1, labelspacing=0.25)
    a.text(12.6, 2.4, "benefit", ha="right", fontsize=7, color=AD), a.text(-2.4, -12.4, "harm", ha="right", fontsize=7, color=OK)
    letter(a, "a", -0.13, 1.0)
    b = fig.add_axes([0.785, 0.575, 0.205, 0.35])
    K = [("predicted", "shadow score"), ("osc", "decision sensitivity"), ("model", "planner's own value"), ("promised", "model's promise"), ("kappa", "plans differ")]
    for i, (k, n) in enumerate(K):
        r = p.loc[k]
        c = AD if k == "predicted" else HF
        b.plot([r.lo, r.hi], [i, i], color=c, lw=1.2), b.plot(r.spearman, i, "o", color=c, ms=4)
    b.set_yticks(range(len(K)), [n for _, n in K]), b.set_ylim(len(K) - 0.5, -0.5), b.set_xlim(-0.2, 1), b.axvline(0, color=HF, lw=0.6), b.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]), b.tick_params(axis="y", length=0)
    b.set_xlabel("Rank correlation", labelpad=1)
    letter(b, "b", -0.98, 1.0)
    c = fig.add_axes([0.665, 0.15, 0.32, 0.25])
    for k, col, m, l, ls in (("v4", HF, "s", "first 80", "--"), ("new", AD, "o", "further 80", "-")):
        if k in s:
            g = s[k][s[k].games <= 300]
            c.fill_between(range(len(g)), g.spearman_lo, g.spearman_hi, color=col, alpha=0.15, lw=0)
            c.plot(range(len(g)), g.spearman, color=col, marker=m, ms=3.2, lw=1.2, ls=ls, label=l)
    c.set_xlim(-0.2, 5.4), c.set_xticks(range(6), ["10", "25", "50", "100", "200", "300"]), c.set_ylim(0, 1), c.set_yticks([0, 0.5, 1], ["0", "0.5", "1"]), c.set_xlabel("Pilot games per attacker kind", labelpad=1), c.set_ylabel("Rank corr.")
    c.legend(loc="lower right", ncol=2, handlelength=1.6, borderaxespad=0, columnspacing=1)
    letter(c, "c", -0.24, 0.98)
    return fig


def fig5(R):
    g = pd.read_csv(R / "results/v3/analysis/confirm_tests.csv")
    g = g[g.family.isin(["Shift", "Shift grid"])]
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.02))
    fig.subplots_adjust(left=0.12, right=0.862, bottom=0.19, top=0.9, wspace=0.12)
    for a, c, t, l in zip(ax, ("native-B1", "native-B2"), ("one decoy", "two decoys"), "ab"):
        m = 100 * g[g.condition.str.startswith(c)].pivot(index="qt", columns="qd", values="adv")
        im = a.imshow(m, cmap="PuOr_r", vmin=-32, vmax=32, origin="lower", aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                z = m.iloc[i, j]
                a.text(j, i, f"{z:+.0f}" if round(z) else "0", ha="center", va="center", fontsize=7, color="white" if abs(z) > 24 else "black")
        k = [f"{100 * x:.0f}" for x in m.columns]
        a.set_xticks(range(7), k), a.set_yticks(range(7), k if a is ax[0] else [""] * 7), a.set_title(t, loc="left", fontsize=7.5)
        a.set_xlabel("Responsive attackers at deployment (%)", fontsize=7), a.tick_params(length=2)
        for s in a.spines.values():
            s.set_visible(False)
        letter(a, l, -0.03, 1.02)
    ax[0].set_ylabel("Responsive attackers\nin tuning (%)", labelpad=1)
    cb = fig.colorbar(im, cax=fig.add_axes([0.876, 0.19, 0.018, 0.71]))
    cb.set_ticks([-30, -15, 0, 15, 30]), cb.outline.set_visible(False), cb.set_label("Advantage of adapting (%)", labelpad=1)
    return fig


# rows of Figure 6: (label, file, condition, source, conditions met: relevance, timeliness, sensitivity, sound model)
ROWS = [("Controlled game (CAN-Alloc)", None, None, None, None),
        ("decoys always noticed*", 3, "notice-B2", None, "1111"), ("60% of alerts lost*", 3, "lost-alerts-B2", None, "1111"), ("two decoys", 3, "native-B2", None, "1111"), ("two decoys, learned model", 4, "native-B2", "learned", "1111"), ("one decoy", 3, "native-B1", None, "1111"),
        ("three decoys", 3, "native-B3", None, "1101"), ("rarely noticed, learned model*", 4, "rare-notice-B2", "learned", "1110"), ("clear alerts, rough filter*", 3, "clear-filter-B2", None, "1110"),
        ("Public environments", None, None, None, None),
        ("GT-Engage", 3, "GT-Engage|native", None, "1101"), ("DECEPT-RL", 3, "DECEPT-RL|native", None, "1011"), ("DECEPT-RL, costly decoys*", 3, "DECEPT-RL|cost 1.0", None, "1011"),
        ("YAWNING TITAN, blue first", 3, "YAWNING TITAN|blue first (3 networks)", None, "0-01"), ("YAWNING TITAN, red first", 3, "YAWNING TITAN|red first (3 networks)", None, "0-11"), ("CAGE-4, half our variant*", 3, "CAGE-4|native", None, "10??")]


def fig6(R):
    t3, t4 = pd.read_csv(R / "results/v3/analysis/confirm_tests.csv"), pd.read_csv(R / "results/v4/analysis/e1_tests.csv")
    t3 = t3[t3.family == "Primary"].set_index(["environment", "condition"])
    fig = plt.figure(figsize=(W, 2.65))
    a, b = fig.add_axes([0.40, 0.145, 0.2, 0.655]), fig.add_axes([0.62, 0.145, 0.3, 0.655])
    n = len(ROWS)
    for i, (l, v, c, s, k) in enumerate(ROWS):
        if v is None:
            a.text(-8.3, i, l, fontweight="bold", fontsize=7.2, va="center", ha="left")
            continue
        r = t3.loc[tuple(c.split("|")) if "|" in c else ("CAN-Alloc", c)] if v == 3 else t4[(t4.condition == c) & (t4.source == s) & t4.against.astype(str).str.contains("phi=")].iloc[0]
        a.text(-8.1, i, l, fontsize=7, va="center", ha="left")
        for j, x in enumerate(k):
            if x in "01":
                a.plot(j, i, "o" if x == "1" else "X", color=AD if x == "1" else OK, ms=4.6 if x == "1" else 5.2, mfc=AD if x == "1" else OK, mec="white", mew=0.3)
            else:
                a.text(j, i, "n/a" if x == "-" else "?", fontsize=6.8, ha="center", va="center", color=HF)
        lo, hi = 100 * r.adv_lo, 100 * r.adv_hi
        col = AD if lo > 0 else OK if hi < 0 else HF
        b.plot([lo, hi], [i, i], color=col, lw=1.4), b.plot(100 * r.adv, i, "o" if lo > 0 else "D" if hi < 0 else "s", color=col, ms=3.8)
        b.text(15.2, i, f"{100 * r.adv:+.1f}" if abs(100 * r.adv) >= 0.05 else "0.0", fontsize=7, va="center", ha="left")
    for x in (a, b):
        x.set_ylim(n - 0.4, -0.6), x.set_yticks([])
        x.spines["left"].set_visible(False)
    a.set_xlim(-0.5, 3.5), a.set_xticks(range(4), ["acts on suspicion", "known in time", "changes the plan", "sound model"], fontsize=7, rotation=38, ha="left", rotation_mode="anchor"), a.xaxis.tick_top(), a.tick_params(axis="x", length=0, pad=1), a.spines["bottom"].set_visible(False)
    b.axvspan(-2, 2, color="#EFEFEF", lw=0, zorder=0), b.axvline(0, color=HF, lw=0.6), b.set_xlim(-14, 15), b.set_xticks([-10, -5, 0, 5, 10]), b.set_xlabel("Advantage over tuned static policy (%)")
    return fig


def fig7(R):
    fig, a = canvas(1.36)
    q = ["Do the two plans\never differ?", "Are key decisions\nleft once evidence\nis in?", "Was the model built\nfor conditions\nlike these?", "What does the\nshadow pilot say?"]
    x = [0.04, 1.23, 2.42, 3.61]
    for i, (t, u) in enumerate(zip(q, x)):
        box(a, u, 0.82, 1.0, 0.5, t, fc="#F1F1F1", fs=7)
        if i < 3:
            arrow(a, (u + 1.0, 1.07), (x[i + 1], 1.07)), a.text(u + 1.095, 1.14, "yes", fontsize=6.8, ha="center", color=HF)
    for u, t in zip(x[:3], ("Static policy.\nAdapting cannot\nchange anything", "Robust static\npolicy", "Retrain on varied\nconditions, or robust\nstatic policy")):
        arrow(a, (u + 0.5, 0.82), (u + 0.5, 0.54)), a.text(u + 0.55, 0.67, "no", fontsize=6.8, color=HF)
        box(a, u, 0.05, 1.0, 0.49, t, fc="#E6F0F3", ec=FX, fs=6.8)
    arrow(a, (4.11, 0.82), (4.11, 0.54))
    box(a, 3.61, 0.05, 1.15, 0.49, "gain: adapt\nunclear: longer pilot\nelse: static policy", fc="#F6E9F0", ec=AD, fs=6.8)
    return fig


if __name__ == "__main__":
    REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    for n in sys.argv[3:] or [f"fig{i}" for i in range(1, 8)]:
        f = globals()[n](REPO)
        f.savefig(OUT / f"{n}.pdf"), f.savefig(OUT / f"{n}.png", dpi=250), plt.close(f)
    print({k: np.round(v, 3).tolist() for k, v in example().items()})
