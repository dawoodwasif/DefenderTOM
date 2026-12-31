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
    a.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.2, fontweight=weight, color=color)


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
    fig = plt.figure(figsize=(W, 1.48))
    a = fig.add_axes([0.0, 0.02, 0.27, 0.88])
    a.set_xlim(0, 1.3), a.set_ylim(0, 1.45), a.axis("off")
    box(a, 0.36, 1.13, 0.60, 0.22, "Adversary", fc="#F1F1F1")
    box(a, 0.04, 0.42, 0.55, 0.36, "Host A\nvalue 0.97", fc="#F6E9F0", ec=AD)
    box(a, 0.72, 0.42, 0.55, 0.36, "Host B\nvalue 0.85", fc="#E6F0F3", ec=FX)
    arrow(a, (0.55, 1.13), (0.33, 0.80), color=AD), arrow(a, (0.77, 1.13), (0.99, 0.80), color=FX)
    a.text(0.31, 0.19, "decoy\nrecognized", ha="center", va="center", fontsize=7, color=AD)
    a.text(0.99, 0.19, "no decoy\nobserved", ha="center", va="center", fontsize=7, color=FX)
    a.text(0.01, 1.41, "a", fontweight="bold", fontsize=8.5, va="center")
    b = fig.add_axes([0.375, 0.235, 0.235, 0.62])
    x = np.array([0, 1])
    b.plot(x, [e["U1"][0], e["U2"][0]], color=AD, lw=1.6), b.plot(x, [e["U1"][1], e["U2"][1]], color=FX, lw=1.6, ls="--")
    b.plot([e["xc"]] * 2, [0, 0.45], color=HF, lw=0.8, ls=":")
    b.text(0.02, 0.70, "decoy on A", color=AD, fontsize=7), b.text(0.99, 0.55, "decoy on B", color=FX, fontsize=7, ha="right")
    b.text(e["xc"] + 0.03, 0.05, "switch", color=HF, fontsize=7, va="center")
    b.set_xlim(0, 1), b.set_ylim(0, 0.92), b.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]), b.set_yticks([0, 0.3, 0.6, 0.9])
    b.set_xlabel(r"Responsiveness belief $\phi$"), b.set_ylabel("Attacks absorbed")
    letter(b, "b", -0.22)
    c = fig.add_axes([0.815, 0.235, 0.17, 0.62])
    L = ["conditions hold", "not responsive", "inferred too late", "a decoy per host", "misspecified"]
    V = [e["good"], 0, 0, 0, e["wrong"]]
    for i, z in enumerate(V):
        c.plot([0, z], [i, i], color=OK if z < 0 else AD, lw=1.6), c.plot(z, i, "D" if z < 0 else "o", color=OK if z < 0 else AD if z > 0 else HF, ms=4.5)
    c.axvline(0, color=RE, lw=0.7), c.set_yticks(range(5), L), c.set_xlim(-0.28, 0.28), c.set_ylim(4.5, -0.5), c.set_xticks([-0.2, 0, 0.2])
    c.set_xlabel("Gain of adapting"), c.tick_params(axis="y", length=0), c.spines["left"].set_visible(False)
    letter(c, "c", -0.80)
    return fig


def fig2(R):
    fig, a = canvas(2.02)
    B, T = 7.2, 6.8
    box(a, 0.03, 0.86, 0.80, 0.86, "Observations $H_t$\n\nalerts\ndecoy hits\nown placements", fc="#F1F1F1", fs=T)
    a.add_patch(FancyBboxPatch((1.00, 0.50), 1.36, 1.46, boxstyle="round,pad=0,rounding_size=0.05", fc="#FAFAFA", ec=HF, lw=0.8, ls="--"))
    a.text(1.68, 1.875, "Opponent model", ha="center", va="center", fontsize=B, fontweight="bold")
    box(a, 1.06, 1.42, 1.24, 0.36, "Forecast $U_1$\nsuspicion ignored ($Z{=}0$)", fc="#E6F0F3", ec=FX, fs=T)
    box(a, 1.06, 1.00, 1.24, 0.36, "Forecast $U_2$\nsuspicion acted on ($Z{=}1$)", fc="#F6E9F0", ec=AD, fs=T)
    box(a, 1.06, 0.57, 1.24, 0.36, "Evidence $d_i$: log-\nlikelihood ratio $Z{=}1$ : $Z{=}0$", fc="white", ec=OK, fs=T)
    arrow(a, (0.83, 1.31), (1.00, 1.31))
    box(a, 2.55, 0.50, 1.02, 0.50, "Responsiveness\nupdate: flip rate $h$,\nthen Bayes' rule", fc="#FFF6E0", ec=OK, fs=T)
    arrow(a, (2.30, 0.75), (2.55, 0.75), color=OK)
    box(a, 2.55, 1.24, 1.02, 0.56, "Optimization\n$\\max_A\\;(1{-}\\phi_t)U_1(A)$\n$+\\,\\phi_t U_2(A)$", fs=T)
    arrow(a, (2.30, 1.60), (2.55, 1.60), color=FX), arrow(a, (2.30, 1.18), (2.55, 1.38), color=AD)
    arrow(a, (3.06, 1.00), (3.06, 1.24), color=OK), a.text(3.11, 1.12, r"$\phi_t$", fontsize=B, va="center", color=OK)
    box(a, 3.80, 1.24, 0.95, 0.56, "Allocation $A_t$\nof $k$ decoys", fc="#F1F1F1", fs=B)
    arrow(a, (3.57, 1.52), (3.80, 1.52))
    box(a, 3.80, 0.50, 0.95, 0.50, "Network and\nadversary\n($Z$ hidden)", fc="white", ec=HF, ls="--", fs=T, color=HF)
    arrow(a, (4.275, 1.24), (4.275, 1.00))
    a.plot([4.275, 4.275, 0.10], [0.50, 0.40, 0.40], color=RE, lw=0.9), arrow(a, (0.10, 0.40), (0.10, 0.86))
    a.text(2.4, 0.335, "sensor alerts and decoy hits of the next epoch", ha="center", va="center", fontsize=T, color=HF)
    a.text(0.03, 0.115, "Exchangeable\nopponent models:", ha="left", va="center", fontsize=T, fontweight="bold", linespacing=1.15)
    for x, w, t in ((0.90, 0.72, "known rule"), (1.67, 0.98, "Bayesian filter"), (2.70, 0.80, "supervised"), (3.55, 1.20, "language model")):
        box(a, x, 0.02, w, 0.19, t, fc="#FAFAFA", ec=HF, fs=T)
    return fig


def fig3(R):
    fig, a = canvas(2.46)
    a.set_ylim(-0.76, 1.70)
    T = 6.8
    a.text(0.0, 1.64, "a", fontweight="bold", fontsize=8.5, va="center"), a.text(0.0, 0.135, "b", fontweight="bold", fontsize=8.5, va="center")
    for x, t in ((0.65, "Pilot"), (1.985, "Score"), (3.10, "Quantify"), (4.21, "Decide")):
        a.text(x, 1.64, t, ha="center", va="center", fontsize=7.5, fontweight="bold")
    box(a, 0.03, 1.07, 1.18, 0.46, "Static policy defends:\nplan $B_t$ is executed", fc="#E6F0F3", ec=FX, fs=T)
    box(a, 0.03, 0.34, 1.18, 0.46, "Adaptive policy watches:\nplan $A_t$ is recorded", fc="#F6E9F0", ec=AD, ls="--", fs=T)
    arrow(a, (0.62, 1.07), (0.62, 0.80)), a.text(0.67, 0.935, "same history $H_t$", fontsize=T, va="center", color=HF)
    box(a, 1.42, 0.34, 1.13, 1.19, "Attack attempts $\\hat n_t(h)$\nfrom sensor alerts,\ncorrected for misses\nand false alarms\n\nCredit $A_t$ and $B_t$ with\nwhat each covers", fc="#F1F1F1", fs=T)
    arrow(a, (1.21, 1.30), (1.42, 1.20), color=FX), arrow(a, (1.21, 0.57), (1.42, 0.67), color=AD, ls="--")
    box(a, 2.74, 0.34, 0.72, 1.19, "Prediction\n$\\hat p$\n\nMargin\n$u=z\\sqrt{\\widehat{se}^2{+}\\sigma^2}$", fs=T)
    arrow(a, (2.55, 0.935), (2.74, 0.935))
    for y, t, f, c in ((1.17, "$\\hat p-u>0$:\ndeploy adaptation", "#F6E9F0", AD), (0.755, "otherwise: defer,\nstatic policy stays", "#FFF6E0", OK), (0.34, "$\\hat p+u<0$:\nreject adaptation", "#E6F0F3", FX)):
        box(a, 3.68, y, 1.08, 0.36, t, fc=f, ec=c, fs=T)
        arrow(a, (3.46, 0.935 + (y - 0.755) * 0.35), (3.68, y + 0.18), color=HF)
    a.plot([0.03, 4.76], [0.235, 0.235], color=LG, lw=0.7)
    a.text(0.16, 0.135, "Procedure for practitioners, from inexpensive checks to the pilot", fontsize=7.5, fontweight="bold", va="center")
    S = [("1 Relevance", "Do plans for\n$\\phi{=}0$, $\\phi{=}1$\ndiffer?", "no: static"), ("2 Timing", "Evidence\nbefore the\nstakes?", "no: static"), ("3 Baseline", "Tune $\\phi_0$ for\nminimax\nregret", "fallback"),
         ("4 Shift", "Does static\nloss vary with\nthe mixture?", "no: less need"), ("5 Validity", "Model sound\nunder expected\nconditions?", "no: retrain"), ("6 Pilot", "Panel a with\nfixed length", "decide")]
    w, g = 0.725, 0.076
    for i, (h, q, e) in enumerate(S):
        u, c, f = 0.03 + i * (w + g), HF, "#F0F0F0"
        if i in (2, 5):
            c, f = (FX, "#E6F0F3") if i == 2 else (AD, "#F6E9F0")
        a.add_patch(FancyBboxPatch((u, -0.74), w, 0.77, boxstyle="round,pad=0,rounding_size=0.04", fc="white", ec=c, lw=0.9))
        a.text(u + w / 2, -0.06, h, fontsize=T, fontweight="bold", va="center", ha="center")
        a.text(u + w / 2, -0.315, q, fontsize=T, va="center", ha="center", linespacing=1.12)
        a.add_patch(FancyBboxPatch((u + 0.04, -0.71), w - 0.08, 0.16, boxstyle="round,pad=0,rounding_size=0.03", fc=f, ec="none"))
        a.text(u + w / 2, -0.632, e, fontsize=T, va="center", ha="center")
        if i < 5:
            arrow(a, (u + w, -0.315), (u + w + g, -0.315))
    return fig


def fig4(R):
    d = pd.read_csv(R / "results/v4/analysis/e3_configs.csv")
    n = pd.read_csv(R / "results/v5/analysis/new_configs.csv").rename(columns=dict(pred="predicted"))
    p = pd.read_csv(R / "results/v4/analysis/e3_predictors.csv").set_index("predictor")
    s = {k: pd.read_csv(R / f"results/v5/analysis/sizes_{k}.csv") for k in ("v4", "new")}
    fig = plt.figure(figsize=(W, 2.15))
    a = fig.add_axes([0.095, 0.165, 0.43, 0.775])
    for lo, hi, c in ((2, 14, "#F6E9F0"), (-14, -2, "#FFF6E0")):
        a.fill_between([lo, hi], lo, hi, color=c, lw=0, zorder=0)
    a.fill_between([-2, 2], -2, 2, color="#EFEFEF", lw=0, zorder=0)
    a.axhline(0, color=HF, lw=0.5), a.axvline(0, color=HF, lw=0.5), a.plot([-14, 14], [-14, 14], color=HF, lw=0.7, ls=":")
    for g, m, c, l, f in ((d, "o", FX, "initial study", "white"), (n, "^", AD, "replication", AD)):
        a.errorbar(100 * g.predicted, 100 * g.adv, yerr=196 * g.se, fmt="none", ecolor=c, elinewidth=0.5, alpha=0.45)
        a.plot(100 * g.predicted, 100 * g.adv, m, color=c, ms=3.4, mfc=f, mec=c if f == "white" else "white", mew=0.8 if f == "white" else 0.3, label=l)
    a.set_xlim(-13, 13), a.set_ylim(-13, 13), a.set_xlabel("Advantage predicted in shadow mode (%)"), a.set_ylabel("Advantage after deployment (%)")
    a.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.1, labelspacing=0.25)
    a.text(12.6, 2.4, "benefit", ha="right", fontsize=7, color=AD), a.text(-2.4, -12.4, "harm", ha="right", fontsize=7, color=OK)
    letter(a, "a", -0.13, 1.0)
    b = fig.add_axes([0.80, 0.56, 0.19, 0.38])
    K = [("predicted", "shadow score"), ("osc", "decision stakes*"), ("brier", "error of $\\phi_t$*"), ("model", "model value, true $Z$*"), ("promised", "model value"), ("kappa", "plan disagreement")]
    for i, (k, l) in enumerate(K):
        r = p.loc[k]
        c, g = AD if k == "predicted" else HF, -1 if k == "brier" else 1
        b.plot([g * r.lo, g * r.hi], [i, i], color=c, lw=1.2), b.plot(g * r.spearman, i, "o", color=c, ms=3.8)
    b.set_yticks(range(len(K)), [l for _, l in K]), b.set_ylim(len(K) - 0.5, -0.5), b.set_xlim(-0.2, 1), b.axvline(0, color=HF, lw=0.6), b.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]), b.tick_params(axis="y", length=0)
    b.set_xlabel("|Rank correlation|", labelpad=1, x=0.42)
    letter(b, "b", -1.02, 1.0)
    c = fig.add_axes([0.665, 0.17, 0.32, 0.205])
    for k, col, m, l, ls in (("v4", FX, "o", "initial", "--"), ("new", AD, "^", "replication", "-")):
        g = s[k][s[k].games <= 300]
        c.fill_between(range(len(g)), g.spearman_lo, g.spearman_hi, color=col, alpha=0.13, lw=0)
        c.plot(range(len(g)), g.spearman, color=col, marker=m, ms=3.2, lw=1.2, ls=ls, label=l, mfc="white" if k == "v4" else col)
    c.set_xlim(-0.2, 5.4), c.set_xticks(range(6), ["10", "25", "50", "100", "200", "300"]), c.set_ylim(0, 1), c.set_yticks([0, 0.5, 1], ["0", "0.5", "1"]), c.set_xlabel("Pilot games per adversary type", labelpad=1), c.set_ylabel("Rank corr.")
    letter(c, "c", -0.29, 1.0)
    return fig


def fig5(R):
    g = pd.read_csv(R / "results/v3/analysis/confirm_tests.csv")
    g = g[g.family.isin(["Shift", "Shift grid"])]
    fig, ax = plt.subplots(1, 2, figsize=(W, 1.58))
    fig.subplots_adjust(left=0.12, right=0.862, bottom=0.235, top=0.885, wspace=0.12)
    for a, c, t, l in zip(ax, ("native-B1", "native-B2"), ("one decoy", "two decoys"), "ab"):
        m = 100 * g[g.condition.str.startswith(c)].pivot(index="qt", columns="qd", values="adv")
        im = a.imshow(m, cmap="PuOr_r", vmin=-32, vmax=32, origin="lower", aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                z = m.iloc[i, j]
                a.text(j, i, f"{z:+.0f}" if round(z) else "0", ha="center", va="center", fontsize=7, color="white" if abs(z) > 24 else "black")
        k = [f"{100 * x:.0f}" for x in m.columns]
        a.set_xticks(range(7), k), a.set_yticks(range(7), k if a is ax[0] else [""] * 7), a.set_title(t, loc="left", fontsize=7.5)
        a.tick_params(length=2)
        for s in a.spines.values():
            s.set_visible(False)
        letter(a, l, -0.03, 1.02)
    ax[0].set_ylabel("Responsive adversaries\nin tuning (%)", labelpad=1)
    fig.text(0.49, 0.03, "Responsive adversaries at deployment (%)", ha="center", fontsize=7.5)
    cb = fig.colorbar(im, cax=fig.add_axes([0.876, 0.235, 0.018, 0.65]))
    cb.set_ticks([-30, -15, 0, 15, 30]), cb.outline.set_visible(False), cb.set_label("Advantage (%)", labelpad=1)
    return fig


# rows of Figure 6: (label, protocol, condition, source, marks: relevance, timing, decision, calibration). 1 met, 0 absent, ? unresolved, - not applicable
ROWS = [("Controlled game (CAN-Alloc)", None, None, None, None, 0),
        ("decoys always noticed*", 3, "notice-B2", None, "1111", 2), ("60% of alerts lost*", 3, "lost-alerts-B2", None, "1111", 2), ("two decoys", 3, "native-B2", None, "1111", 2), ("one decoy", 3, "native-B1", None, "1111", 2),
        ("three decoys", 3, "native-B3", None, "1101", 2), ("rarely noticed, supervised*", 4, "rare-notice-B2", "learned", "1010", 2), ("clear alerts, Bayesian filter*", 3, "clear-filter-B2", None, "1110", 2),
        ("Public environments", None, None, None, None, 0),
        ("GT-Engage", 3, "GT-Engage|native", None, "1?0?", 1), ("DECEPT-RL", 3, "DECEPT-RL|native", None, "1011", 2), ("DECEPT-RL, costly decoys*", 3, "DECEPT-RL|cost 1.0", None, "1011", 2),
        ("YAWNING TITAN, defender first", 3, "YAWNING TITAN|blue first (3 networks)", None, "0-01", 5), ("YAWNING TITAN, attacker first", 3, "YAWNING TITAN|red first (3 networks)", None, "0-11", 5), ("CAGE-4, half our variant*", 3, "CAGE-4|native", None, "1???", 5)]


def fig6(R):
    t3, t4 = pd.read_csv(R / "results/v3/analysis/confirm_tests.csv"), pd.read_csv(R / "results/v4/analysis/e1_tests.csv")
    t3 = t3[t3.family == "Primary"].set_index(["environment", "condition"])
    fig = plt.figure(figsize=(W, 2.14))
    a, b = fig.add_axes([0.36, 0.16, 0.335, 0.755]), fig.add_axes([0.705, 0.16, 0.22, 0.755])
    n = len(ROWS)
    for i, (l, v, c, s, k, th) in enumerate(ROWS):
        if v is None:
            a.text(-4.95, i, l, fontweight="bold", fontsize=7.2, va="center", ha="left")
            continue
        r = t3.loc[tuple(c.split("|")) if "|" in c else ("CAN-Alloc", c)] if v == 3 else t4[(t4.condition == c) & (t4.source == s) & t4.against.astype(str).str.contains("phi=")].iloc[0]
        a.text(-4.85, i, l, fontsize=7, va="center", ha="left")
        a.axhline(i + 0.5, color="#F2F2F2", lw=0.6)
        for j, x in enumerate(k):
            if x in "01":
                a.plot(j, i, "o" if x == "1" else "X", color=AD if x == "1" else OK, ms=4.6 if x == "1" else 5.6, mec="white", mew=0.3)
            else:
                a.text(j, i, "n/a" if x == "-" else "?", fontsize=7 if x == "-" else 8, ha="center", va="center", color=HF, fontweight="normal" if x == "-" else "bold")
        lo, hi = 100 * r.adv_lo, 100 * r.adv_hi
        b.fill_betweenx([i - 0.42, i + 0.42], -th, th, color="#E9E9E9", lw=0, zorder=0)
        col = AD if lo > 0 else OK if hi < 0 else HF
        b.plot([lo, hi], [i, i], color=col, lw=1.4), b.plot(100 * r.adv, i, "o" if lo > 0 else "D" if hi < 0 else "s", color=col, ms=3.8)
        b.text(15.2, i, f"{100 * r.adv:+.1f}" if abs(100 * r.adv) >= 0.05 else "0.0", fontsize=7, va="center", ha="left")
    for x in (a, b):
        x.set_ylim(n - 0.4, -0.6), x.set_yticks([])
        x.spines["left"].set_visible(False)
    a.set_xlim(-0.55, 3.55), a.set_xticks([0, 1, 1.93, 3.1], ["relevant", "timely", "decisive", "calibrated"], fontsize=6.6), a.xaxis.tick_top(), a.tick_params(axis="x", length=0, pad=2), a.spines["bottom"].set_visible(False)
    b.axvline(0, color=HF, lw=0.6), b.set_xlim(-14, 15), b.set_xticks([-10, -5, 0, 5, 10]), b.set_xlabel("Advantage over tuned static (%)", x=0.45)
    return fig


if __name__ == "__main__":
    REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    for n in sys.argv[3:] or [f"fig{i}" for i in range(1, 7)]:
        f = globals()[n](REPO)
        f.savefig(OUT / f"{n}.pdf"), f.savefig(OUT / f"{n}.png", dpi=250), plt.close(f)
    print({k: np.round(v, 3).tolist() for k, v in example().items()})
