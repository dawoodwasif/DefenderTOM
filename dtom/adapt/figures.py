"""Paper figures of protocol v3, from result files only. python -m dtom.adapt.figures"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..report import save
from .analysis import AN, EXP, FIX, OUT, Q, load_alloc
from .confirm import CFG, cell

AD, FX, HF, GR, RE = "#A23B72", "#1F6F8B", "#777777", "#B8B8B8", "#222222"
NICE = {"native-B1": "1 decoy", "native-B2": "2 decoys", "native-B3": "3 decoys", "native-B1-filter": "1 decoy, rough beliefs", "native-B2-filter": "2 decoys, rough beliefs", "long-B2": "4x longer",
        "notice-B2": "decoys always noticed", "lost-alerts-B2": "60% of alerts lost", "one-change-B2": "one change", "random-long-B2": "random changes, 4x longer", "gradual-B2": "gradual change",
        "multiple-B1": "several changes, 1 decoy", "rare-notice-B1": "decoys rarely noticed, 1 decoy", "clear-filter-B2": "clear alerts, rough beliefs", "native": "native", "cost 1.0": "costly decoys"}


def fig_advantage(t):
    """Primary family: adaptive against the condition-tuned fixed phi."""
    d = t[t.family == "Primary"].copy()
    d["lab"] = [("CAN-Alloc: " if r.environment == "CAN-Alloc" else r.environment + ": ") + NICE.get(r.condition, r.condition) for r in d.itertuples()]
    d["grp"] = np.where(d.native, 0, 1)
    d = d.sort_values(["grp", "adv"], ascending=[True, False])
    fig, ax = plt.subplots(figsize=(7.2, 0.235 * len(d) + 1.0))
    y = np.arange(len(d)) + d.grp.to_numpy() * 0.9
    ax.axvspan(-2, 2, color="#eeeeee", lw=0)
    ax.axvline(0, color="#888888", lw=0.8)
    for yy, r in zip(y, d.itertuples()):
        c = AD if r.p_holm < 0.05 and r.adv > 0 else FX if r.p_holm < 0.05 else HF
        ax.plot([100 * r.adv_lo, 100 * r.adv_hi], [yy, yy], color=c, lw=1.5)
        ax.plot(100 * r.adv, yy, {AD: "o", FX: "s", HF: "D"}[c], color=c, ms=4.5, mfc=c if c != HF else "white")
    ax.set_yticks(y, d.lab, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Advantage of adaptive over the best tuned fixed $\\phi$ (% of its mean outcome, 95% CI)")
    n = (d.grp == 0).sum()
    ax.text(1.0, -0.9, "Native settings", ha="right", va="center", fontsize=8, fontweight="bold", transform=ax.get_yaxis_transform())
    ax.text(1.0, n - 0.05, "Extensions", ha="right", va="center", fontsize=8, fontweight="bold", transform=ax.get_yaxis_transform())
    for c, m, l in ((AD, "o", "better (Holm)"), (FX, "s", "worse (Holm)"), (HF, "D", "not significant")):
        ax.plot([], [], m, color=c, mfc=c if c != HF else "white", ms=4.5, label=l)
    ax.legend(loc="upper center", bbox_to_anchor=(0.3, -0.5 / (0.235 * len(d) + 1.0) * 1.4), ncol=3, fontsize=8)
    ax.set_ylim(y.max() + 0.6, -1.4)
    save(fig, AN, "fig_v3_advantage")


def fig_population():
    p = pd.read_csv(AN / "confirm_populations.csv")
    base = json.loads((OUT / "baselines.json").read_text())["alloc"]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.75))
    for i, nm in enumerate(("native-B1", "native-B2", "long-B2")):
        g = p[p.condition == nm]
        ref = g[g.policy == "truth"].set_index("q").loss
        for k, l, c, m, ls in (("phi=0.0", "fixed K=1", FX, "o", "--"), ("phi=1.0", "fixed K=2", "#B8860B", "s", "--"), ("phi=0.5", "fixed $\\phi$=0.5", HF, "D", ":"),
                               (base[nm]["condition"], "best tuned fixed $\\phi$", RE, "^", "-"), ("adaptive", "adaptive", AD, "o", "-")):
            x = g[g.policy == k].set_index("q").loss
            ax[i].plot(100 * x.index, 100 * (x / ref - 1), marker=m, color=c, ls=ls, ms=4, lw=2 if k == "adaptive" else 1.3, label=l)
        ax[i].axhline(0, color=GR, lw=0.8)
        ax[i].set_ylim(-4, 26)
        ax[i].set_title(f"{'1 decoy' if nm.endswith('B1') else '2 decoys'}{', 4x longer (ext.)' if nm.startswith('long') else ''}", fontsize=9, loc="left")
        ax[i].set_xlabel("Responsive opponents (%)")
        ax[i].set_xticks([0, 25, 50, 75, 100])
    ax[0].set_ylabel("Extra expected breaches\nover knowing Z (%)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8, columnspacing=1.2, handlelength=2.2)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.9, bottom=0.31, wspace=0.2)
    save(fig, AN, "fig_v3_population")


def fig_shift(t):
    s = t[t.family.isin(["Shift", "Shift grid"])].copy()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for i, nm in enumerate(("native-B1", "native-B2")):
        M = 100 * s[s.condition.str.startswith(nm)].pivot(index="qt", columns="qd", values="adv").loc[Q, Q].to_numpy()
        im = ax[i].imshow(M, cmap="PRGn_r", vmin=-25, vmax=25)
        for a in range(len(Q)):
            for b in range(len(Q)):
                ax[i].text(b, a, f"{M[a, b]:+.0f}", ha="center", va="center", fontsize=7.5, color="white" if abs(M[a, b]) > 17 else "black")
        ax[i].set_xticks(range(len(Q)), [f"{100 * q:.0f}" for q in Q])
        ax[i].set_yticks(range(len(Q)), [f"{100 * q:.0f}" for q in Q])
        ax[i].set_xlabel("Responsive opponents met (%)")
        ax[i].set_title(("1 decoy", "2 decoys")[i], fontsize=9, loc="left")
    ax[0].set_ylabel("Responsive share tuned for (%)")
    fig.subplots_adjust(left=0.08, right=0.88, top=0.92, bottom=0.14, wspace=0.18)
    fig.colorbar(im, cax=fig.add_axes([0.905, 0.2, 0.018, 0.64]), label="Advantage of adaptive (%)", ticks=[-20, -10, 0, 10, 20])
    save(fig, AN, "fig_v3_shift")


def fig_change():
    """One exogenous change per episode, aligned to it."""
    z = load_alloc("one-change-B2", "adaptive")
    Z, P = z["align_z"], z["align_phi"]
    v, h = load_alloc("one-change-B2", "v2"), load_alloc("one-change-B2", "bma")
    first = (Z[:, 0] > 0.5)
    ch = np.array([np.flatnonzero(np.abs(np.diff(r)) > 0)[0] + 1 for r in Z])
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    R = np.arange(-3, 7)
    for i, (sel, name) in enumerate(((~first, "starts to act on suspicion"), (first, "stops acting on suspicion"))):
        for d, c, l, ls in ((P, AD, "switching filter (adaptive)", "-"), (v["align_phi"], FX, "v2 estimator", "--"), (h["align_phi"], "#B8860B", "plain Bayes", ":")):
            m, e = [], []
            for r in R:
                k = ch + r
                ok = sel & (k >= 0) & (k < Z.shape[1])
                x = d[np.flatnonzero(ok), k[ok]]
                m.append(x.mean()), e.append(1.96 * x.std() / len(x) ** 0.5)
            m, e = np.array(m), np.array(e)
            ax[i].plot(R, m, color=c, ls=ls, lw=1.8, label=l)
            ax[i].fill_between(R, m - e, m + e, color=c, alpha=0.18, lw=0)
        ax[i].step(R, (R >= 0) == (i == 0), where="mid", color=RE, lw=1, label="true Z")
        ax[i].set_title(f"Opponent {name}", fontsize=9, loc="left")
        ax[i].set_xlabel("Planning epochs since the change")
        ax[i].set_ylim(-0.04, 1.04)
    ax[0].set_ylabel("Inferred $\\phi_t$")
    a, b = ax[0].get_legend_handles_labels()
    fig.legend(a, b, loc="lower center", ncol=4, fontsize=8)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.31, wspace=0.06)
    save(fig, AN, "fig_v3_change")


def fig_mechanism():
    """Exploratory cells: what predicts the advantage. Left: accuracy; right: how often phi changes the plan."""
    d = pd.read_csv(AN / "exploratory_all.csv")
    d = d[(d.estimator == "switch") & (d.environment == "CAN-Alloc") & d.beliefs.isin(["filter", "rules"])]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.75))
    for b, c, m, l in (("filter", FX, "s", "rough beliefs (v2 filter)"), ("rules", AD, "o", "beliefs from the public rules")):
        g = d[d.beliefs == b]
        for a, x, y in ((ax[0], g.brier_late, 100 * g.adv), (ax[1], 100 * g.plan_differs_K1_K2, 100 * g.adv), (ax[2], g.brier_late, 100 * g.plan_differs_K1_K2)):
            a.scatter(x, y, s=14, color=c, marker=m, alpha=0.8, lw=0, label=l)
    for a in ax[:2]:
        a.axhline(0, color=GR, lw=0.8)
        a.set_ylabel("Advantage of adaptive (%)")
    for a in (ax[0], ax[2]):
        a.axvline(0.25, color=GR, lw=0.8, ls=":")
        a.set_xlabel("Late error of $\\phi$ (Brier score;\n0.25 = always saying 0.5)")
    ax[1].set_xlabel("Epochs in which K=1 and\nK=2 choose different plans (%)")
    ax[2].set_ylabel("Plans differ (% of epochs)")
    for a, k in zip(ax, "abc"):
        a.set_title(k, fontsize=9, loc="left", fontweight="bold")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.91, bottom=0.36, wspace=0.42)
    save(fig, AN, "fig_v3_mechanism")


def fig_regret():
    """Loss of every fixed phi and of the adaptive method against the best fixed phi per opponent type (hindsight)."""
    p = pd.read_csv(AN / "confirm_populations.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9))
    for i, nm in enumerate(("native-B1", "native-B2")):
        g = p[(p.condition == nm) & (p.q.isin([0.0, 0.5, 1.0]))]
        for q, c, l in ((0.0, FX, "never responsive"), (0.5, HF, "half"), (1.0, "#B8860B", "always responsive")):
            x = [100 * g[(g.q == q) & (g.policy == f)].regret.iloc[0] for f in FIX]
            ax[i].plot(np.arange(11) / 10, x, color=c, lw=1.4, marker=".", ms=5, label=l)
            ax[i].axhline(100 * g[(g.q == q) & (g.policy == "adaptive")].regret.iloc[0], color=c, lw=1.2, ls="--")
        ax[i].set_title(("CAN-Alloc, 1 decoy", "CAN-Alloc, 2 decoys")[i], fontsize=9, loc="left")
    d = p[p.condition == "DECEPT-RL native"]
    for o, c in (("shortest", FX), ("random", "#5B8C3A"), ("stealthy", "#B8860B")):
        g = d[d.opponent == o].set_index("policy").loss
        b = max(g[f] for f in FIX)
        ax[2].plot(np.arange(11) / 10, [100 * (b - g[f]) / b for f in FIX], color=c, lw=1.4, marker=".", ms=5, label={"shortest": "shortest path", "random": "random walk", "stealthy": "avoids decoys"}[o])
        ax[2].axhline(100 * (b - g["adaptive"]) / b, color=c, lw=1.2, ls="--")
    ax[2].set_title("DECEPT-RL", fontsize=9, loc="left")
    for a in ax:
        a.set_xlabel("Fixed $\\phi$")
        a.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=1, title="dashed: adaptive", title_fontsize=7)
        a.set_ylim(bottom=min(-0.5, a.get_ylim()[0]))
    ax[0].set_ylabel("Regret (%)")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.5, wspace=0.25)
    save(fig, AN, "fig_v3_regret")


def fig_timing():
    """DECEPT-RL: the decisions that matter come before the evidence."""
    p = pd.read_csv(AN / "exploratory_decept_probe.csv")
    p = p[p.opponent == "stealthy"]
    n, M = p.seed.nunique(), 8
    g = p[p.move < M].groupby("move")
    stake = g.stake.sum() / p.stake.sum()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    x = np.arange(M)
    ax[0].bar(x, 100 * stake, color="#D9C48F", edgecolor="#8a6d1a", lw=0.6, label="share of what $\\phi$ is worth")
    ax[0].set_ylabel("Share of the value at stake (%)")
    ax[0].set_xlabel("Move of the attacker (decoy avoider)")
    b = ax[0].twinx()
    b.plot(x, g.phi_error.mean(), color=AD, marker="o", ms=4, lw=1.8, label="error of $\\phi_t$")
    b.set_ylim(0, 0.6)
    b.set_ylabel("|$\\phi_t$ - Z|")
    b.spines["right"].set_visible(True)
    h1, l1 = ax[0].get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    ax[0].legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    D = {}
    for line in open(EXP / "decept.jsonl", encoding="utf-8"):
        if '"native"' in line and '"explore"' in line:
            j = json.loads(line)
            if j["policy"].startswith("truth") or j["policy"] in ("switch", "phi=0.5", "phi=0.9"):
                D.setdefault((j["policy"], j["opp"]), {})[j["seed"]] = j["r"]["ret"]
    W = CFG["decept"]["tune_weights"]
    v = lambda q: sum(w * np.array([D[q, o][s] for s in sorted(D[q, o])]) for o, w in W.items())  # noqa: E731
    ref, ds = v("phi=0.9"), (0, 1, 2, 3, 5)
    m = [v(f"truth after {d}") - ref for d in ds]
    ax[1].errorbar(range(5), [100 * k.mean() / ref.mean() for k in m], [196 * k.std() / len(k) ** 0.5 / ref.mean() for k in m], color=RE, marker="D", ms=4, lw=1.4, capsize=2, label="told the true Z after this many moves")
    k = v("switch") - ref
    ax[1].axhline(100 * k.mean() / ref.mean(), color=AD, ls="--", lw=1.4, label="adaptive")
    ax[1].axhline(0, color=GR, lw=0.8)
    ax[1].set_xticks(range(5), ds)
    ax[1].set_xlabel("Moves before Z is revealed")
    ax[1].set_ylabel("Gain over tuned fixed $\\phi$ (%)")
    ax[1].legend(fontsize=8, loc="upper right")
    ax[1].set_ylim(top=ax[1].get_ylim()[1] * 1.5)
    fig.tight_layout()
    save(fig, AN, "fig_v3_timing")


def fig_regions():
    """Where depth helps, hurts or does nothing: gain of K = 2 over K = 1 by condition and population."""
    p = pd.read_csv(AN / "confirm_populations.csv")
    names = [n for n in CFG["alloc"]["conditions"] if cell(n)["sched"] == "stationary"]
    f = p.pivot_table(index="condition", columns=["policy", "q"], values="loss")
    M = np.array([[100 * (1 - f.loc[n, ("phi=1.0", q)] / f.loc[n, ("phi=0.0", q)]) for q in Q] for n in names])
    A = np.array([[100 * (1 - f.loc[n, ("adaptive", q)] / min(f.loc[n, ("phi=0.0", q)], f.loc[n, ("phi=1.0", q)])) for q in Q] for n in names])
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 0.27 * len(names) + 1.25), sharey=True)
    for a, X, t in ((ax[0], M, "K=2 against K=1"), (ax[1], A, "Adaptive against the better of the two")):
        im = a.imshow(X, cmap="PRGn_r", vmin=-40, vmax=40, aspect="auto")
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                a.text(j, i, f"{X[i, j]:+.0f}", ha="center", va="center", fontsize=7.5, color="white" if abs(X[i, j]) > 28 else "black")
        a.set_xticks(range(len(Q)), [f"{100 * q:.0f}" for q in Q])
        a.set_xlabel("Responsive opponents (%)")
        a.set_title(t, fontsize=9, loc="left")
    ax[0].set_yticks(range(len(names)), [NICE[n] for n in names], fontsize=8)
    fig.subplots_adjust(left=0.25, right=0.89, top=0.91, bottom=0.17, wspace=0.06)
    fig.colorbar(im, cax=fig.add_axes([0.905, 0.2, 0.016, 0.68]), label="Fewer expected breaches (%)")
    save(fig, AN, "fig_v3_regions")


def fig_overhead():
    m = pd.read_csv(AN / "confirm_mechanism.csv").set_index("condition")
    t = json.loads((AN / "confirm_time_ms.json").read_text())
    rows = [("CAN-Alloc, rough beliefs\n(per planning epoch)", m.loc["native-B2-filter", "ms_fixed"], m.loc["native-B2-filter", "ms_adaptive"]), ("CAN-Alloc, public rules\n(per planning epoch)", m.loc["native-B2", "ms_fixed"], m.loc["native-B2", "ms_adaptive"])]
    rows += [(f"{e}\n(per episode)", v["phi=0.5"], v["adaptive"]) for e, v in t.items() if "phi=0.5" in v]
    fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(rows) + 1.0))
    y = np.arange(len(rows))
    ax.scatter([r[1] for r in rows], y - 0.13, color=FX, marker="s", s=22, label="fixed $\\phi$")
    ax.scatter([r[2] for r in rows], y + 0.13, color=AD, marker="o", s=24, label="adaptive")
    ax.set_xscale("log")
    ax.set_yticks(y, [r[0] for r in rows], fontsize=7.5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel("Computing time (ms, simulator included for whole episodes)")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    save(fig, AN, "fig_v3_overhead")


def main():
    t = pd.read_csv(AN / "confirm_tests.csv")
    for f, a in ((fig_advantage, (t,)), (fig_population, ()), (fig_shift, (t,)), (fig_change, ()), (fig_mechanism, ()), (fig_regret, ()), (fig_timing, ()), (fig_regions, ()), (fig_overhead, ())):
        try:
            f(*a)
        except (KeyError, FileNotFoundError, IndexError, StopIteration, ValueError) as e:
            print(f.__name__, "not drawn:", type(e).__name__, e)
        plt.close("all")


if __name__ == "__main__":
    main()
