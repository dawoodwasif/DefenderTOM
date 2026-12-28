"""Figures (PDF and PNG) and LaTeX tables, written from result files only."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .methods import SPECS  # noqa: E402
from .stats import boot_ci  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.7, "pdf.fonttype": 42, "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})
GROUP = {"nodecoy": "#777777", "random": "#777777", "heuristic": "#B8860B", "eu0": "#B8860B", "filter1": "#1F6F8B", "filter2": "#1F6F8B",
         "filterhyb": "#1F6F8B", "filterH": "#1F6F8B", "filterA": "#C0392B", "filterhybA": "#C0392B", "llmA": "#C0392B", "hybridA": "#C0392B", "direct": "#A23B72", "llm1": "#A23B72", "llm2": "#A23B72", "hybrid": "#A23B72",
         "oracle0": "#222222", "oracle1": "#222222", "oracle2": "#222222"}
ATT = {"L0": "L0: random", "L1": "L1: value belief", "L2": "L2: suspects decoys", "official": "Official", "repaired": "Official, lookup repaired",
       "avoider": "Decoy avoider"}
MODEL = {"primary": "", "second": " [2nd model]", "third": " [3rd model]", "none": ""}


def save(fig, d, name):
    fig.savefig(Path(d) / f"{name}.pdf")
    fig.savefig(Path(d) / f"{name}.png", dpi=200)
    plt.close(fig)


def label(m, mdl="none"):
    return SPECS[m].label + MODEL.get(mdl, "")


def forest(df, env, exp, col, xlabel, d, name):
    """Mean and 95% CI per method, one panel per attacker. All methods on their common seeds."""
    g = df[(df.exp == exp) & (df.env == env)]
    if g.empty:
        return False
    atts = [a for a in ATT if a in set(g.attacker)]
    keys = [(m, x) for m in SPECS for x in ("none", "primary", "second", "third") if len(g[(g.method == m) & (g.model == x)])]
    fig, ax = plt.subplots(1, len(atts), figsize=(2.3 * len(atts) + 1.6, 0.21 * len(keys) + 0.9), sharey=True, squeeze=False)
    for i, a in enumerate(atts):
        h = g[g.attacker == a]
        for y, (m, x) in enumerate(keys):
            v = h[(h.method == m) & (h.model == x)][col].astype(float)
            if len(v) < 2:
                continue
            lo, hi = boot_ci(v)
            ax[0, i].plot([lo, hi], [y, y], color=GROUP[m], lw=1.6, solid_capstyle="round")
            ax[0, i].plot(v.mean(), y, "o" if SPECS[m].deployable else "D", ms=4.2, color=GROUP[m],
                          mfc=GROUP[m] if SPECS[m].deployable else "white")
        ax[0, i].set_title(ATT[a], fontsize=8.5)
        ax[0, i].set_xlabel(xlabel)
        ax[0, i].grid(axis="x", lw=0.3, color="#cccccc")
    ax[0, 0].set_yticks(range(len(keys)), [f"{label(m, x)}, n={len(g[(g.method == m) & (g.model == x) & (g.attacker == atts[0])])}" for m, x in keys])
    ax[0, 0].invert_yaxis()
    save(fig, d, name)
    return True


def lines(df, x, xs, col, methods, xlabel, ylabel, d, name, panels):
    """panels: list of (title, sub-frame)."""
    fig, ax = plt.subplots(1, len(panels), figsize=(2.5 * len(panels) + 0.4, 2.3), squeeze=False)
    mk = ["o", "s", "^", "v", "D", "P", "X", "*"]
    for i, (t, g) in enumerate(panels):
        for j, m in enumerate(methods):
            pts = []
            for k, q in enumerate(xs):
                v = g[(g.method == m) & (g[x] == q)][col].astype(float)
                if len(v) > 1:
                    pts.append((k + 0.04 * (j - len(methods) / 2), v.mean(), *boot_ci(v)))
            if pts:
                p = np.array(pts)
                ax[0, i].errorbar(p[:, 0], p[:, 1], [p[:, 1] - p[:, 2], p[:, 3] - p[:, 1]], marker=mk[j], ms=4, lw=1, elinewidth=0.8,
                                  color=GROUP[m], ls="-" if j % 2 == 0 else "--", label=label(m))
        ax[0, i].set_title(t, fontsize=8.5)
        ax[0, i].set_xticks(range(len(xs)), [str(q) for q in xs])
        ax[0, i].set_xlabel(xlabel)
    ax[0, 0].set_ylabel(ylabel)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=7.5)
    fig.tight_layout()
    save(fig, d, name)


def response_gain(df, methods, d, name):
    """Paired change in the CAGE-4 score against the same playbook without decoys. Each column has its own scale."""
    atts, resp = ["official", "avoider"], [("none", "No response"), ("alert", "Alert-driven response"), ("full", "Response and sweeps")]
    fig, ax = plt.subplots(2, 3, figsize=(7.4, 2.9), sharey=True)
    for i, a in enumerate(atts):
        for j, (r, t) in enumerate(resp):
            g = df[(df.attacker == a) & (df.response == r)]
            base = g[g.method == "nodecoy"].set_index("seed").reward
            for y, m in enumerate(methods):
                x = (g[g.method == m].set_index("seed").reward - base).dropna()
                if len(x) > 1:
                    lo, hi = boot_ci(x)
                    ax[i, j].plot([lo, hi], [y, y], color=GROUP[m], lw=1.6)
                    ax[i, j].plot(x.mean(), y, "o" if SPECS[m].deployable else "D", ms=4.2, color=GROUP[m], mfc=GROUP[m] if SPECS[m].deployable else "white")
            ax[i, j].axvline(0, color="#999999", lw=0.7, ls=":")
            if i == 0:
                ax[i, j].set_title(t, fontsize=8.5)
            else:
                ax[i, j].set_xlabel("Score gained by decoys")
        ax[i, 0].set_yticks(range(len(methods)), [label(m) for m in methods])
        ax[i, 0].set_ylim(len(methods) - 0.5, -0.5)
        ax[i, 2].annotate(ATT[a], (1.04, 0.5), xycoords="axes fraction", rotation=270, va="center", fontsize=8.5)
    fig.tight_layout()
    save(fig, d, name)


def reliability(records, d, name):
    """Observed frequency against stated probability, shared histories (E4)."""
    acc = {}
    for r in records:
        if r["exp"] not in ("C4", "C4L"):
            continue
        for k, s in r["belief"].items():
            est, q = k.split("/")
            key = (q, est, r["model"] if SPECS[est].uses_llm else "none")
            if r["exp"] == "C4L" and not SPECS[est].uses_llm:
                continue
            acc[key] = acc.get(key, np.zeros((10, 3))) + np.array(s["bins"])
    if not acc:
        return False
    qs = [("interest", "Attack within the next epoch"), ("mapped", "Attacker has mapped the host"), ("aware", "Attacker suspects a decoy")]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
    mk = {"filter1": "o", "filter2": "s", "filterA": "s", "llm2": "^", "llmA": "^"}
    for i, (q, t) in enumerate(qs):
        ax[i].plot([0, 1], [0, 1], color="#999999", lw=0.7, ls=":")
        for (qq, est, mdl), b in sorted(acc.items()):
            if qq != q or est == "filterA" and q != "interest" and ("filter2", "none") in {(e, m) for _, e, m in acc} or (est == "filter1" and q != "interest"):
                continue
            m = b[:, 0] >= 50
            ax[i].plot(b[m, 1] / b[m, 0], b[m, 2] / b[m, 0], marker=mk[est], ms=4, lw=1, color=GROUP[est],
                       ls={"none": "-", "primary": "-", "second": "--", "third": ":"}[mdl], label=label(est, mdl))
        ax[i].set(title=t, xlabel="Stated probability", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
        ax[i].title.set_fontsize(8.5)
    ax[0].set_ylabel("Observed frequency")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=7.5)
    fig.tight_layout()
    save(fig, d, name)
    return True


# ---------------------------------------------------------------- LaTeX
def _f(x, k=3):
    return "--" if pd.isna(x) else f"{x:.{k}f}"


def _p(x):
    return "$<$0.001" if x < 0.001 else f"{x:.3f}"


def tex_table(rows, head, align, caption, lab, note=""):
    body = " \\\\\n".join(" & ".join(r) for r in rows)
    return ("\\begin{table}[t]\n\\centering\\small\n\\caption{" + caption + "}\\label{" + lab + "}\n\\setlength{\\tabcolsep}{4pt}\n"
            "\\begin{tabular}{" + align + "}\n\\toprule\n" + " & ".join(head) + " \\\\\n\\midrule\n" + body + " \\\\\n\\bottomrule\n\\end{tabular}\n"
            + (note + "\n" if note else "") + "\\end{table}\n")


def main_table(df, env, exp, cols, caption, lab):
    g = df[(df.exp == exp) & (df.env == env)]
    if g.empty:
        return None
    atts = [a for a in ATT if a in set(g.attacker)]
    rows = []
    for m in SPECS:
        for x in ("none", "primary"):
            h = g[(g.method == m) & (g.model == x)]
            if h.empty:
                continue
            r = [label(m).replace("%", "\\%"), str(h.groupby("attacker").seed.nunique().min())]
            for a in atts:
                for c, k in cols:
                    v = h[h.attacker == a][c].astype(float)
                    r.append(f"{v.mean():.{k}f}" + (f" $\\pm$ {1.96 * v.std(ddof=1) / np.sqrt(len(v)):.{k}f}" if c == cols[0][0] else ""))
            rows.append(r)
    names = {"breach": "Breach prob.", "reward": "Score", "op_root": "OT root", "decoy_hits": "Decoy hits", "exploit_success": "Exploits won",
             "absorbed": "Absorbed", "crit_covered": "Crit.\\ covered"}
    head = ["Method", "$n$"] + [f"{a}: {names.get(c, c)}" for a in atts for c, _ in cols]
    return tex_table(rows, head, "lr" + "r" * (len(head) - 2), caption, lab)


def comparison_table(t, fams, caption, lab):
    t = t[t.family.isin(fams)]
    if t.empty:
        return None
    rows = [[f"{label(r.a, r.model)} vs.\\ {label(r.b)}", r.exp, r.attacker, str(r.n), _f(r["diff"]), f"[{_f(r.lo)}, {_f(r.hi)}]", _p(r.p_holm), _f(r.dz, 2)]
            for _, r in t.iterrows()]
    return tex_table(rows, ["Comparison", "Exp.", "Attacker", "$n$", "Diff.", "95\\% CI", "$p_{\\mathrm{Holm}}$", "$d_z$"], "lllrrrrr", caption, lab)


def belief_table(b, caption, lab):
    if b.empty:
        return None
    rows = [[label(r.estimator, r.model), r.exp, r.attacker, r.quantity, _f(r.base_rate), f"{_f(r.brier)} [{_f(r.brier_lo)}, {_f(r.brier_hi)}]", _f(r.skill, 2),
             _f(r.ece), _f(r.auc, 2)] for _, r in b.iterrows()]
    return tex_table(rows, ["Estimator", "Exp.", "Attacker", "Quantity", "Base rate", "Brier", "Skill", "ECE", "AUC"], "llllrrrrr", caption, lab)
