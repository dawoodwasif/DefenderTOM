"""Statistics, tables and figures for phi_t (all environments) and for the external environments. Reads result files only."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon

from ..report import save, tex_table
from ..stats import boot_ci, holm
from .common import ROOT, ext_hash

NAMES = {"gte": "GT-Engage", "decept": "DECEPT-RL", "yt": "YAWNING TITAN"}
LABEL = {"native": "Published policy (sees true belief)", "native_est": "Published policy, our estimate", "random": "Random", "constant": "Best single action",
         "none": "No defence", "degree": "Degree-greedy (published)", "ppo": "PPO, shortest (published)", "ppo_mix": "PPO, mixture (published)",
         "ppo_hard": "PPO, hard mixture (published)", "react": "Restore, else decoy entry", "ppo_s1": "PPO (published set-up)", "ppo_all": "PPO (published set-up)",
         "k0": "No opponent model, K=0", "k1": "Fixed K=1", "k2": "Fixed K=2", "kH": "Fixed phi = 0.5", "kA": "Adaptive DefenderToM",
         "direct": "Direct LLM", "llm1": "LLM, K=1", "llm2": "LLM, K=2", "llmA": "Adaptive LLM DefenderToM"}
OPP = {"low": "Low risk appetite", "medium": "Medium", "high": "High", "shortest": "Shortest path", "random": "Random walk", "stealthy": "Avoids decoys", "all": "All types"}
TRUTH = {"L0": 0, "L1": 0, "L2": 1, "official": 0, "repaired": 1, "avoider": 1, "shortest": 0, "random": 0, "stealthy": 1}
COL = {"kA": "#A23B72", "k1": "#1F6F8B", "k2": "#B8860B", "kH": "#777777"}


def read(env, llm=False):
    f, ph, out = ROOT / "results" / "v2" / f"ext_{env}{'_llm' if llm else ''}.jsonl", ext_hash(env, llm), {}
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r["protocol"] == ph and r["model"] != "MOCK":
                out[r["exp"], r["attacker"], r["method"], r["model"], r["seed"]] = r
    return list(out.values())


def frame(rs):
    d = pd.DataFrame([dict({k: r[k] for k in ("exp", "env", "attacker", "method", "model", "seed", "wall")}, **r["result"]) for r in rs])
    if len(d) and (d.env == "yt").all():        # three training seeds of the same baseline: average them per game
        p = d[d.method.str.startswith("ppo_s")]
        num = [c for c in d.columns if c not in ("exp", "env", "attacker", "method", "model", "seed")]
        p = p.groupby(["exp", "env", "attacker", "model", "seed"], as_index=False)[num].mean().assign(method="ppo_all")
        d = pd.concat([d[~d.method.str.startswith("ppo_s")], p], ignore_index=True)
    return d


def compare(d, col, higher, nboot):
    rows = []
    d = d[d.exp == "E-out"]
    for (at, mdl), g in d.groupby(["attacker", "model"]):
        ref = "kA" if mdl == "none" else "llmA"
        if ref not in set(g.method) or (mdl == "none" and at == "all"):
            continue
        x = g[g.method == ref].set_index("seed")[col]
        for m in [m for m in g.method.unique() if m != ref]:
            y = g[g.method == m].set_index("seed")[col]
            s = x.index.intersection(y.index)
            e = (x.loc[s] - y.loc[s]).to_numpy(float)
            lo, hi = boot_ci(e, nboot)
            rows.append(dict(attacker=at, model=mdl, a=ref, b=m, n=len(s), mean_a=x.loc[s].mean(), mean_b=y.loc[s].mean(), diff=e.mean(), lo=lo, hi=hi,
                             p=1.0 if np.allclose(e, 0) else float(wilcoxon(e).pvalue), a_better=(e.mean() > 0) == higher and not np.allclose(e, 0)))
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = holm(t.p.to_numpy())
        t["significant"] = (t.p_holm < 0.05) & ((t.lo > 0) | (t.hi < 0))
    return t


# ---------------------------------------------------------------- phi
def phi_rows(core, ext):
    """One row per episode and phi source: environment, opponent, truth, first/last/mean phi."""
    out = []
    for r in core:
        if r["exp"] not in ("A1", "C4", "C4L", "C1", "C1R", "A6") or r["noise"] != [0.0, 0.0] and r["noise"] != [0, 0]:
            continue
        for src, x in r.get("phi", {}).items():
            out.append(dict(env="CAN-Alloc" if r["env"] == "alloc" else "CAGE-4", exp=r["exp"], attacker=r["attacker"], source=src,
                            model=r["model"] if "llm" in src or "stated" in src else "none", seed=r["seed"], truth=TRUTH[r["attacker"]], last=x[-1],
                            mean=float(np.mean(x)), traj=x))
    for r in ext:
        if r["exp"] == "E-watch":
            w = r["watch"]
            if w["phi"]:
                out.append(dict(env="GT-Engage", exp="E-watch", attacker="suspicion matters" if max(w["sens"]) else "suspicion idle", source="kA" if r["model"] == "none" else "llmA",
                                model=r["model"], seed=r["seed"], truth=int(max(w["sens"])), last=w["phi"][-1], mean=float(np.mean(w["phi"])), traj=w["phi"]))
        elif r["phi"].get("kA"):
            x = r["phi"]["kA"]
            out.append(dict(env=NAMES[r["env"]], exp="E-out", attacker=r["attacker"], source="kA", model="none", seed=r["seed"],
                            truth=TRUTH.get(r["attacker"], 0), last=x[-1], mean=float(np.mean(x)), traj=x))
    return pd.DataFrame(out)


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()[:len(pos)]
    return (r.sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def phi_table(p):
    rows = []
    for (env, exp, src, mdl), g in p.groupby(["env", "exp", "source", "model"]):
        for at, h in g.groupby("attacker"):
            lo, hi = boot_ci(h["last"], 2000)
            rows.append(dict(env=env, exp=exp, source=src, model=mdl, attacker=at, truth=int(h.truth.iloc[0]), n=len(h), phi_final=h["last"].mean(), lo=lo, hi=hi,
                             brier=((h["last"] - h.truth) ** 2).mean(), right_side=np.where(np.isclose(h["last"], 0.5, atol=1e-3), 0.5, (h["last"] > 0.5) == (h.truth == 1)).mean(),
                             auc_vs_other=auc(g[g.truth == 1]["last"], g[g.truth == 0]["last"])))
    return pd.DataFrame(rows)


def gte_beliefs(rs):
    """Accuracy of the attacker's belief p and of its next action, on games played by the released defender."""
    rows = []
    rs = [r for r in rs if r["exp"] == "E-watch"]
    if not rs:
        return pd.DataFrame()
    for mdl, g in pd.DataFrame([dict(model=r["model"], w=r["watch"]) for r in rs]).groupby("model"):
        p, h = (np.concatenate([w[k] for w in g.w]) for k in ("p", "p_hat"))
        e = np.array([np.mean(np.abs(np.array(w["p"]) - w["p_hat"])) for w in g.w if w["p"]])
        c = np.array([np.mean(np.abs(np.array(w["p"]) - 0.5)) for w in g.w if w["p"]])
        lo, hi = boot_ci(e - c, 5000)
        rows.append(dict(model=mdl, quantity="attacker belief p", source="estimate", games=len(e), mae=e.mean(), mae_constant=c.mean(), diff=(e - c).mean(), lo=lo, hi=hi,
                         corr=np.corrcoef(p, h)[0, 1]))
        keys = list(g.w.iloc[0]["ll"])
        L = {k: np.array([np.mean(w["ll"][k]) if w["ll"][k] else np.nan for w in g.w]) for k in keys}
        for k in keys:
            x = L[k] - L[keys[0]]
            x = x[~np.isnan(x)]
            lo, hi = boot_ci(x, 5000)
            rows.append(dict(model=mdl, quantity="next attacker action", source=k, games=len(x), logloss=np.nanmean(L[k]), diff=x.mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)


def regret(core_df, ext_frames, cfg):
    """How much each opponent model loses to the better fixed depth, per opponent, and at worst (descriptive, not in the test plan).

    regret(m, opponent) = max over fixed K of the mean outcome minus the mean outcome of m; negative means better than both."""
    cells = []
    for exp, env, f, col, sign in (("A1", "CAN-Alloc, B=1", {}, "breach", -1), ("A3", "CAN-Alloc, B=2", {"budget": 2}, "breach", -1), ("C1", "CAGE-4", {}, "reward", 1)):
        d = core_df[(core_df.exp.isin([exp, "C1R"]) if exp == "C1" else core_df.exp == exp) & (core_df.model == "none")]
        for k, v in f.items():
            d = d[d[k] == v]
        cells.append((env, d, col, sign, dict(k1="filter1", k2="filter2", kH="filterH", kA="filterA")))
    for e, d in ext_frames.items():
        o = cfg["external"][e]
        cells.append((NAMES[e], d[(d.exp == "E-out") & (d.model == "none") & (d.attacker != "all")], o["column"], 1, {k: k for k in ("k1", "k2", "kH", "kA")}))
    rows = []
    for env, d, col, sign, names in cells:
        for at, g in d.groupby("attacker"):
            m = {k: sign * g[g.method == n][col].astype(float).mean() for k, n in names.items()}
            best = max(m["k1"], m["k2"])
            rows.append(dict(env=env, opponent=at, better_fixed="K=1" if m["k1"] >= m["k2"] else "K=2", **{k: best - x for k, x in m.items()}))
    t = pd.DataFrame(rows)
    w = t.groupby("env", sort=False)[["k1", "k2", "kH", "kA"]].max().reset_index().assign(opponent="WORST CASE", better_fixed="")
    return pd.concat([t, w], ignore_index=True)


# ---------------------------------------------------------------- figures
def fig_phi(p, d):
    """Inferred phi over time. Solid: opponents that act on suspicion; dashed: those that do not."""
    pick = [("CAN-Alloc", "A1", "filterA"), ("CAGE-4", "C4", "filterA"), ("GT-Engage", "E-watch", "kA"), ("DECEPT-RL", "E-out", "kA"), ("YAWNING TITAN", "E-out", "kA")]
    nice = {"L0": "L0 random", "L1": "L1 value only", "L2": "L2 suspects", "official": "official", "avoider": "avoider", "shortest": "shortest path", "random": "random walk",
            "stealthy": "avoids decoys", "suspicion matters": "matters", "suspicion idle": "idle"}
    fig, ax = plt.subplots(1, 5, figsize=(7.2, 2.5), sharey=True)
    for i, (env, exp, src) in enumerate(pick):
        g = p[(p.env == env) & (p.exp == exp) & (p.source == src)]
        if env == "YAWNING TITAN":
            g = g.assign(attacker=np.where(g.attacker.str.endswith("Red_Blue"), "red first", "blue first"))
        ax[i].axhline(0.5, color="#aaaaaa", lw=0.7, ls=":")
        n0 = 0
        for at, h in sorted(g.groupby("attacker"), key=lambda z: -z[1].truth.iloc[0]):
            T = max(len(x) for x in h.traj)
            M = np.array([list(x) + [x[-1]] * (T - len(x)) for x in h.traj])      # an episode that has ended keeps its last value
            t, act = h.truth.iloc[0], h.truth.iloc[0] == 1
            c = "#A23B72" if act else ("#1F6F8B" if n0 == 0 else "#5B8C3A")
            ls = "-" if act else ("--" if n0 == 0 else ":")
            n0 += not act
            m = M.mean(0)
            se = 1.96 * M.std(0) / np.sqrt(len(M))
            ax[i].plot(range(1, T + 1), m, color=c, ls=ls, lw=1.5, label=nice.get(at, at) + f" ({t})")
            ax[i].fill_between(range(1, T + 1), m - se, m + se, color=c, alpha=0.2, lw=0)
        ax[i].set_title(env, fontsize=9, loc="left")
        ax[i].set_xlabel("Decision")
        ax[i].set_ylim(-0.03, 1.03)
        ax[i].legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=7, handlelength=2.2, title="Opponent ($\\phi^*$)", title_fontsize=7)
    ax[0].set_ylabel("Inferred $\\phi_t$")
    fig.subplots_adjust(wspace=0.12, bottom=0.45, left=0.07, right=0.99, top=0.9)
    save(fig, d, "fig_phi")
    return True


def fig_external(cmp_, d):
    """Adaptive minus fixed opponent models, native outcome."""
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.75))
    for i, env in enumerate(("gte", "decept", "yt")):
        t = cmp_.get(env)
        if t is None or not len(t):
            continue
        t = t[t.model == "none"]
        ats = [a for a in list(OPP) + sorted(set(t.attacker)) if a in set(t.attacker)]
        ats = list(dict.fromkeys(ats))
        ax[i].axvline(0, color="#999999", lw=0.8)
        for y, a in enumerate(ats):
            for j, (m, mk) in enumerate((("k1", "o"), ("kH", "D"), ("k2", "s"))):
                r = t[(t.attacker == a) & (t.b == m)].iloc[0]
                yy = y + 0.22 * (j - 1)
                ax[i].plot([r.lo, r.hi], [yy, yy], color=COL[m], lw=1.4)
                ax[i].plot(r["diff"], yy, mk, color=COL[m], ms=4, label={"k1": "vs fixed K=1", "kH": "vs fixed $\\phi$ = 0.5", "k2": "vs fixed K=2"}[m] if y == 0 else None)
        ax[i].set_yticks(range(len(ats)), [OPP.get(a, a.replace("_", " ").replace("linear", "line ").replace("diamond", "diamond ").replace("Blue Red", "\nblue first").replace("Red Blue", "\nred first")) for a in ats], fontsize=7.5)
        ax[i].set_ylim(len(ats) - 0.5, -0.5)
        ax[i].set_title(NAMES[env], fontsize=9, loc="left")
        ax[i].set_xlabel({"gte": "Payoff difference", "decept": "Return difference", "yt": "Score difference"}[env])
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.02), title="Adaptive DefenderToM (right of 0: adaptive is better)", title_fontsize=8)
    fig.subplots_adjust(bottom=0.36, left=0.13, right=0.99, top=0.9)
    save(fig, d, "fig_external")
    return True


def outcome_table(d, env, cols, order):
    d = d[(d.exp == "E-out") & (d.model == "none")]
    ats = [a for a in dict.fromkeys(list(OPP) + sorted(d.attacker.unique())) if a in set(d.attacker) and a != "all"]
    rows = []
    for m in order:
        g = d[d.method == m]
        if g.empty:
            continue
        r = [LABEL[m].replace("phi", "$\\phi$")]
        for a in ats:
            for c, k in cols:
                x = g[g.attacker == a][c].astype(float)
                r.append(f"{x.mean():.{k}f}" + (f" $\\pm$ {1.96 * x.std(ddof=1) / np.sqrt(len(x)):.{k}f}" if c == cols[0][0] else ""))
        rows.append(r)
    nm = {"detected": "Det.", "gt": "Score", "ret": "Return", "U_D": "Payoff"}
    head = ["Method"] + [f"{OPP.get(a, a.replace('_', ' '))}: {nm[c]}" if len(cols) > 1 else OPP.get(a, a.replace("_", " ")) for a in ats for c, _ in cols]
    n = int(d.groupby(["attacker", "method"]).seed.nunique().min())
    return tex_table(rows, head, "l" + "r" * (len(head) - 1), f"{NAMES[env]}, native outcome. Mean $\\pm$ 95\\% half-width, $n={n}$ games per cell.", f"tab:{env}")


def run(core, out, say=print, core_df=None):
    cfg = yaml.safe_load((ROOT / "configs" / "analysis.yaml").read_text(encoding="utf-8"))
    out = Path(out)
    cmp_, ext, frames = {}, [], {}
    orders = {"gte": ["native", "native_est", "random", "constant", "k0", "k1", "k2", "kH", "kA"], "decept": ["none", "random", "degree", "ppo", "ppo_mix", "ppo_hard", "k0", "k1", "k2", "kH", "kA"],
              "yt": ["none", "random", "react", "ppo_all", "k0", "k1", "k2", "kH", "kA"]}
    cols = {"gte": [("U_D", 3)], "decept": [("ret", 2), ("detected", 2)], "yt": [("gt", 1)]}
    for env, o in cfg["external"].items():
        rs = read(env) + (read(env, True) if env == "gte" else [])
        if not rs:
            say(f"no results for {NAMES[env]}")
            continue
        ext += rs
        d = frames[env] = frame(rs)
        d.to_csv(out / f"ext_{env}_episodes.csv", index=False)
        num = [c for c in d.columns if c not in ("exp", "env", "attacker", "method", "model", "seed")]
        d.groupby(["exp", "attacker", "method", "model"])[num].mean().join(d.groupby(["exp", "attacker", "method", "model"]).size().rename("n")).to_csv(out / f"ext_{env}_means.csv")
        cmp_[env] = compare(d, o["column"], o["better"] == "higher", cfg["bootstrap"])
        cmp_[env].to_csv(out / f"ext_{env}_comparisons.csv", index=False)
        (out / f"tab_{env}.tex").write_text(outcome_table(d, env, cols[env], orders[env]), encoding="utf-8")
        if env == "gte":
            gte_beliefs(rs).to_csv(out / "ext_gte_beliefs.csv", index=False)
    p = phi_rows(core, ext)
    if len(p):
        t = phi_table(p)
        t.to_csv(out / "phi.csv", index=False)
        q = t[(t.source.isin(["filterA", "kA"])) & t.exp.isin(["A1", "C4", "C1R", "E-watch", "E-out"])]
        rows = [[r.env, r.attacker.replace("_", " "), str(r.truth), str(r.n), f"{r.phi_final:.2f} [{r.lo:.2f}, {r.hi:.2f}]", f"{r.brier:.3f}", "--" if np.isnan(r.auc_vs_other) else f"{r.auc_vs_other:.2f}"] for r in q.itertuples()]
        (out / "tab_phi.tex").write_text(tex_table(rows, ["Environment", "Opponent", "$\\phi^*$", "$n$", "Final $\\phi_t$", "Brier", "AUC"], "llrrrrr",
                                                   "Can $\\phi$ be inferred? Bayesian estimate at the end of the episode. A constant 0.5 has Brier score 0.250. AUC: opponents that act on suspicion against those that do not.", "tab:phi"), encoding="utf-8")
        fig_phi(p, out)
    if core_df is not None:
        regret(core_df, frames, cfg).to_csv(out / "regret.csv", index=False)
    if cmp_:
        fig_external(cmp_, out)
    return cmp_
