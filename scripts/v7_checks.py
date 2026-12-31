"""Answers to the verification items V1 to V10 of the supervisor's comments (31 December 2026). Nothing here changes an earlier result.

Replays of committed pilots are deterministic (same seeds, same code), so they give back the alerts, hits and plans that were not stored.
Output: results/v7/analysis/checks.json, checks_configs.csv, diagonal.csv
"""
import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dtom.adapt.alloc import Attackers, streams  # noqa: E402
from dtom.robust import deploy as D, game as G, predict as P  # noqa: E402

OUT = ROOT / "results/v7/analysis"
STD = {"one decoy": dict(source="rules", budget=1), "two decoys": dict(source="rules", budget=2)}
BASE = dict(horizon=60, sched="stationary", notice=0.5, scan=0.35, expl=0.60, drop=0.0, false=0.0, q=0.5)


def pilot(which):
    """(configuration, tuned fixed phi, first pilot seed) of the committed pilots."""
    if which == "v4":
        return [(c, c["fixed"], 9000) for c in D.configs("v4")]
    r = json.loads((ROOT / "results/v5/recommendations.json").read_text())["rows"]
    return [(c, c["fixed"], 120000) for c in r]


def replay(c, z, B, A, s0):
    """The attacker again under the executed plans B; every epoch in which A differs is also played with A from the same state.
    Returns per game the exact one-epoch gain of A, the gain credited from the attempts made under B, and noticing counts."""
    p = G.params(horizon=c["horizon"], notice=c["notice"], alert_scan=c["scan"], alert_exploit=c["expl"])
    E, T, W = len(B), p.horizon, p.epoch
    att, out, _, _, crit = streams(s0, E, T, p.n, p.n_critical)
    M = Attackers((E,), p)
    Z = np.zeros((E, T)) if z is None else z
    exact, cred = np.zeros(E), np.zeros(E)
    left = notice = attempts = later = 0
    ar = np.arange(E)
    for k in range(-(-T // W)):
        b, a = B[:, k], A[:, k]
        d = (a != b).any(1)
        C = copy.deepcopy(M) if d.any() else None
        lost_b, seen = np.zeros(E), np.zeros(E, bool)
        t0, t1 = k * W, min((k + 1) * W, T)
        for t in range(t0, t1):
            before = M.sus.copy()
            tgt, sc, ht, ac, ad = M.move(Z[:, t], b, crit, att[:, t], out[:, t], None)
            ex = ~sc & ac
            lost_b += np.where(ex, 1 - p.absorb * ad, 0.0)
            cred += np.where(ex & d, p.absorb * (a[ar, tgt].astype(float) - b[ar, tgt]), 0.0)
            r = Z[:, t] > 0
            attempts += (ex & r).sum()
            later += (ex & r & seen).sum()
            new = ht & (M.sus[ar, tgt] > before[ar, tgt] * p.suspicion_decay + 1e-12) & r
            notice += (new & (t < t1 - 1)).sum()
            seen |= new
        left += (seen & (Z[:, t0] > 0)).sum()
        if C is not None:
            lost_a = np.zeros(E)
            for t in range(t0, t1):
                _, sc, _, ac, ad = C.move(Z[:, t], a, crit, att[:, t], out[:, t], None)
                lost_a += np.where(~sc & ac, 1 - p.absorb * ad, 0.0)
            exact += np.where(d, lost_b - lost_a, 0.0)
    return exact, cred, dict(notice=int(notice), epochs=int((Z[:, ::W] > 0).sum()), noticed=int(left), attempts=int(attempts), later=int(later))


def one(a):
    from dtom.adapt.alloc import schedule
    which, c, fixed, s0, n = a
    R = P.play(c, fixed, s0, 3000 if which == "new" else n, shadow=dict(adaptive=P.ADAPT))         # the replication pilots are the first 300 games of blocks of 3,000
    R = [(q, dict(x={k: v[:n] for k, v in r["x"].items() if k != "feat"}, shadow=dict(adaptive=dict(dec=r["shadow"]["adaptive"]["dec"][:n])))) for q, r in R]
    o = dict(kappa=0.0, only_a=0.0, only_b=0.0, crit=0.0, exact=0.0, cred=0.0, open=0.0)
    cnt = dict(notice=0, epochs=0, noticed=0, attempts=0, later=0)
    num = den = 0.0
    for j, (w, r) in enumerate(R):
        x, A = r["x"], r["shadow"]["adaptive"]["dec"]
        B, y = x["dec"], x["true"] * x["crit"][:, None]
        o["crit"] += w * y.sum((1, 2)).mean()
        o["kappa"] += w * (y * B).sum((1, 2)).mean()
        o["only_a"] += w * (y * (A & ~B)).sum((1, 2)).mean()
        o["only_b"] += w * (y * (B & ~A)).sum((1, 2)).mean()
        T = c["horizon"]
        z = np.full((n, T), float(j)) if c["sched"] == "stationary" else schedule(c["sched"], s0, n, T, c["q"])
        e, cr, m = replay(c, z, B, A, s0)
        o["exact"] += w * e.mean()
        o["cred"] += w * cr.mean()
        o["open"] += w * (y * (1 - 0.9 * B)).sum((1, 2)).mean()
        for k in cnt:
            cnt[k] += m[k]
        v = x["credit"] * x["crit"][:, None]
        num += w * 0.9 * (v * (A.astype(float) - B)).sum((1, 2)).mean()
        den += w * (v * (1 - 0.9 * B)).sum((1, 2)).mean()
    t = o.pop("crit")
    return dict(set=which, id=c.get("id", -1), source=c["source"], budget=c["budget"], sched=c["sched"], raw=num / den, kappa=o["kappa"] / t, only_a=o["only_a"] / t, only_b=o["only_b"] / t, exact=o["exact"] / o["open"], cred=o["cred"] / o["open"], **cnt)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    J = [(w, c, f, s, 300) for w in ("v4", "new") for c, f, s in pilot(w)]
    J += [("standard " + k, {**BASE, **v}, None, 9000, 1000) for k, v in STD.items()]
    tuned = {}
    for k, v in STD.items():
        c = {**BASE, **v}
        L = {x: float(P.mean_loss(P.play(c, x, 8000, 500)).mean()) for x in P.GRID}
        tuned["standard " + k] = min(L, key=L.get)
    J = [(w, c, tuned.get(w, f), s, n) for w, c, f, s, n in J]
    with ProcessPoolExecutor(2) as ex:
        t = pd.DataFrame(list(ex.map(one, J)))
    t.to_csv(OUT / "checks_configs.csv", index=False)
    # replay reproduces the committed pilots
    q4 = np.array([c["shadow"] for c in D.configs("v4")])
    r5 = np.array([r["predicted"] for r in json.loads((ROOT / "results/v5/recommendations.json").read_text())["rows"]]) / D.SCALE
    print("replay equals committed pilots:", np.abs(t[t.set == "v4"].raw - q4).max(), np.abs(t[t.set == "new"].raw - r5).max())
    print(t.groupby("set")[["kappa", "only_a", "only_b", "exact", "cred"]].describe().T.round(3).to_string())
    for k, g in t.groupby("set"):
        print(k, "share of responsive epochs with a decoy noticed", round(g.noticed.sum() / g.epochs.sum(), 4), "| notice with steps left", round(g.notice.sum() / g.epochs.sum(), 4), "| critical attempts later in the same epoch", round(g.later.sum() / g.attempts.sum(), 4),
              "| one-epoch gain: mean abs exact - credited", round((g.exact - g.cred).abs().mean(), 5), "max", round((g.exact - g.cred).abs().max(), 5), "corr", round(np.corrcoef(g.exact, g.cred)[0, 1], 4) if len(g) > 2 else "")
    # V9: the diagonal and the prespecified shifts of the shift figure
    g = pd.read_csv(ROOT / "results/v3/analysis/confirm_tests.csv")
    s = g[g.family.isin(["Shift", "Shift grid"])]
    s[s.qt == s.qd].to_csv(OUT / "diagonal.csv", index=False)
    print(s[s.qt == s.qd].to_string()), print(s[s.family == "Shift"].to_string())


if __name__ == "__main__":
    main()
