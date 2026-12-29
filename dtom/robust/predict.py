"""E3: predict from a pilot whether adapting will help, before the adaptive method is ever deployed.

Pilot ("shadow mode"): the tuned FIXED policy plays. The adaptive method watches the same alerts and writes down the plan it
would have chosen. Afterwards each epoch is scored: how many exploit attempts did both plans cover?
    kappa     share of epochs in which the plans differ. This is the probability that the evidence crossed a decision boundary (Theorem 4)
    shadow    relative loss avoided if the shadow plans had been used, epoch by epoch, from the exploit attempts the defender's own sensors
              showed (corrected for the sensors' public miss and false alarm rates). Needs neither the opponent's kind nor any simulator state
    model     the same quantity from the defender's own U_1, U_2 and the pilot opponents' known kind (Theorem 5 evaluated on data)
    promised  the value the defender's model and its own phi promise, with nothing checked against data
    osc       decision sensitivity: loss at stake between the K = 1 and K = 2 plans, relative
    brier     error of phi; timing: share of the loss that falls after phi is within 0.25 of the truth
The one-epoch value is exact (Theorem 1 to 5). Its sum over the epochs of an episode ignores that other plans create other histories;
Theorem 9 bounds that error, and `scale` corrects its average. scale is fitted on development configurations only.
"""
import json

import numpy as np

from ..adapt.alloc import schedule
from . import game as G

GRID = [round(0.1 * i, 1) for i in range(11)]
ADAPT = dict(kind="switch", prior=0.5, hazard=0.02)


def draw_config(i, seed):
    """Configuration i of a block. Ranges span the v3 cells; no value is chosen by hand."""
    r = np.random.default_rng([seed, i])
    c = dict(id=i, source=str(r.choice(["filter", "rules", "learned"])), budget=int(r.integers(1, 3)), horizon=int(r.choice([30, 60, 120, 240])), sched=str(r.choice(["stationary", "stationary", "stationary", "one", "random"])),
             notice=round(float(r.uniform(0.1, 1)), 2), scan=round(float(r.uniform(0.2, 0.9)), 2), expl=round(float(r.uniform(0.4, 0.95)), 2),
             drop=round(float(r.choice([0, 0, r.uniform(0.1, 0.7)])), 2), q=float(r.choice([0.25, 0.5, 0.75])))
    c["false"] = round(c["drop"] / 12, 3)
    return c


def play(c, phi, s0, n, **kw):
    """[(weight, result)]: both opponent kinds weighted by the population, or the schedule."""
    p = G.params(horizon=c["horizon"], notice=c["notice"], alert_scan=c["scan"], alert_exploit=c["expl"])
    Z = [(1 - c["q"], np.zeros((n, p.horizon))), (c["q"], np.ones((n, p.horizon)))] if c["sched"] == "stationary" else [(1.0, schedule(c["sched"], s0, n, p.horizon, c["q"]))]
    src = None if phi in ("heuristic", "none") else c["source"]
    return [(w, G.run(phi, src, s0, n, z, c["budget"], (c["drop"], c["false"]), p, **kw)) for w, z in Z]


def mean_loss(R):
    return sum(w * r["loss"] for w, r in R)


def diagnose(R, absorb=0.9, name="adaptive"):
    """Diagnostic quantities from pilot results that contain a shadow record."""
    num = {k: 0.0 for k in ("shadow", "model", "promised", "osc", "kappa", "brier", "late")}
    den = {k: 0.0 for k in num}
    per = []
    for w, r in R:
        x, v, crit = r["x"], r["shadow"][name], r["x"]["crit"][:, None]
        A, B, z = v["dec"], x["dec"], r["trace"]["z"][..., None]
        f = v["phi"][..., None]
        def rel(y, k, w=w, A=A, B=B, crit=crit):
            y = y * crit
            a, b = absorb * (y * (A.astype(float) - B)).sum(2), (y * (1 - absorb * B)).sum(2)
            num[k] += w * a.mean(0).sum()
            den[k] += w * b.mean(0).sum()
            return a.sum(1), b.sum(1)
        per.append((w,) + rel(x["credit"], "shadow"))
        rel((1 - z) * x["U1"] + z * x["U2"], "model")
        rel((1 - f) * x["U1"] + f * x["U2"], "promised")
        U = (1 - z) * x["U1"] + z * x["U2"]
        k = 1 if B[0, 0].sum() == 1 else 2
        def top(u):
            o = np.argsort(-u, 2)[:, :, :k]
            m = np.zeros(u.shape, bool)
            np.put_along_axis(m, o, True, 2)
            return m
        p1, p2 = top(x["U1"]), top(x["U2"])
        num["osc"] += w * absorb * np.abs((U * (p2.astype(float) - p1)).sum(2)).mean(0).sum()
        den["osc"] += w * (U * (1 - absorb * B)).sum(2).mean(0).sum()
        num["kappa"] += w * (A != B).any(2).mean()
        den["kappa"] += w
        e = (v["phi"] - r["trace"]["z"]) ** 2
        num["brier"] += w * e.mean()
        den["brier"] += w
        good = np.abs(v["phi"] - r["trace"]["z"]) < 0.25
        l = (x["credit"] * crit).sum(2)
        num["late"] += w * (l * good).sum()
        den["late"] += w * l.sum()
    out = {k: float(num[k] / den[k]) for k in num}
    # bootstrap interval of the shadow value over pilot episodes
    n = len(per[0][1])
    i = np.random.default_rng(0).integers(0, n, (1000, n))
    a, b = sum(w * a[i].mean(1) for w, a, _ in per), sum(w * b[i].mean(1) for w, _, b in per)
    out["shadow_lo"], out["shadow_hi"] = (float(q) for q in np.quantile(a / b, [0.025, 0.975]))
    return out


def classify(x, tau=0.02):
    return "benefit" if x >= tau else "harm" if x <= -tau else "negligible"


def pilot(c, tune, pil):
    """tune, pil: (first seed, count). Returns the tuned fixed phi and the diagnostics. The adaptive method is not deployed."""
    L = {f: float(mean_loss(play(c, f, *tune)).mean()) for f in GRID}
    best = min(L, key=L.get)
    R = play(c, best, *pil, shadow=dict(adaptive=ADAPT))
    return dict(c, fixed=best, **diagnose(R))


def outcome(c, fixed, s0, n):
    a, f = mean_loss(play(c, ADAPT, s0, n)), mean_loss(play(c, fixed, s0, n))
    d = f - a
    return dict(adv=float(d.mean() / f.mean()), se=float(d.std(ddof=1) / n ** 0.5 / f.mean()), loss_adaptive=float(a.mean()), loss_fixed=float(f.mean()))


def dumps(x):
    return json.dumps(x, default=float)
