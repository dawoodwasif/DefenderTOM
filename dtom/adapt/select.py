"""Chooses every fixed baseline from tuning data only. No confirmatory result is read here."""
import collections
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "results" / "v3" / "explore"


def tune_ext(env):
    """Tuning-block means from stage 1: {condition: {opponent: {phi: mean outcome}}}, higher is better."""
    d = collections.defaultdict(list)
    for line in open(EXP / ("cage_tune.jsonl" if env == "cage" else f"{env}.jsonl"), encoding="utf-8"):
        j = json.loads(line)
        if env == "cage":
            d["native", j["attacker"], round(float(j["spec"]), 2)].append(j["r"]["reward"])
        elif j["block"] == "tune" and j["policy"].startswith("phi="):
            d[j["cell"], j["opp"], float(j["policy"][4:])].append(j["r"][{"decept": "ret", "gte": "U_D", "yt": "gt"}[env]])
    out = {}
    for (c, o, f), v in d.items():
        out.setdefault(c, {}).setdefault(o, {})[f] = float(np.mean(v))
    return out


def mix(t, w):
    return {f: sum(w[o] * t[o][f] for o in w) for f in next(iter(t.values()))}


def select(cfg, T, grid):
    A = cfg["alloc"]["conditions"]
    own = {nm: {**cfg["alloc"]["default"], **c}["beliefs"] for nm, c in A.items()}
    loss = lambda nm, bl, k, q=0.5: float(np.mean(T[nm, bl][k])) if len(T[nm, bl][k]) == 1 else (1 - q) * T[nm, bl][k][0] + q * T[nm, bl][k][1]  # noqa: E731
    F = [f"phi={x}" for x in grid]
    AD = [f"adaptive prior={p}" for p in cfg["priors"]]
    base = {"alloc": {}}
    for nm, c in A.items():
        b = dict(condition=min(F, key=lambda k: loss(nm, own[nm], k)))
        if c.get("sources"):
            b["any_source"] = min(((s, k) for s in ("filter", "rules") for k in F), key=lambda x: loss(nm, x[0], x[1]))
            b["adaptive_source"] = min(("filter", "rules"), key=lambda s: loss(nm, s, "adaptive prior=0.5"))
        if c.get("shift"):
            b["shift"] = {str(q): dict(fixed=min(F, key=lambda k: loss(nm, own[nm], k, q)), adaptive=min(AD, key=lambda k: loss(nm, own[nm], k, q))) for q in cfg["populations"]}
        base["alloc"][nm] = b
    # B: one phi per environment. Regret relative to the best phi of each native condition, averaged.
    rel = {"alloc": {f: np.mean([loss(nm, own[nm], f"phi={f}") / min(loss(nm, own[nm], k) for k in F) - 1 for nm in A if A[nm].get("native")]) for f in grid}}
    for env in ("decept", "gte", "yt", "cage"):
        t = tune_ext(env)
        w = cfg[env]["tune_weights"]
        m = {c: mix(x, w) for c, x in t.items()}
        if env == "cage":                       # five values were run; the others are interpolated
            xs = sorted(m["native"])
            m["native"] = {f: float(np.interp(f, xs, [m["native"][x] for x in xs])) for f in grid}
        rel[env] = {f: (max(m["native"].values()) - m["native"][f]) / abs(max(m["native"].values())) for f in grid}
        base[env] = dict(env=min(rel[env], key=rel[env].get), conditions={c: max(x, key=x.get) for c, x in m.items()})
    base["alloc_env"] = min(rel["alloc"], key=rel["alloc"].get)
    # A: one phi for everything: smallest mean relative regret over the five environments.
    tot = {f: float(np.mean([rel[e][f] for e in rel])) for f in grid}
    base["global"] = min(tot, key=tot.get)
    base["relative_regret"] = {e: {str(f): round(float(x), 5) for f, x in r.items()} for e, r in dict(rel, mean=tot).items()}
    return base
