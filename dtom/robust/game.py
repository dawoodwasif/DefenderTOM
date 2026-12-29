"""CAN-Alloc runner of protocol v4. Same game, random streams, filters and allocator as dtom.adapt.alloc (tests/test_robust.py
checks equal outcomes); only the loop is new, so that a belief source is an object and a policy can be watched in shadow mode.

A belief source has two methods and sees alerts, decoy hits and its own placements only:
    update(scan, expl, hit, dec) -> d      evidence about Z in this step (added up by the phi estimator)
    utilities(crit) -> U1, U2              value of covering each host if the opponent ignores / acts on suspicion
Sources: filter (v2 filter), rules (published attacker rules), learned (learn.py). `assumed` are the parameters the
defender BELIEVES in; `prm` are those of the simulator. They differ only in the misspecification conditions.
"""
import numpy as np

from ..adapt import estimators as est
from ..adapt.alloc import Attackers, Filter, params, schedule, streams, topk  # noqa: F401
from ..adapt.bank import Bank


class FilterSource:
    def __init__(self, crit, p, s0, noise):
        self.f = Filter(crit, p, 1.0)

    def update(self, *o):
        return self.f.update(*o)

    def utilities(self, crit):
        r, a = self.f.belief()
        return crit * r, crit * r * (1 - a)


class RulesSource:
    def __init__(self, crit, p, s0, noise):
        self.b = Bank(crit, p, s0, 128, *noise)

    def update(self, *o):
        return self.b.update(*o)

    def utilities(self, crit):
        return tuple(crit * x for x in self.b.utilities())


def source(name, crit, p, s0, noise):
    if callable(name):                       # a language model (llm.py)
        return name(crit, p, s0, noise)
    if name == "filter":
        return FilterSource(crit, p, s0, noise)
    if name == "rules":
        return RulesSource(crit, p, s0, noise)
    from .learn import LearnedSource
    return LearnedSource(crit, p, name)


def run(phi, src, s0, E, Z, budget=1, noise=(0.0, 0.0), prm=None, assumed=None, behave=None, shadow=None, record=False):
    """phi: number, per-episode array, estimator dict, "truth", or "heuristic" / "none" (then src is ignored).
    behave: dict(eps=...) mixes in random critical placements (training histories only).
    shadow: {name: phi spec}: estimators that watch the history this policy creates, without acting on it.
    """
    p = prm or params()
    q = assumed or p
    T, W, n = p.horizon, p.epoch, p.n
    att, out, sense, nz, crit = streams(s0, E, T, n, p.n_critical)
    A = Attackers((E,), p)
    K = -(-T // W)
    S = source(src, crit, q, s0, noise) if src else None
    mode = phi if isinstance(phi, str) else ""
    e_ = None if mode else S.stated if isinstance(phi, dict) and phi["kind"] == "stated" else est.make(phi, E, W)
    sh = {k: est.make(v, E, W) for k, v in (shadow or {}).items()}
    if mode == "heuristic":
        import random
        rnd = [random.Random(f"{s0 + e}-policy") for e in range(E)]
        recent = np.zeros((E, n))
    if behave or record:
        from .learn import Features
        F = Features(crit)
        rb = np.random.default_rng([s0, 31337])
    dec = np.zeros((E, n), bool)
    loss = np.zeros((E, K))
    act, xtrue = np.zeros((E, n)), np.zeros((E, n))
    R = dict(phi=np.zeros((E, K)), dis_k=np.zeros((E, K), bool), dis_h=np.zeros((E, K), bool), z=np.zeros((E, K)))
    V = {k: dict(phi=np.zeros((E, K)), dec=np.zeros((E, K, n), bool)) for k in sh}
    X = dict(U1=np.zeros((E, K, n)), U2=np.zeros((E, K, n)), dec=np.zeros((E, K, n), bool), seen=np.zeros((E, K, n)), credit=np.zeros((E, K, n)), true=np.zeros((E, K, n)), feat=[])
    obs = []
    scan = expl = hit = np.zeros((E, n), bool)
    ar = np.arange(E)
    for t in range(T):
        k = t // W
        if t > 0:
            if S:
                d = S.update(scan, expl, hit, dec)
                for x in [e_] + list(sh.values()):
                    if x is not None:
                        x.step(d)
            if mode == "heuristic":
                recent = recent * 0.9 + scan + 2.0 * expl + 2.0 * hit
            if behave or record:
                F.update(scan, expl, hit, dec)
        if t % W == 0:
            R["z"][:, k] = Z[:, t:t + W].mean(1)
            if mode == "none":
                dec = np.zeros((E, n), bool)
            elif mode == "heuristic":
                x = np.zeros((E, n))
                x[crit] = [r.random() for r in rnd for _ in range(p.n_critical)]
                dec = topk(crit * (1 + recent) + 1e-6 * x, budget)
            else:
                U1, U2 = S.utilities(crit)
                U = lambda f: U1 + np.asarray(f, float).reshape(-1, 1) * (U2 - U1)  # noqa: E731,B023
                f = R["z"][:, k] if mode == "truth" else e_.phi
                dec = topk(U(f), budget)
                R["phi"][:, k] = f
                R["dis_k"][:, k] = (topk(U(0.0), budget) != topk(U(1.0), budget)).any(1)
                R["dis_h"][:, k] = (dec != topk(U(0.5), budget)).any(1)
                for nm, x in sh.items():
                    V[nm]["phi"][:, k], V[nm]["dec"][:, k] = x.phi, topk(U(x.phi), budget)
                X["U1"][:, k], X["U2"][:, k] = U1, U2
                if behave:
                    r = topk(crit * rb.random((E, n)), budget)
                    dec = np.where((rb.random(E) < behave["eps"])[:, None], r, dec)
            X["dec"][:, k] = dec
            if record:
                X["feat"].append(F.get())
        tgt, sc, ht, atc, atd = A.move(Z[:, t], dec, crit, att[:, t], out[:, t], None)
        ex = ~sc
        loss[:, k] += np.where(ex & atc, p.exploit_success * (1 - p.absorb * atd), 0.0)
        X["true"][ar, k, tgt] += ex
        scan, expl, hit = (np.zeros((E, n), bool) for _ in range(3))
        us = sense[:, t]
        scan[ar, tgt] = sc & (us[ar, tgt] < p.alert_scan)
        expl[ar, tgt] = ex & ~ht & (us[ar, n + tgt] < p.alert_exploit)
        hit[ar, tgt] = ht
        scan |= us[:, 2 * n:] < p.false_alert
        if noise[0] or noise[1]:
            u = nz[:, t]
            scan = np.where(scan, u[..., 0] >= noise[0], u[..., 2] < noise[1])
            expl = np.where(expl, u[..., 1] >= noise[0], u[..., 3] < noise[1])
        if record:
            obs.append(np.stack([scan, expl, hit], -1))
        # exploit attempts inferred from the defender's own sensors, unbiased for the attempts made (also with false alarms):
        # with a decoy, hits / absorption rate; without one, (alerts - false alarm rate) / (alert rate - false alarm rate)
        on = q.alert_exploit * (1 - noise[0]) + noise[1] * (1 - q.alert_exploit)
        X["credit"][:, k] += np.where(dec, hit / q.absorb, (expl - noise[1]) / (on - noise[1]))
        # training labels of "learnedvis" (non-negative; the training games have no extra false alarms)
        a1 = q.alert_exploit * (1 - noise[0]) + noise[1] * (1 - q.alert_exploit)
        X["seen"][:, k] += hit / (q.absorb + (1 - q.absorb) * a1) + expl * np.where(dec, 1 / (q.absorb + (1 - q.absorb) * a1), 1 / a1)
    X["crit"] = crit
    if record:
        X["obs"] = np.stack(obs, 1)
    return dict(loss=loss.sum(1), loss_t=loss, trace=R, shadow=V, x=X)
