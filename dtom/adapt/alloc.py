"""CAN-Alloc, batched over episodes. Same game, same random streams and same filter as dtom.envs.alloc and
dtom.beliefs.AllocFilter (tests/test_adapt.py checks equality episode by episode), about 100 times faster.

Extension used only in v3 and always labelled as such: the attacker's responsiveness Z_t may follow a schedule that
is drawn from its own random stream before the episode and never depends on the defender. Z = 0 throughout is the
v2 attacker L1, Z = 1 throughout is L2.

Belief sources (r = attraction or contact, a = awareness), identical for every phi policy that is compared:
  filter   the v2 filter. It knows sensor rates but has only a crude idea of how the attacker chooses.
  rules    two particle filters that use the published attacker rules, one per value of Z (bank.py). Alerts are still all they see.
  true     the simulator's r and a in the v2 formula. Privileged, diagnostic only.
  exact    the attacker's own next-target distribution under each Z. Privileged, diagnostic only.
"""
import copy
import random
from functools import lru_cache

import numpy as np

from ..envs.alloc import AllocParams
from . import estimators as est

BASE = dict(horizon=60, epoch=5, exploit_success=0.10)
KAPPA, SWITCH, DRAW = 0.8, 0.10, 8.0


def params(**kw):
    return AllocParams(**{**BASE, **kw})


@lru_cache(maxsize=4)
def streams(s0, E, T, n=8, nc=3):
    """The v2 random numbers of seeds s0 .. s0 + E - 1, drawn in advance."""
    att, out, sense, noise, crit = np.empty((E, T, 4)), np.empty((E, T, 4)), np.empty((E, T, 3 * n)), np.empty((E, T, n, 4)), np.zeros((E, n), bool)
    for e in range(E):
        a, b, c, d = (np.random.default_rng(s) for s in np.random.SeedSequence([s0 + e, 77]).spawn(4))
        crit[e, a.choice(n, nc, replace=False)] = True
        att[e], out[e], sense[e] = b.random((T, 4)), c.random((T, 4)), d.random((T, 3 * n))
        noise[e] = np.random.default_rng([s0 + e, 4242]).random((T, n, 4))
    return att, out, sense, noise, crit


def schedule(kind, s0, E, T, q=0.5):
    """Z[e, t] in {0, 1} (or its probability for `gradual`), exogenous. Seeds do not touch the game's own streams."""
    rng = [np.random.default_rng([s0 + e, 909]) for e in range(E)]
    z0 = np.array([r.random() < q for r in rng], float)
    Z = np.repeat(z0[:, None], T, 1)
    t = np.arange(T)
    if kind == "stationary":
        return Z
    if kind == "one":                                   # one change, uniformly in the middle half
        for e, r in enumerate(rng):
            Z[e, t >= r.uniform(0.25, 0.75) * T] = 1 - z0[e]
    elif kind == "multiple":                            # three changes, evenly spaced with a random phase
        for e, r in enumerate(rng):
            Z[e] = (z0[e] + np.floor((t / T + r.uniform(0, 0.25)) * 4)) % 2
    elif kind == "random":                              # memoryless changes, 3 expected per episode
        for e, r in enumerate(rng):
            Z[e] = (z0[e] + np.cumsum(r.random(T) < 3 / T)) % 2
    elif kind == "gradual":                             # the chance of acting on suspicion drifts from one end to the other
        for e, r in enumerate(rng):
            p = z0[e] + (1 - 2 * z0[e]) * np.clip((t / T - 0.2) / 0.6, 0, 1)
            u = np.repeat(r.random(T // 5 + 1), 5)[:T]  # redrawn once per epoch
            Z[e] = u < p
    else:
        raise ValueError(kind)
    return Z


def softmax(v, temp):
    q = np.exp((v - v.max(-1, keepdims=True)) / temp)
    return q / q.sum(-1, keepdims=True)


def draw(q, u):
    """searchsorted(cumsum(q), u): first index whose cumulated mass reaches u."""
    return np.minimum((np.cumsum(q, -1) < (u * (1 - 1e-9))[..., None]).sum(-1), q.shape[-1] - 1)


class Attackers:
    """The attacker population of the released game, vectorised over leading dimensions. Also the particles' dynamics."""

    def __init__(self, shape, p):
        n = p.n
        self.p, self.shape = p, shape
        self.lo, self.sus, self.scans = np.zeros(shape + (n,)), np.zeros(shape + (n,)), np.zeros(shape + (n,))
        self.tgt = np.full(shape, -1)

    def attraction(self):
        return softmax(1 / (1 + np.exp(-self.lo)), self.p.temperature)

    def choice(self, z):
        return softmax(1 / (1 + np.exp(-self.lo)) * (1 - self.sus * z[..., None]), self.p.temperature)

    def move(self, z, d, crit, u_att, u_out, L0=None):
        """One step. Returns target, scan (else exploit), decoy hit. u_*: uniform numbers, last axis 4."""
        p, n = self.p, self.p.n
        new = self.tgt < 0
        if new.any():
            q = 0.5 * self.choice(z) + 0.5 / n
            if L0 is not None:
                q = np.where(L0[..., None], 1 / n, q)
            t = draw(q, u_att[..., 0])
            self.tgt = np.where(new, t, self.tgt)
            m = np.zeros_like(self.scans, bool)
            np.put_along_axis(m, self.tgt[..., None], new[..., None], -1)
            self.scans[m] = 0
        i = self.tgt[..., None]
        g = lambda x: np.take_along_axis(np.broadcast_to(x, self.lo.shape), i, -1)[..., 0]  # noqa: E731
        at_d, at_c = g(d), g(crit)
        scan = g(self.scans) < 2
        # scan
        ph = np.where(at_d, p.p_high_decoy, np.where(at_c, p.p_high_critical, p.p_high_other))
        delta = np.where(u_out[..., 0] < ph, 1, -1) * np.log(p.p_high_critical / p.p_high_other)
        np.put_along_axis(self.lo, i, np.where(scan, np.clip(g(self.lo) + delta, -4, 4), g(self.lo))[..., None], -1)
        sc = g(self.scans) + scan
        np.put_along_axis(self.scans, i, sc[..., None], -1)
        touched = self.tgt.copy()
        re = scan & (sc >= 2)
        if L0 is not None:
            re &= ~L0
        if re.any():
            j = np.where(re, draw(self.choice(z), u_att[..., 1]), self.tgt)
            sw = re & (j != self.tgt)
            sj = np.take_along_axis(self.scans, j[..., None], -1)[..., 0]
            np.put_along_axis(self.scans, j[..., None], np.where(sw, np.maximum(sj, 1), sj)[..., None], -1)
            self.tgt = np.where(sw, j, self.tgt)
        # exploit
        hit = ~scan & at_d & (u_out[..., 1] < p.absorb)
        s = g(self.sus)
        np.put_along_axis(self.sus, i, np.where(hit & (u_out[..., 2] < p.notice), 0.95, s)[..., None], -1)
        self.tgt = np.where(scan, self.tgt, -1)
        self.sus *= p.suspicion_decay
        return touched, scan, hit, at_c, at_d


class Filter:
    """dtom.beliefs.AllocFilter, batched. `keep` is the per-epoch forgetting used inside the evidence bank."""

    def __init__(self, crit, p, keep=0.8):
        E, n = crit.shape
        self.p, self.g = p, keep ** (1 / p.epoch)
        self.pi, self.a = np.full((E, n), 1 / n), np.zeros((E, n))
        self.c = np.stack([np.ones((E, n)), 1 + DRAW * crit], 1)          # styles
        self.bpi = {k: np.full((E, 2, n), 1 / n) for k in (0, 1)}
        self.ba = {k: np.zeros((E, 2, n)) for k in (0, 1)}
        self.bl = {k: np.zeros((E, 2)) for k in (0, 1)}

    def update(self, scan, expl, hit, d):
        p, n, s = self.p, self.p.n, SWITCH
        hot = scan | expl | hit
        pa = 0.5 * (p.alert_scan + p.alert_exploit)
        q_on, q_off = (1 - (1 - x * pa) * (1 - p.false_alert) for x in (KAPPA, (1 - KAPPA) / (n - 1)))
        off = np.where(hot, q_off, 1 - q_off)
        like = off.prod(1, keepdims=True) / off * np.where(hot, q_on, 1 - q_on)
        x = ((1 - s) * self.pi + s / n) * like
        self.pi = x / x.sum(1, keepdims=True)
        out = {}
        L = like[:, None]
        for k in (1, 0):
            pi, a = self.bpi[k], self.ba[k]
            keep = 1 - a if k else np.ones_like(a)
            stay = (1 - s) * keep * pi
            q = stay + (1 - stay.sum(2, keepdims=True)) * self.c * keep / (self.c * keep).sum(2, keepdims=True)
            z = (q * L).sum(2, keepdims=True)
            if k:
                xx = np.minimum(0.95, q / (1 - a))
                away = (z - q * L) / (1 - q)
                lr = away / (xx * L + (1 - xx) * away)
                eps = 1e-3
                o = np.clip(a, eps, 1 - eps)
                o = o / (1 - o) * lr
                a = np.where(a > 0, np.clip(o / (1 + o), eps, 1 - eps), a)
                self.ba[k] = a
            self.bpi[k] = q * L / z
            lz, b0 = np.log(z[..., 0]), self.bl[k]
            w = np.exp(b0 - b0.max(1, keepdims=True))
            out[k] = np.log((w * np.exp(lz)).sum(1) / w.sum(1))
            self.bl[k] = self.g * b0 + lz
        for a in (self.a, self.ba[0], self.ba[1]):
            a *= p.suspicion_decay
            h = hit if a.ndim == 2 else hit[:, None].repeat(2, 1)
            a[h] = np.minimum(1 - (1 - a[h]) * (1 - p.notice), 1 - 1e-6)
        return out[1] - out[0]

    def belief(self):
        r = 1 - (1 - self.pi) ** (1 + self.p.epoch / 3)
        return np.clip(r, 1e-3, 1 - 1e-3), self.a


def topk(u, k):
    """Greedy allocation; ties by host order; hosts with score 0 are skipped. Returns a mask."""
    o = np.argsort(-np.round(u, 12), 1, kind="stable")[:, :k]
    m = np.zeros_like(u, bool)
    np.put_along_axis(m, o, True, 1)
    return m & (u > 0)


def run(policy, s0, E, Z, budget=1, noise=(0.0, 0.0), prm=None, L0=False, beliefs="filter", trace=False, watch=None):
    """Plays one policy on E paired episodes. Returns a dict of per-episode arrays (and per-epoch traces).

    policy: "none" | "heuristic" | "hybrid:<spec>" via dict(gate=0.25, phi=spec) | dict(phi=spec) | dict(phi="truth", delay=k)
    watch: {name: phi spec}. These estimators only watch the history that `policy` creates. At every epoch the plan each would
    choose is compared with the plan made, and played for that epoch in a copy of the game with the same random numbers.
    Z: responsiveness [E, T]. Only the attacker reads it, except for phi = "truth" (privileged reference).
    """
    p = prm or params()
    T, W, n = p.horizon, p.epoch, p.n
    att, out, sense, nz, crit = streams(s0, E, T, n, p.n_critical)
    A = Attackers((E,), p)
    l0 = np.full(E, True) if L0 else None
    pol = policy if isinstance(policy, dict) else {}
    spec = pol.get("phi")
    P = est_ = None
    if pol:
        keep = spec.get("keep", 1.0) if isinstance(spec, dict) else 1.0
        F = Filter(crit, p, spec.get("bank", keep) if isinstance(spec, dict) else 1.0)
        if beliefs == "rules":
            from .bank import Bank
            P = Bank(crit, p, s0, pol.get("particles", 128), *noise)
        if spec != "truth":
            est_ = est.make({k: v for k, v in spec.items() if k != "bank"} if isinstance(spec, dict) else spec, E, W)
    heur = policy == "heuristic" or "gate" in pol
    if heur:
        rnd = [random.Random(f"{s0 + e}-policy") for e in range(E)]
        recent = np.zeros((E, n))
    K = -(-T // W)
    dec = np.zeros((E, n), bool)
    loss, crit_x, cov = np.zeros((E, K)), np.zeros((E, K)), np.zeros((E, K))
    tr = dict(phi=np.zeros((E, K)), dis_k=np.zeros((E, K)), dis_h=np.zeros((E, K)), margin=np.zeros((E, K)), z=np.zeros((E, K)), sus=np.zeros((E, K)))
    surv, nhit, act_ep = np.ones(E), np.zeros(E), np.zeros((E, n))
    scan = expl = hit = np.zeros((E, n), bool)
    g1 = g2 = None
    watch = {k: est.make(v, E, W) if v != "truth" else None for k, v in (watch or {}).items()}
    br = {k: dict(diff=np.zeros((E, K)), gain=np.zeros((E, K)), phi=np.zeros((E, K))) for k in watch}
    for t in range(T):
        if t > 0 and pol:
            if P is None:
                dl = F.update(scan, expl, hit, dec)
            else:
                dl = P.update(scan, expl, hit, dec)
            for x in [est_] + list(watch.values()):
                if x is not None:
                    x.step(dl)
        if t > 0 and heur:
            recent = recent * 0.9 + scan + 2.0 * expl + 2.0 * hit
        if t % W == 0:
            k = t // W
            if policy == "none":
                dec = np.zeros((E, n), bool)
            else:
                if heur:
                    def h_scores():
                        x = np.zeros((E, n))
                        x[crit] = [r.random() for r in rnd for _ in range(p.n_critical)]
                        return crit * (1 + recent) + 1e-6 * x
                    hs = h_scores()
                if policy == "heuristic":
                    dec = topk(hs, budget)
                else:
                    if P is not None:
                        U1, U2 = (crit * x for x in P.utilities())
                    elif beliefs == "exact":                                     # privileged: the attacker's own next-target distribution under each Z
                        U1, U2 = (crit * A.choice(np.full(E, x)) for x in (0.0, 1.0))
                    else:
                        r, a = F.belief() if beliefs == "filter" else (A.attraction(), A.sus)
                        U1, U2 = crit * r, crit * r * (1 - a)
                    U = lambda f: U1 + np.asarray(f).reshape(-1, 1) * (U2 - U1)  # noqa: E731
                    if isinstance(est_, est.Hedge) and g1 is not None:
                        s = act_ep * crit
                        est_.feedback((g1 * s).sum(1), (g2 * s).sum(1))
                    if spec == "truth":
                        # share of the coming epoch in which the attacker acts on suspicion; before `delay` the prior is used
                        ph = Z[:, t:t + W].mean(1) if k >= pol.get("delay", 0) else np.full(E, pol.get("prior", 0.5))
                    else:
                        ph = est_.phi
                    u = U(ph)
                    dec = topk(u, budget)
                    g1, g2 = topk(U(0.0), budget), topk(U(1.0), budget)
                    if "gate" in pol:
                        dh = topk(hs, budget)
                        gb, gh = (u * dec).sum(1), (u * dh).sum(1)
                        use = (gb > (1 + pol["gate"]) * gh) & (gb > 0)
                        if (~use).any():                       # v2 redraws the heuristic's tie-breaker here
                            x = np.zeros((E, n))
                            for e in np.flatnonzero(~use):
                                x[e, crit[e]] = [rnd[e].random() for _ in range(p.n_critical)]
                            dh = topk(crit * (1 + recent) + 1e-6 * x, budget)
                        dec = np.where(use[:, None], dec, dh)
                    tr["phi"][:, k] = ph
                    tr["dis_k"][:, k] = (g1 != g2).any(1)
                    tr["dis_h"][:, k] = (dec != topk(U(0.5), budget)).any(1)
                    su = np.sort(np.where(crit, u, 0), 1)[:, ::-1]
                    tr["margin"][:, k] = (su[:, budget - 1] - su[:, budget]) / np.maximum(su[:, budget - 1], 1e-9) if budget < n else 1
            tr["z"][:, k] = Z[:, t:t + W].mean(1)
            tr["sus"][:, k] = (A.sus * crit).max(1)
            act_ep[:] = 0
            for nm, x in watch.items():
                f = Z[:, t:t + W].mean(1) if x is None else x.phi
                alt = topk(U(f), budget)
                br[nm]["diff"][:, k], br[nm]["phi"][:, k] = (alt != dec).any(1), f
                if (alt != dec).any():
                    ls = []
                    for dd in (dec, alt):
                        B, tot = copy.deepcopy(A), np.zeros(E)
                        for u in range(t, min(t + W, T)):
                            _, sc_, _, c_, d_ = B.move(Z[:, u], dd, crit, att[:, u], out[:, u], l0)
                            tot += np.where(~sc_ & c_, p.exploit_success * (1 - p.absorb * d_), 0.0)
                        ls.append(tot)
                    br[nm]["gain"][:, k] = ls[0] - ls[1]
        d = dec
        tgt, sc, ht, atc, atd = A.move(Z[:, t], d, crit, att[:, t], out[:, t], l0)
        ex = ~sc
        x = np.where(ex & atc, p.exploit_success * (1 - p.absorb * atd), 0.0)
        surv *= 1 - x
        loss[:, t // W] += x
        crit_x[:, t // W] += ex & atc
        cov[:, t // W] += ex & atc & atd
        nhit += ht
        scan, expl, hit = np.zeros((E, n), bool), np.zeros((E, n), bool), np.zeros((E, n), bool)
        e = np.arange(E)
        us = sense[:, t]
        scan[e, tgt] = sc & (us[e, tgt] < p.alert_scan)
        expl[e, tgt] = ex & ~ht & (us[e, n + tgt] < p.alert_exploit)
        hit[e, tgt] = ht
        scan |= us[:, 2 * n:] < p.false_alert
        if noise[0] or noise[1]:
            u = nz[:, t]
            scan = np.where(scan, u[..., 0] >= noise[0], u[..., 2] < noise[1])
            expl = np.where(expl, u[..., 1] >= noise[0], u[..., 3] < noise[1])
        act_ep += scan + 2.0 * expl + 2.0 * hit
    res = dict(breach=1 - surv, loss=loss.sum(1), absorbed=nhit, crit=crit_x.sum(1), covered=cov.sum(1))
    if trace:
        res.update(loss_t=loss, **{f"{k}_t": v for k, v in tr.items()})
    if watch:
        res["watch"] = br
    return res
