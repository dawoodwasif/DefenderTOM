"""Belief source `rules`: what the defender should expect if the attacker follows the published rules.

Two particle filters, one that ignores suspicion (Z = 0) and one that acts on it (Z = 1). Each holds the attacker's
latent value beliefs, suspicion, scan counts and target, is moved by the released attacker rules, and is weighted by the
defender's alerts and decoy hits. They supply the three things the theory needs, all from defender-visible data:
    U_1, U_2   P(next target = h | history, Z = 0) and P(next target = h | history, Z = 1), times the public weight
    d_t        log p(o_t | past, Z = 1) - log p(o_t | past, Z = 0), the evidence that every phi estimator reads
so that U_phi(A) = (1 - phi) U_1(A) + phi U_2(A) holds exactly as defined in docs/THEORY.md.
What it assumes known: the released attacker rules and their constants. What it never sees: Z, targets, beliefs.
"""
import math

import numpy as np
from numba import njit


@njit(cache=True, fastmath=False)
def _choice(v, sus, z, temp, q):
    """The released attacker's target distribution; v = 1 / (1 + exp(-value log-odds))."""
    m = -1e9
    for h in range(len(v)):
        q[h] = v[h] * (1 - z * sus[h])
        m = max(m, q[h])
    s = 0.0
    for h in range(len(v)):
        q[h] = math.exp((q[h] - m) / temp)
        s += q[h]
    for h in range(len(v)):
        q[h] /= s


@njit(cache=True, fastmath=False)
def _draw(q, u, mix):
    n, c = len(q), 0.0
    for h in range(n):
        c += mix * q[h] + (1 - mix) / n
        if c >= u:
            return h
    return n - 1


@njit(cache=True, fastmath=False)
def step(lo, v, sus, sc, tgt, w, z, dec, crit, scan, expl, hit, u, c, logz):
    """One step for all episodes. c: constants (see Bank). u: uniform numbers [E, P + 1, 4]."""
    E, P, n = lo.shape
    temp, phd, phc, pho, dlo, absorb, notice, decay, l_s1, l_s0, l_x1, l_x0, l_h1, l_h0 = c
    q, cw = np.empty(n), np.empty(P)
    L = np.empty(P)
    nlo, nv, nsus, nsc, nt = np.empty((P, n)), np.empty((P, n)), np.empty((P, n)), np.empty((P, n)), np.empty(P, np.int64)
    for e in range(E):
        nh, hh = 0, -1
        for h in range(n):
            if hit[e, h]:
                nh, hh = 1, h
        tot = 0.0
        for k in range(P):
            t = tgt[e, k]
            if t < 0:
                _choice(v[e, k], sus[e, k], z, temp, q)
                t = _draw(q, u[e, k, 0], 0.5)
                sc[e, k, t] = 0
            if sc[e, k, t] < 2:
                sc[e, k, t] += 1
                ph = phd if dec[e, t] else (phc if crit[e, t] else pho)
                x = lo[e, k, t] + (dlo if u[e, k, 1] < ph else -dlo)
                lo[e, k, t] = min(4.0, max(-4.0, x))
                v[e, k, t] = 1 / (1 + math.exp(-lo[e, k, t]))
                l = 0.0 if nh else (l_s1 if scan[e, t] else l_s0) * (l_h1 if expl[e, t] else l_h0)
                if sc[e, k, t] >= 2:
                    _choice(v[e, k], sus[e, k], z, temp, q)
                    j = _draw(q, u[e, k, 2], 1.0)
                    if j != t:
                        t = j
                        sc[e, k, j] = max(sc[e, k, j], 1.0)
            else:
                if dec[e, t]:                       # both outcomes of the absorption are known from the alert stream
                    if nh:
                        l = absorb if t == hh else 0.0
                        if u[e, k, 3] < notice:
                            sus[e, k, t] = 0.95
                    else:
                        l = (1 - absorb) * (l_x1 if expl[e, t] else l_x0)
                else:
                    l = 0.0 if nh else (l_x1 if expl[e, t] else l_x0)
                t = -1
            tgt[e, k] = t
            for h in range(n):
                sus[e, k, h] *= decay
            L[k] = w[e, k] * l
            tot += L[k]
        if tot < 1e-12:                              # nothing explains the hit: put every particle on it, neutral floor on the evidence
            logz[e] = math.log(1e-3)
            for k in range(P):
                if nh:
                    tgt[e, k] = -1
                    if u[e, k, 3] < notice:
                        sus[e, k, hh] = 0.95 * decay
            continue
        logz[e] = math.log(max(tot, 1e-3 if nh else 1e-12))
        s2, cc = 0.0, 0.0
        for k in range(P):
            w[e, k] = L[k] / tot
            s2 += w[e, k] ** 2
            cc += w[e, k]
            cw[k] = cc
        if s2 * P > 2:                               # systematic resampling
            j, u0 = 0, u[e, P, 0]
            for k in range(P):
                a = (k + u0) / P * cc
                while j < P - 1 and cw[j] < a:
                    j += 1
                nlo[k], nv[k], nsus[k], nsc[k], nt[k] = lo[e, j], v[e, j], sus[e, j], sc[e, j], tgt[e, j]
            lo[e], v[e], sus[e], sc[e], tgt[e] = nlo, nv, nsus, nsc, nt
            w[e, :] = 1 / P


@njit(cache=True, fastmath=False)
def expect(v, sus, w, z, temp, out):
    """P(next free target choice = h). A version that also counted attacks already under way gave the same outcomes on
    tuning seeds and was dropped (docs/V3_EXPLORATORY.md)."""
    E, P, n = v.shape
    q = np.empty(n)
    for e in range(E):
        out[e] = 0
        for k in range(P):
            _choice(v[e, k], sus[e, k], z, temp, q)
            for h in range(n):
                out[e, h] += w[e, k] * q[h]


class Bank:
    def __init__(self, crit, p, seed, P=128, drop=0.0, false=0.0):
        E, n = crit.shape
        self.p, self.P, self.crit = p, P, crit
        self.rng = np.random.default_rng([seed, 5150])
        self.s = [dict(lo=np.zeros((E, P, n)), v=np.full((E, P, n), 0.5), sus=np.zeros((E, P, n)), sc=np.zeros((E, P, n)), t=np.full((E, P), -1), w=np.full((E, P), 1 / P)) for _ in (0, 1)]
        # alert probabilities at the target against elsewhere, after sensor loss and extra false alarms
        base = 1 - (1 - p.false_alert)
        f_s = base * (1 - drop) + (1 - base) * false                    # scan alert where nothing happens
        on = 1 - (1 - p.alert_scan) * (1 - base)
        s_on = on * (1 - drop) + (1 - on) * false
        f_x = max(false, 1e-3)
        x_on = p.alert_exploit * (1 - drop) + (1 - p.alert_exploit) * false
        self.c = (p.temperature, p.p_high_decoy, p.p_high_critical, p.p_high_other, math.log(p.p_high_critical / p.p_high_other), p.absorb, p.notice, p.suspicion_decay,
                  s_on / f_s, (1 - s_on) / (1 - f_s), x_on / f_x, (1 - x_on) / (1 - f_x), 1.0, 1.0)

    def update(self, scan, expl, hit, dec):
        E = len(scan)
        u = self.rng.random((E, self.P + 1, 4))
        z = [np.zeros(E), np.zeros(E)]
        for k, s in enumerate(self.s):
            step(s["lo"], s["v"], s["sus"], s["sc"], s["t"], s["w"], float(k), dec, self.crit, scan, expl, hit, u, self.c, z[k])
        return z[1] - z[0]

    def utilities(self):
        out = [np.empty(self.crit.shape), np.empty(self.crit.shape)]
        for k, s in enumerate(self.s):
            expect(s["v"], s["sus"], s["w"], float(k), self.p.temperature, out[k])
        return out
