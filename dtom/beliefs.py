"""Belief state shared by every belief-based method, and the classical estimators.

One meaning, whoever produces the numbers (filter, language model or oracle):
  interest[h]  P(the attacker goes after h within the next epoch, leaving decoy suspicion aside)
  mapped[h]    P(the attacker already holds a service map of h). First order: what the
               attacker believes it knows about the environment. A decoy placed on a mapped
               host is not on the attacker's map, so it does nothing until h is re-scanned.
  aware[h]     P(the attacker believes h carries a decoy). Second order: the attacker's
               belief about the defender's deception.
A depth-1 method predicts an attack on h with probability interest[h]; a depth-2 method with
interest[h] * (1 - phi * aware[h]).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

EPS = 1e-3


def clip(p):
    return min(1 - EPS, max(EPS, p))


def logit(p):
    p = clip(p)
    return math.log(p / (1 - p))


def expit(x):
    return 1 / (1 + math.exp(-x))


def bayes(prior, lr):
    """Posterior from prior and likelihood ratio."""
    o = clip(prior) / (1 - clip(prior)) * lr
    return clip(o / (1 + o))


@dataclass
class Belief:
    interest: dict
    mapped: dict
    aware: dict
    confidence: float = 1.0
    prior: dict = field(default_factory=dict)      # field -> base rate used for shrinkage

    def shrunk(self):
        """Confidence-weighted pull toward the base rate (uncertainty-aware inputs)."""
        c = self.confidence
        if c >= 1:
            return self
        def s(d, k):
            b = self.prior.get(k)
            return {h: c * x + (1 - c) * (b[h] if isinstance(b, dict) else b) for h, x in d.items()}
        return Belief(s(self.interest, "interest"), s(self.mapped, "mapped"), s(self.aware, "aware"), 1.0, self.prior)


# --------------------------------------------------------------- CAGE-4
class CageFilter:
    """Factored Bayesian filter for CAGE-4.

    Uses only published rates of the defender's own sensors and mechanisms: aggressive
    scan alert 0.75, stealth scan alert 0.25, green false alarm 0.01, exploit process
    alert 0.95, decoy detection 0.5 per probe. The four hazard constants were calibrated offline
    on tuning seeds (scripts/tune_filter.py); at run time the filter sees alerts only.
    """
    P_SCAN = 0.5            # mean of 0.75 and 0.25
    P_PROC = 0.95
    F_CONN = 0.01
    F_PROC = 0.004
    H_MAP = 0.002           # per-step hazard that an unmapped host in a quiet zone is scanned
    H_PRESS = 4.0           # growth of that hazard with recent confirmed activity in the zone
    H_REMAP = 0.01          # per-step hazard after a restore: the attacker knows the host exists
    H_PROBE = 0.01          # per-step hazard that a mapped decoy host is probed for deception
    P_DETECT = 0.5
    PRESS_DECAY = 0.97

    def __init__(self, view, epoch):
        self.W = epoch
        self.m = {h: 0.02 for h in view.hosts}
        self.a = {h: 0.02 for h in view.hosts}
        self.re = {h: 0.0 for h in view.hosts}       # P(known but unmapped after a restore)
        self.press = {z: 0.0 for z in set(view.zone.values())}

    def update(self, v):
        for z in self.press:
            self.press[z] *= self.PRESS_DECAY
        for k, h, ok in v.completed:
            if k == "Restore":
                self.re[h] = max(self.re[h], self.m[h])
                self.m[h] = EPS
        for h, bad in v.analysed.items():
            if bad:
                self.m[h] = 1 - EPS
                self.press[v.zone[h]] += 1.0
        for h in v.hosts:
            z = v.zone[h]
            haz = self._hazard(h, z)
            s = haz * (1 - self.m[h])                    # P(scan now)
            conn, proc = h in v.conn_alert, h in v.proc_alert
            if conn:
                s = bayes(s, self.P_SCAN / self.F_CONN)
                self.press[z] += 0.5
            else:
                s = bayes(s, (1 - self.P_SCAN) / (1 - self.F_CONN))
            self.m[h] = clip(self.m[h] + (1 - self.m[h]) * s)
            self.re[h] *= 1 - s
            if proc:
                self.m[h] = bayes(self.m[h], self.P_PROC / self.F_PROC)
                self.press[z] += 0.5
            if v.decoys[h] > 0:
                probe = self.m[h] * self.H_PROBE * self.P_DETECT
                self.a[h] = clip(self.a[h] + (1 - self.a[h]) * probe)
            # The attacker does not forget; a restore removes the decoys, not the record.

    def _hazard(self, h, z):
        base = self.H_MAP * (1 + self.H_PRESS * min(3.0, self.press[z]))
        return min(0.5, base + self.H_REMAP * self.re[h])

    def belief(self, v):
        r = {h: clip(1 - (1 - self._hazard(h, v.zone[h])) ** self.W) for h in v.hosts}
        return Belief(r, dict(self.m), dict(self.a))


def cage_prior(v, epoch):
    return {"interest": clip(1 - (1 - CageFilter.H_MAP) ** epoch), "mapped": 0.02, "aware": 0.02}


# --------------------------------------------------------------- CAN-Alloc
class AllocFilter:
    """Recursive Bayes over the attacker's current target, plus a decoy-awareness track."""
    KAPPA = 0.8        # P(attacker works on its target in a step)
    SWITCH = 0.10

    def __init__(self, view, params):
        self.p = params
        n = len(view.hosts)
        self.pi = {h: 1 / n for h in view.hosts}
        self.a = {h: 0.0 for h in view.hosts}

    def update(self, v):
        p, n = self.p, len(v.hosts)
        s = self.SWITCH
        pi = {h: (1 - s) * x + s / n for h, x in self.pi.items()}
        hot = v.scan_alert | v.exploit_alert | v.decoy_hit
        pa = 0.5 * (p.alert_scan + p.alert_exploit)
        like = {}
        for tau in v.hosts:
            l = 1.0
            for h in v.hosts:
                on = self.KAPPA if h == tau else (1 - self.KAPPA) / (n - 1)
                q = 1 - (1 - on * pa) * (1 - p.false_alert)
                l *= q if h in hot else 1 - q
            like[tau] = l
        z = sum(pi[h] * like[h] for h in v.hosts)
        self.pi = {h: pi[h] * like[h] / z for h in v.hosts}
        for h in v.hosts:
            self.a[h] *= p.suspicion_decay
            if h in v.decoy_hit:
                self.a[h] = 1 - (1 - self.a[h]) * (1 - p.notice)

    def belief(self, v):
        """The posterior over the current target, turned into P(h is worked on within the epoch).

        An epoch of W steps holds about W/3 target choices (two scans and an exploit each).
        The map is increasing in pi, so it changes calibration and not the ranking.
        """
        k = 1 + self.p.epoch / 3
        return Belief({h: clip(1 - (1 - x) ** k) for h, x in self.pi.items()}, {h: 0.0 for h in v.hosts}, dict(self.a))


# --------------------------------------------------------------- language-model track
class Tracker:
    """Temporal update for language-model estimates.

    At a call the new estimate is pooled with the carried belief in log-odds space
    (weight omega on the new estimate). Between calls only the defender's own actions
    move the belief: a completed Restore clears the attacker's map of that host. No
    filter output enters this path, so its value is attributable to the model.
    """

    def __init__(self, omega=0.7):
        self.omega, self.b = omega, None

    def assimilate(self, new: Belief):
        if self.b is None:
            self.b = new
            return
        w = self.omega
        def pool(old, est):
            return {h: expit((1 - w) * logit(old[h]) + w * logit(est[h])) for h in est}
        self.b = Belief(pool(self.b.interest, new.interest), pool(self.b.mapped, new.mapped),
                        pool(self.b.aware, new.aware), new.confidence, new.prior)

    def own_actions(self, completed):
        if self.b is None:
            return
        for k, h, ok in completed:
            if k == "Restore" and h in self.b.mapped:
                self.b.mapped[h] = EPS
