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

import numpy as np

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
    acts: float = None                             # P(the attacker acts on its suspicion), if the source states it

    def shrunk(self):
        """Confidence-weighted pull toward the base rate (uncertainty-aware inputs)."""
        c = self.confidence
        if c >= 1:
            return self
        def s(d, k):
            b = self.prior.get(k)
            return {h: c * x + (1 - c) * (b[h] if isinstance(b, dict) else b) for h, x in d.items()}
        return Belief(s(self.interest, "interest"), s(self.mapped, "mapped"), s(self.aware, "aware"), 1.0, self.prior, self.acts)


class PhiFilter:
    """phi_t = P(the opponent acts on its decoy suspicion | what the defender has seen).

    Two opponents are compared by their predictive likelihood of each defender-visible observation o_t:
      M0  suspicion exists but does not change behaviour:  contact rate r(h)
      M1  suspicion suppresses contact:                    contact rate r(h) (1 - a(h))
    with the posterior log-odds   l_t = g l_{t-1} + (1 - g) l_0 + log p(o_t | M1) - log p(o_t | M0).
    phi_t = expit(l_t). g < 1 forgets old evidence, so a change of opponent can be followed.
    If a(h) = 0 for all h, both likelihoods are equal and phi_t stays at (or returns to) the prior: with
    no suspicion there is nothing to learn phi from, and nothing that depends on it either.
    M1 keeps its own awareness posterior a1(h) (`bank` in the filters). A contact with a suspected host is explained under M1 either by
    a false alarm or by the attacker not having noticed the decoy, so it lowers a1(h) and the same surprise is
    not counted twice.
    """

    def __init__(self, prior=0.5, forget=0.8, epoch=1):
        """forget: share of the evidence kept over one planning epoch of `epoch` steps."""
        self.l0 = self.l = logit(prior)
        self.g = forget ** (1 / epoch)

    def update(self, loglik1, loglik0):
        self.l = self.g * self.l + (1 - self.g) * self.l0 + loglik1 - loglik0
        self.l = min(logit(0.99), max(logit(0.01), self.l))

    @property
    def phi(self):
        return expit(self.l)


# --------------------------------------------------------------- CAGE-4
class CageFilter:
    """Factored Bayesian filter for CAGE-4.

    Uses only published rates of the defender's own sensors and mechanisms: aggressive
    scan alert 0.75, stealth scan alert 0.25, green false alarm 0.01, exploit process
    alert 0.95, decoy detection 0.5 and false identification 0.1 per probed service. The four hazard constants were calibrated offline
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
    P_MISTAKE = 0.1         # an ordinary service is taken for a decoy
    N_SERVICES = 2.5        # typical number of ordinary services (the m0 of the decision rule)
    H_CONTACT = 0.013       # per-step hazard that a mapped host is scanned again or exploited (tuning seeds)
    PRESS_DECAY = 0.97
    SCALES = (0.03, 0.1, 0.3, 1.0, 3.0)
    P_CONTACT = 0.7         # an alert follows a contact: scans 0.25 to 0.75, exploits 0.95

    def __init__(self, view, epoch, phi_prior=0.5, phi_forget=0.8):
        self.W = epoch
        self.act = PhiFilter(phi_prior, phi_forget, epoch)
        self.m = {h: 0.02 for h in view.hosts}
        self.a = {h: 0.02 for h in view.hosts}
        # hypothesis (acts on suspicion or not) and activity scale -> [log evidence, awareness posterior]
        self.bank = {(k, g): [0.0, np.full(len(view.hosts), 0.02)] for k in (0, 1) for g in self.SCALES}
        self.re = {h: 0.0 for h in view.hosts}       # P(known but unmapped after a restore)
        self.press = {z: 0.0 for z in set(view.zone.values())}

    def _evidence(self, v):
        """Evidence about phi from this step's alerts. Uses the beliefs held before the step.

        How active the attacker is overall is a nuisance variable. Each hypothesis averages over SCALES of the
        contact rate by their running posterior, so a quiet attacker is not mistaken for a cautious one: what counts
        is whether suspected hosts are contacted less than comparable hosts that are not suspected.
        """
        false = 1 - (1 - self.F_CONN) * (1 - self.F_PROC)
        seen = np.array([h in v.conn_alert or h in v.proc_alert for h in v.hosts])
        rate = np.array([self.m[h] * self.H_CONTACT + (1 - self.m[h]) * self._hazard(h, v.zone[h]) for h in v.hosts])
        out = []
        for acts in (1, 0):
            logs = []
            for g in self.SCALES:
                b = self.bank[acts, g]
                c, a1 = np.minimum(0.9, g * rate), b[1]
                p0 = 1 - (1 - false) * (1 - c * self.P_CONTACT)
                q = 1 - (1 - false) * (1 - c * (1 - a1) * self.P_CONTACT) if acts else p0
                l = float(np.log(np.where(seen, q, 1 - q)).sum())
                if acts:
                    o = a1 / (1 - a1) * np.where(seen, false / p0, (1 - false) / (1 - p0))
                    b[1] = np.clip(o / (1 + o), EPS, 1 - EPS)
                logs.append((b[0], l))
                b[0] += l
            top, big = max(x for x, _ in logs), max(l for _, l in logs)
            w = [math.exp(x - top) for x, _ in logs]
            out.append(big + math.log(sum(wi * math.exp(l - big) for wi, (_, l) in zip(w, logs)) / sum(w)))
        self.act.update(*out)

    def update(self, v):
        self._evidence(v)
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
        x = np.zeros(len(v.hosts))
        for i, h in enumerate(v.hosts):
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
            # A probe flags the host if it finds one of the decoys or mistakes an ordinary service for one.
            flag = 1 - (1 - self.P_DETECT) ** v.decoys[h] * (1 - self.P_MISTAKE) ** self.N_SERVICES
            x[i] = self.m[h] * self.H_PROBE * flag
            self.a[h] = clip(self.a[h] + (1 - self.a[h]) * x[i])
            # The attacker does not forget; a restore removes the decoys, not the record.
        for (k, _), b in self.bank.items():
            if k:
                b[1] = np.clip(b[1] + (1 - b[1]) * x, EPS, 1 - EPS)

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
    DRAW = 8.0         # evidence for phi only: a critical host draws a new target choice 1 + DRAW times as often (tuning seeds)

    def __init__(self, view, params, phi_prior=0.5, phi_forget=0.8):
        self.p = params
        self.act = PhiFilter(phi_prior, phi_forget, params.epoch)
        n = len(view.hosts)
        self.pi = {h: 1 / n for h in view.hosts}
        self.a = {h: 0.0 for h in view.hosts}
        # hypothesis (acts on suspicion or not) and style -> [log evidence, target posterior, awareness posterior]
        self.bank = {(k, d): [0.0, dict(self.pi), dict(self.a)] for k in (0, 1) for d in (0.0, self.DRAW)}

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
        # Evidence for phi. The attacker's targeting style (uniform or drawn to critical hosts) is a nuisance
        # variable: each hypothesis keeps one target posterior per style and averages over the styles.
        self.act.update(*(self._evidence(k, v, like) for k in (1, 0)))
        for h in v.hosts:
            for a in [self.a] + [b[2] for b in self.bank.values()]:
                a[h] *= p.suspicion_decay
                if h in v.decoy_hit:
                    a[h] = 1 - (1 - a[h]) * (1 - p.notice)

    def _evidence(self, acts, v, like):
        """log p(o_t | past, hypothesis), averaged over targeting styles by their running posterior."""
        s, logs = self.SWITCH, []
        for (k, d), b in self.bank.items():
            if k != acts:
                continue
            _, pi, a = b
            c = {h: 1 + d * v.weight(h) for h in v.hosts}
            keep = {h: 1 - (a[h] if acts else 0.0) for h in v.hosts}
            free = sum(c[h] * keep[h] for h in v.hosts)
            stay = {h: (1 - s) * keep[h] * pi[h] for h in v.hosts}
            move = 1 - sum(stay.values())
            q = {h: stay[h] + move * c[h] * keep[h] / free for h in v.hosts}
            z = sum(q[h] * like[h] for h in v.hosts)
            if acts:                        # was h avoided (aware) or not (unaware)? Bayes on this step's alerts
                for h in v.hosts:
                    if a[h] > 0:
                        x = min(0.95, q[h] / (1 - a[h]))                 # P(target = h | unaware)
                        away = (z - q[h] * like[h]) / (1 - q[h])         # likelihood if the target is elsewhere
                        a[h] = bayes(a[h], away / (x * like[h] + (1 - x) * away))
            logs.append((b[0], math.log(z)))
            b[1] = {h: q[h] * like[h] / z for h in v.hosts}
            b[0] = self.act.g * b[0] + math.log(z)
        top = max(x for x, _ in logs)
        w = [math.exp(x - top) for x, _ in logs]
        return math.log(sum(wi * math.exp(l) for wi, (_, l) in zip(w, logs)) / sum(w))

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
        self.omega, self.b, self.acts = omega, None, None

    def assimilate(self, new: Belief):
        w = self.omega
        if new.acts is not None:
            self.acts = new.acts if self.acts is None else expit((1 - w) * logit(self.acts) + w * logit(new.acts))
        if self.b is None:
            self.b = new
            return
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
