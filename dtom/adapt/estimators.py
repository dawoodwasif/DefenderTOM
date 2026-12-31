"""Estimators of phi, batched over episodes.

All of them read the same two numbers per step, computed from defender-visible observations only:
    d_t = log p(o_t | past, M1) - log p(o_t | past, M0).

bayes   l_t = g l_{t-1} + (1 - g) l_0 + lam d_t.   g = 1, lam = 1: Bayesian model averaging over the two hypotheses.
        g < 1: forgetting (the v2 estimator has 0.8 per epoch). lam < 1: tempered evidence, which shrinks towards the
        prior when the likelihood model is not trusted. lam is chosen on tuning data.
switch  two-state hidden Markov filter: before each step Z flips with probability h. The exact posterior if changes
        arrive at a constant rate (a change-point model), again with tempering lam.
hedge   online aggregation of the two experts K = 1 and K = 2 (exponential weights, fixed share h). An expert's gain
        in an epoch is the weight of the critical hosts it would have covered that showed activity (alert or decoy hit).
        Uses only feedback the defender really has.
"""
import numpy as np

LO, HI = np.log(0.01 / 0.99), np.log(0.99 / 0.01)


def logit(p):
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-x))


class Fixed:
    def __init__(self, E, phi):
        self.phi = np.broadcast_to(np.asarray(phi, float), (E,)).copy()

    def step(self, d):
        pass


class Bayes:
    def __init__(self, E, prior=0.5, keep=1.0, lam=1.0, epoch=5):
        self.l0 = logit(prior)
        self.l, self.g, self.lam = np.full(E, self.l0), keep ** (1 / epoch), lam

    def step(self, d):
        self.l = np.clip(self.g * self.l + (1 - self.g) * self.l0 + self.lam * d, LO, HI)

    @property
    def phi(self):
        return expit(self.l)


class Switch(Bayes):
    def __init__(self, E, prior=0.5, hazard=0.02, lam=1.0):
        super().__init__(E, prior, 1.0, lam)
        self.h = hazard

    def step(self, d):
        p = expit(self.l)
        p = p * (1 - self.h) + (1 - p) * self.h
        self.l = np.clip(logit(p) + self.lam * d, LO, HI)


class Hedge(Fixed):
    def __init__(self, E, prior=0.5, eta=0.5, share=0.02):
        super().__init__(E, prior)
        self.eta, self.share = eta, share

    def feedback(self, g1, g2):
        x = logit(np.clip(self.phi, 0.01, 0.99)) + self.eta * (g2 - g1)
        p = expit(x)
        self.phi = np.clip(p * (1 - self.share) + (1 - p) * self.share, 0.01, 0.99)


def make(spec, E, epoch=5):
    """spec: number (fixed phi) or dict(kind=..., **parameters)."""
    if not isinstance(spec, dict):
        return Fixed(E, spec)
    s = dict(spec)
    k = s.pop("kind")
    return Bayes(E, epoch=epoch, **s) if k == "bayes" else Switch(E, **s) if k == "switch" else Hedge(E, **s)
