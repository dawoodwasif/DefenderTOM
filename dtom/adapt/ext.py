"""GT-Engage and YAWNING TITAN with any phi policy, on top of the unchanged v2 adapters."""
import random

import numpy as np

from ..ext import gte as G
from . import estimators as est


class Adapt:
    """Gives the v2 planners (which call .update(like1, like0) and read .phi) any estimator of dtom.adapt.estimators."""

    def __init__(self, spec):
        self.e = est.make(spec, 1, 1)

    def update(self, l1, l0):
        self.e.step(np.array([np.log(max(l1, 1e-9)) - np.log(max(l0, 1e-9))]))

    @property
    def phi(self):
        return float(self.e.phi[0])


# ------------------------------------------------------------- GT-Engage
class Planner(G.Planner):
    def __init__(self, native, spec, seed, force=None, probe=False):
        super().__init__(native, "kA" if spec != "k1" else "k1", seed)
        self.est.phi_ = Adapt(spec if spec != "k1" else 0.0)
        self.force, self.probe, self.rows, self.took = force or {}, probe, [], []

    def choose_action(self, env, beliefs, last_attacker, t):
        e = G.own_state(env)
        self.est.saw_attack(e, last_attacker)
        gain = self.c["gain"][G.ACT.index(last_attacker)]
        st = self.rng.bit_generator.state
        def score(f, k1=False):
            self.rng.bit_generator.state = st                       # common random numbers for every phi
            m, self.m = self.m, "k1" if k1 else "kA"
            q = gain if t == G.T - 1 else gain + self.future(e, t, f)
            self.m = m
            return np.round(q, 9)
        q = score(self.phi, self.m == "k1")
        i = int(np.argmax(q))
        if self.probe:
            r = dict(t=t, phi=self.phi, take=i)
            for nm, f, k in (("k1", 0.0, True), ("0", 0.0, False), ("half", 0.5, False), ("k2", 1.0, False)):
                x = score(f, k)
                r[nm] = int(np.argmax(x))
                s = np.sort(x)[::-1]
                r[nm + "_margin"] = float(s[0] - s[1])
            self.rows.append(r)
        i = self.force.get(t, i)
        self.took.append(i)
        self.est.did(e, i)
        return self.c["subs"][i]


def gte_episode(spec, seed, force=None, probe=False):
    c = G.load()
    a, d, v = G.sample(seed)
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    g = c["Game"](a, d, v, G.T)
    g.defender = Planner(g.defender, spec, seed, force, probe)
    B = c["bank"][[c["index"][tuple(a[k] for k in c["keys"])]]]
    sens = 0
    for t in range(G.T):
        e, p = G.own_state(g.env), g.p_honey
        sens = max(sens, int(G.totals(B, *e, np.array([p]), t).argmax() != G.totals(B, *e, np.array([0.0]), t).argmax()))
        if not g.step():
            break
    return dict(U_D=g.defender.U_D_global, steps=len(g.U_D_step), sens=sens, phi=float(g.defender.est.phi_.phi)), g.defender.rows


# ------------------------------------------------------------- YAWNING TITAN
def yt_episode(ctx, spec, seed):
    from ..ext import yt
    class P(yt.Planner):
        def __init__(self, model, method, keep=1.0):
            super().__init__(model, "kA", keep)
            self.phi_ = Adapt(spec)
    old, yt.Planner = yt.Planner, P
    try:
        r, phi = yt.episode(ctx, "kA", seed, 1.0)
    finally:
        yt.Planner = old
    return r, phi["kA"]
