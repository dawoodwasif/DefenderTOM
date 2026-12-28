"""YAWNING TITAN, published minimal game mode with the decoy action.

What a decoy does here: the next attack on that node fails, and then the decoy is gone. The released red agent
picks its target by node degree among reachable clean nodes and has no belief about decoys at all, so phi = 0 by
construction. The environment tests decoy allocation and adaptive restraint, not second-order reasoning.

Transferable part: the first-order forecast of the next target, r(h), and phi_t from the targets seen.
Environment-specific part: actions are scan, restore(node) and decoy(node), and all planners share one
finite-horizon dynamic program over (compromised nodes, live decoys). Its cost is the repository's ground-truth
score: at each step, the larger of the mid-step and end-of-step number of compromised nodes. Methods differ only in
    P(target | s) = (1 - phi) P(target | s, ignores decoys) + phi P(target | s, avoids decoyed nodes if it can).
Both parts of the state are in the published observation vector. In the published game mode the defender sees
every compromise and every vulnerability score (a live decoy shows as vulnerability 0).
In the released Blue_Red order, step() returns the observation taken before the defender's action, so what the
defender sees is one step old. This is left as it is for every method: planners predict the missing step
from their own last action and their opponent model, and choose the action with the best expected value.
"""
import json
import random
import sys

import numpy as np

from .common import Phi

PLAN = {"k0": "No opponent model (K=0)", "k1": "Fixed K=1", "k2": "Fixed K=2", "kH": "phi fixed at 0.5", "kA": "Adaptive DefenderToM"}
IDLE, NOISE, L = 0.1, 0.02, 6
GAMMA = 0.99
_POL = {}


class Model:
    """Public rules on the first L nodes from the entry. Deeper compromises are restored first (see act)."""

    def __init__(self, names, adj, entry, vuln, order):
        self.names, self.order = names, order
        n = len(names)
        self.n, self.k = n, min(n, L)
        self.adj, self.entry, self.vuln = adj, entry, vuln
        k = self.k
        S = 1 << (2 * k)
        st = np.arange(S)
        self.comp, self.dec = np.zeros((S, k), bool), np.zeros((S, k), bool)
        for i in range(k):
            self.comp[:, i], self.dec[:, i] = st >> i & 1, st >> (k + i) & 1
        reach = (self.comp @ adj[:k, :k].astype(int) > 0) | np.isin(np.arange(k), entry)
        self.can = reach & ~self.comp
        self.deg = adj.sum(1)[:k].astype(float)
        # red outcomes: target i -> next state and chance that the attack succeeds
        self.hit = np.zeros((S, k), int)
        for i in range(k):
            self.hit[:, i] = np.where(self.dec[:, i], st & ~(1 << (k + i)), st | 1 << i)
        self.ok = np.where(self.dec, 1.0, np.broadcast_to(vuln[:k], (S, k)))
        # blue actions: 0 scan, 1+i restore i, 1+k+i decoy i
        self.act = np.zeros((2 * k + 1, S), int)
        self.act[0] = st
        for i in range(k):
            self.act[1 + i] = st & ~(1 << i) & ~(1 << (k + i))
            self.act[1 + k + i] = st | 1 << (k + i)
        self.cost = self.comp.sum(1).astype(float)
        self.P = [self.targets(0.0), self.targets(1.0)]

    def targets(self, phi, uniform=False):
        """[state, target] attack distribution; the rest of the mass is the released idle rate."""
        def norm(w):
            s = w.sum(1, keepdims=True)
            return np.divide(w, s, out=np.zeros_like(w), where=s > 0)
        if uniform:
            return (1 - IDLE) * norm((~self.comp).astype(float))
        w = self.can * self.deg
        p0 = norm(w)
        free = w * ~self.dec
        p1 = np.where(free.sum(1, keepdims=True) > 0, norm(free), p0)
        u = norm(self.can.astype(float))
        return (1 - IDLE) * ((1 - NOISE) * ((1 - phi) * p0 + phi * p1) + NOISE * u)

    def after_red(self, P, V):
        """Expected V after red's move, from every state."""
        go = P * self.ok
        return (go * V[self.hit]).sum(1) + (1 - go.sum(1)) * V

    def solve(self, phi, uniform=False, T=100):
        """Discounted finite-horizon plan (stationary after T sweeps)."""
        P, V = self.targets(phi, uniform), np.zeros(len(self.cost))
        c = self.cost
        for _ in range(T):
            if self.order == "Blue_Red":           # cost = max(after blue, after red) = after red, since red only adds
                W = self.after_red(P, c + GAMMA * V)
                Q = W[self.act]
            else:                                  # red moves first, then blue's committed action; cost = max(after red, after blue) = after red
                Q = np.stack([self.after_red(P, c + GAMMA * V[a]) for a in self.act])
            V = Q.min(0)
        return Q

    def likelihood(self, s, a, s2, phi):
        """P(next state | state, own action) if red ignores (phi = 0) or avoids (phi = 1) decoys."""
        P = self.P[int(phi)]
        if self.order == "Blue_Red":
            return self.red(self.act[a, s], P).get(s2, 0.0)
        return sum(p for y, p in self.red(s, P).items() if self.act[a, y] == s2)

    def red(self, x, P):
        """Next states after red's move from state x, with probabilities."""
        out = {}
        for i in range(self.k):
            p = P[x, i] * self.ok[x, i]
            if p > 0:
                out[self.hit[x, i]] = out.get(self.hit[x, i], 0) + p
        out[x] = out.get(x, 0) + 1 - sum(out.values())
        return out


class Planner:
    def __init__(self, model, method, keep=1.0):
        self.mod, self.m, self.phi_ = model, method, Phi(0.5, keep)
        self.seen, self.acts = [], []           # observed states and own actions (index), oldest first
        self.lag = model.order == "Blue_Red"
        self.informative = 0

    @property
    def phi(self):
        return {"k0": 0.0, "k1": 0.0, "k2": 1.0, "kH": 0.5}.get(self.m, self.phi_.phi)

    def state(self, obs):
        """(compromised, decoyed) per node from the published observation vector."""
        n = self.mod.n
        comp, vul = obs[n * n + n:n * n + 2 * n], obs[n * n + 2 * n:n * n + 3 * n]
        return comp > 0.5, (vul == 0) & (self.mod.vuln > 0)

    def act(self, obs):
        M, k = self.mod, self.mod.k
        comp, dec = self.state(obs)
        s = sum(1 << i for i in range(k) if comp[i]) + sum(1 << (k + i) for i in range(k) if dec[i])
        t, d = len(self.acts), int(self.lag)
        # The transition that has just become visible: with lag 1 it is the one before the last action.
        i = t - 1 - d
        if self.m == "kA" and i >= 0 and self.acts[i] is not None and not any(comp[k:]):
            l1, l0 = (M.likelihood(self.seen[i + d], self.acts[i], s, f) for f in (1.0, 0.0))
            if l1 > 0 and l0 > 0:
                self.informative += abs(l1 - l0) > 1e-9
                self.phi_.update(l1, l0)
        self.seen.append(s)
        deep = [i for i in range(k, M.n) if comp[i]]
        if deep:
            self.acts.append(None)
            return ("restore", deep[-1])
        f = round(self.phi * 20) / 20
        key = (id(M), self.m == "k0", f)
        if key not in _POL:
            _POL[key] = M.solve(f, self.m == "k0")
        now = {s: 1.0}
        if self.lag and t and self.acts[-1] is not None:
            now = M.red(M.act[self.acts[-1], s], M.targets(f, self.m == "k0"))
        a = int(np.argmin(np.round(sum(p * _POL[key][:, x] for x, p in now.items()), 9)))
        self.acts.append(a)
        return ("scan", None) if a == 0 else (("restore", a - 1) if a <= k else ("decoy", a - 1 - k))


def setup(shape, n, order):
    from yt_env import make
    env = make(shape, n, order)
    ni = env.network_interface
    nodes = list(ni.current_graph.get_nodes())
    num = {x: i for i, x in enumerate(sorted(nodes))}                     # the released action encoding sorts nodes
    adj = np.array(ni.adj_matrix, int)[:len(nodes), :len(nodes)]
    vul = np.array([float(x.vulnerability_score) for x in nodes])
    p_ok = np.array([1.0 if v == 1 else (np.arange(101) < v * 100).mean() for v in vul])          # attack_node: score > randint(0, 100)
    mod = Model([x.name for x in nodes], adj, [i for i, x in enumerate(nodes) if x.entry_node], p_ok, order)
    enc = {"restore": [1 + 2 * num[x] for x in nodes], "decoy": [2 + 2 * num[x] for x in nodes]}
    return env, mod, enc


def episode(ctx, method, seed, keep=1.0, ppo=None):
    env, M, enc = ctx
    rng = random.Random(seed * 7 + 1)
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    obs, done = np.asarray(env.reset(), float), False
    pl = Planner(M, method, keep) if method in PLAN else None
    gt, end, clean, ret, phis, use = 0.0, 0, 0, 0.0, [], dict(scan=0, restore=0, decoy=0)
    n = M.n
    obs = obs.flatten()
    while not done:
        comp = obs[n * n + n:n * n + 2 * n] > 0.5
        if method.startswith("ppo"):
            a = int(ppo.predict(obs, deterministic=True)[0])
        elif method == "random":
            a = rng.randrange(2 * n + 1)
        else:
            if pl:
                x = pl.act(obs)
                phis.append(round(pl.phi, 4))
            elif method == "none":
                x = ("scan", None)
            else:                                                          # "react": restore a compromised node, else decoy the entry node
                x = ("restore", int(np.argmax(comp))) if comp.any() else ("decoy", M.entry[0])
            a = 0 if x[1] is None else enc[x[0]][x[1]]
        use["scan" if a == 0 else ("restore" if a % 2 else "decoy")] += 1
        obs, r, done, note = env.step(a)
        obs = np.asarray(obs, float)
        e = sum(note["end_state"].values())
        gt -= max(sum(note["mid_step_info"]["mid_step"]["mid_state_compromised"].values()), e)
        end, clean, ret = end + e, clean + (e == 0), ret + r
    return dict(gt=gt, end_comp=end / 100, clean=clean / 100, native_return=ret, informative=pl.informative if pl else 0, **{f"n_{k}": v for k, v in use.items()}), \
        ({"kA": phis} if method == "kA" else {})


__all__ = ["episode", "setup", "Planner", "Model", "PLAN", "json", "sys"]
