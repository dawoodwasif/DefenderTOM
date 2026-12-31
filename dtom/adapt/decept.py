"""DECEPT-RL with any phi policy. Same simulator, attackers and planner as dtom.ext.decept, but the dynamic programme
only visits decoy sets that contain the current one, which gives the same action in less time (tested).

`horizon` and `decoy_cost` are fields of the released EnvConfig. Values other than 30 and 0.2 are extensions."""
import numpy as np

from ..ext import decept as v2
from ..ext.common import Phi  # noqa: F401
from . import estimators as est

try:
    from numba import njit
except ImportError:                 # same result, slower
    def njit(*a, **k):
        return lambda f: f


@njit(cache=True)
def _plan(base, go, nxt, cost, T, A):
    """Finite-horizon dynamic programme over (decoy set, position). nxt[m, j]: set after placing decoy j (m itself if it is there)."""
    M, n = base.shape
    V, Q = np.zeros((M, n)), np.zeros((M, n))
    adj, deg = np.zeros((n, n), np.int64), np.zeros(n, np.int64)
    for a in range(n):
        for b in range(n):
            if A[a, b]:
                adj[a, deg[a]] = b
                deg[a] += 1
    for _ in range(T):
        for m in range(M):
            for a in range(n):
                x = base[m, a]
                for i in range(deg[a]):
                    b = adj[a, i]
                    x += go[m, a, b] * V[m, b]
                Q[m, a] = x
        V[:] = Q
        for m in range(M):
            for j in range(nxt.shape[1]):
                k = nxt[m, j]
                if k != m:
                    for a in range(n):
                        y = Q[k, a] - cost
                        if y > V[m, a]:
                            V[m, a] = y
    return Q


class Planner(v2.Planner):
    def __init__(self, G, goal, cfg, spec, truth=None, delay=0, prior=0.5):
        super().__init__(G, goal, cfg, "kA")
        self.truth, self.delay, self.prior, self.k = truth, delay, prior, 0
        self.e = est.make(spec, 1, 1) if spec != "truth" else None
        self.pc = np.array([bin(i).count("1") for i in range(len(self.dec))])

    @property
    def phi(self):
        if getattr(self, "e", None) is None:
            return self.truth if self.k > self.delay else self.prior        # k counts observed positions, the start included
        return float(self.e.phi[0])

    def observe(self, obs):
        self.k += 1
        n = self.n
        pos = int(np.argmax(obs[3 * n:4 * n]))
        mask = sum(1 << self.bit[v] for v in self.nodes if obs[n + v] > 0.5)
        if self.last is not None:
            L = {k: float(P[mask, self.last, pos]) for k, P in self.P.items()}
            f = self.phi
            l1, l0 = (sum(self.b[g] * L[g, s] for g in (0, 1)) for s in (1, 0))
            post = {g: self.b[g] * ((1 - f) * L[g, 0] + f * L[g, 1]) for g in (0, 1)}
            z = sum(post.values())
            self.b = {g: max(0.01, min(0.99, x / z)) for g, x in post.items()}
            if self.e is not None:
                self.e.step(np.array([np.log(max(l1, 1e-9)) - np.log(max(l0, 1e-9))]))
        self.last = pos
        self.state = mask, pos, int(round(obs[4 * n] * self.cfg.horizon))

    def values(self, phi):
        """Value of every action now if the opponent model holds with this phi."""
        mask, pos, t = self.state
        c, n = self.cfg, self.n
        idx = np.flatnonzero((np.arange(len(self.dec)) & mask) == mask)     # supersets of the current decoy set
        at = np.full(len(self.dec), -1)
        at[idx] = np.arange(len(idx))
        P = sum(self.b[g] * ((1 - phi) * self.P[g, 0][idx].astype(float) + phi * self.P[g, 1][idx]) for g in (0, 1))
        step = c.step_alive_reward + 0.1 * (self.d[None, :] - self.d[:, None])
        caught = self.dec[idx][:, None, :]
        goal = (np.arange(n) == self.goal)[None, None, :]
        base = (P * (step[None] + np.where(caught, c.detect_reward, np.where(goal, -c.compromise_penalty, 0.0)))).sum(2)
        go = P * ~(caught | goal)
        free = [(v, i) for v, i in self.bit.items() if not mask >> i & 1]
        nxt = np.stack([at[idx | 1 << i] for _, i in free], 1) if free else np.zeros((len(idx), 0), int)      # itself if already placed
        Q = _plan(base, go, nxt, c.decoy_cost, c.horizon - t, self.A)
        q = {0: Q[0, pos]}                                                  # idx[0] is the current set itself
        for v, i in free:
            q[v + 1] = Q[at[mask | 1 << i], pos] - c.decoy_cost
        return q

    @staticmethod
    def best(q):
        top = max(q.values())
        return min(a for a, x in q.items() if x >= top - 1e-6)

    def act(self, obs):
        self.observe(obs)
        return self.best(self.values(self.phi))


def episode(opponent, spec, seed, horizon=30, decoy_cost=0.2, delay=0, prior=0.5, probe=False):
    """spec: phi (number), an estimator dict, or "truth" (privileged: the released attacker's phi, known after `delay` moves).

    probe: also record, on this same history, what phi = 0, 0.5 and 1 would choose, and the value of each step."""
    Env, Cfg, _, _ = v2.load()
    env = Env(Cfg(n_nodes=12, horizon=horizon, seed=seed, attacker_policy=opponent, decoy_cost=decoy_cost))
    obs, _ = env.reset(seed=seed)
    z = float(opponent == "stealthy")
    p = Planner(env.G, env.goal_node, env.cfg, spec, z, delay, prior)
    ret, phis, rows, rew, done = 0.0, [], [], [], False
    while not done:
        a = p.act(obs)
        phis.append(round(p.phi, 4))
        if probe:
            q0, qh, q1 = (p.values(f) for f in (0.0, 0.5, 1.0))
            qz = q1 if z else q0
            b0, bh, b1 = p.best(q0), p.best(qh), p.best(q1)
            rows.append(dict(k=int(b0 != b1), h=int(a != bh), stake=float(max(qz.values()) - qz[bh]), stake_a=float(max(qz.values()) - qz[a]),
                             swing=float(max(qz.values()) - min(qz[b0], qz[b1]))))
        obs, r, term, trunc, _ = env.step(int(a))
        ret += float(r)
        rew.append(float(r))
        done = term or trunc
    p.observe(obs)
    phis.append(round(p.phi, 4))
    out = dict(ret=ret, detected=int(env.is_decoy[env.attacker_pos]), goal=int(env.attacker_pos == env.goal_node), decoys=int(env.is_decoy.sum()), steps=env.t)
    return out, phis, rows, rew
