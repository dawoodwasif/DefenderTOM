"""DECEPT-RL (AttackGraphEnv). The environment, its observations and its attackers are used as published.

Transferable part: the opponent model. Hypotheses are intent (heads for the goal or wanders) x whether the
attacker acts on decoys it can see. phi_t is the posterior of the second factor given the moves seen so far.
Environment-specific part: here decoys are visible to the attacker, so awareness is certain (a = 1) and the
one-step utility U = r (1 - phi a) would never place a second-order decoy. The value of a decoy is what it
does to the attacker's route. All planners therefore share one exact finite-horizon planner over (attacker
position, decoy set) with the environment's published rewards. Methods differ only in the opponent model:
    P(move | s) = sum_intent b(intent) [(1 - phi) P(move | s, intent, ignores decoys) + phi P(move | s, intent, avoids decoys)].
The simulator's `info["attacker_policy"]` and `cfg.attacker_policy` are never read here.
"""
import sys

import numpy as np

from .common import ROOT, Phi

PLAN = {"k0": "No opponent model (K=0)", "k1": "Fixed K=1", "k2": "Fixed K=2", "kH": "phi fixed at 0.5", "kA": "Adaptive DefenderToM"}
NOISE = 0.02        # share of moves the opponent model leaves unexplained


def load(path=None):
    p = str(path or ROOT / "external" / "decept_rl")
    if p not in sys.path:
        sys.path.insert(0, p)
    from src.defenders.baselines import defender_degree_greedy, defender_random_action
    from src.envs.attack_graph_env import AttackGraphEnv, EnvConfig
    return AttackGraphEnv, EnvConfig, defender_degree_greedy, defender_random_action


class Planner:
    """Exact planner on the public graph. `obs` is the environment's own observation vector."""

    def __init__(self, G, goal, cfg, method, keep=1.0):
        import networkx as nx
        self.n, self.goal, self.cfg, self.m = G.number_of_nodes(), goal, cfg, method
        n = self.n
        self.d = np.array([nx.shortest_path_length(G, i, goal) for i in range(n)], float)
        A = np.zeros((n, n), bool)
        for a, b in G.edges():
            A[a, b] = A[b, a] = True
        self.A = A
        self.nodes = [i for i in range(n) if i != goal]
        self.bit = {v: i for i, v in enumerate(self.nodes)}
        M = 1 << len(self.nodes)
        dec = np.zeros((M, n), bool)
        for v, i in self.bit.items():
            dec[:, v] = (np.arange(M) >> i) & 1
        self.dec = dec
        self.P = {(g, s): self._moves(g, s) for g in (0, 1) for s in (0, 1)}      # (goal seeking, acts on decoys)
        self.b = {0: 0.5, 1: 0.5}                                                 # P(goal seeking)
        self.phi_ = Phi(0.5, keep)
        self.last = None

    def _moves(self, goal_seeking, acts):
        """[mask, pos, next]. Ties are split evenly: the released code's tie-breaking order is not used as a clue."""
        n, M = self.n, len(self.dec)
        A = np.broadcast_to(self.A, (M, n, n))
        if goal_seeking:
            s = np.where(A, self.d[None, None, :] + (10.0 * self.dec[:, None, :] if acts else 0), np.inf)
            best = s <= s.min(2, keepdims=True)
            q = (best & A).astype(np.float32)
        else:
            q = A.astype(np.float32)
            if acts:
                free = A & ~self.dec[:, None, :]
                q = np.where(free.any(2, keepdims=True), free, A).astype(np.float32)
        q /= q.sum(2, keepdims=True)
        return (1 - NOISE) * q + NOISE * (self.A / self.A.sum(1, keepdims=True)).astype(np.float32)[None]

    @property
    def phi(self):
        return {"k0": 0.0, "k1": 0.0, "k2": 1.0, "kH": 0.5}.get(self.m, self.phi_.phi)

    def model(self):
        if self.m == "k0":
            return self.P[0, 0]
        f = self.phi
        return sum(self.b[g] * ((1 - f) * self.P[g, 0] + f * self.P[g, 1]) for g in (0, 1) if self.b[g] > 0)

    def observe(self, obs):
        n = self.n
        pos = int(np.argmax(obs[3 * n:4 * n]))
        mask = sum(1 << self.bit[v] for v in self.nodes if obs[n + v] > 0.5)
        if self.last is not None:
            p0 = self.last                                  # `mask` holds the decoy placed before this move
            L = {k: float(P[mask, p0, pos]) for k, P in self.P.items()}
            f = self.phi
            l1, l0 = (sum(self.b[g] * L[g, s] for g in (0, 1)) for s in (1, 0))
            post = {g: self.b[g] * ((1 - f) * L[g, 0] + f * L[g, 1]) for g in (0, 1)}
            z = sum(post.values())
            self.b = {g: max(0.01, min(0.99, x / z)) for g, x in post.items()}
            if self.m == "kA":
                self.phi_.update(l1, l0)
        self.last = pos
        self.state = mask, pos, int(round(obs[4 * n] * self.cfg.horizon))

    def act(self, obs):
        self.observe(obs)
        mask, pos, t = self.state
        c, P, n = self.cfg, self.model(), self.n
        M = len(self.dec)
        step = c.step_alive_reward + 0.1 * (self.d[None, :] - self.d[:, None])            # [pos, next]
        caught = self.dec[:, None, :]
        at_goal = (np.arange(n) == self.goal)[None, None, :]
        base = (P * (step[None] + np.where(caught, c.detect_reward, np.where(at_goal, -c.compromise_penalty, 0.0)))).sum(2)
        go = P * ~(caught | at_goal)
        idx = np.arange(M)
        V = np.zeros((M, n), np.float32)
        for _ in range(c.horizon - t):
            Q = base + np.einsum("mij,mj->mi", go, V)
            best = Q.copy()
            for v, i in self.bit.items():
                q = np.where((idx >> i & 1)[:, None], -np.inf, Q[idx | 1 << i] - c.decoy_cost)
                np.maximum(best, q, out=best)
            V, last = best, Q
        q = {0: last[mask, pos]}
        for v, i in self.bit.items():
            if not mask >> i & 1:
                q[v + 1] = last[mask | 1 << i, pos] - c.decoy_cost
        top = max(q.values())
        return min(a for a, x in q.items() if x >= top - 1e-6)


def episode(opponent, method, seed, keep=1.0, ppo=None):
    Env, Cfg, degree, rand = load()
    env = Env(Cfg(n_nodes=12, horizon=30, seed=seed, attacker_policy=opponent))
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng([seed, 9])
    plan = Planner(env.G, env.goal_node, env.cfg, method, keep) if method in PLAN else None
    ret, n_dec, phis, informative, done = 0.0, 0, [], 0, False
    while not done:
        if method == "none":
            a = 0
        elif method == "random":
            a = rand(env, rng)
        elif method == "degree":
            a = degree(env)
        elif plan:
            a = plan.act(obs)
            phis.append(round(plan.phi, 4))
        else:
            a = int(ppo[method].predict(obs, deterministic=True)[0])
        before = int(env.is_decoy.sum())
        obs, r, term, trunc, info = env.step(int(a))
        n_dec += int(env.is_decoy.sum()) - before
        ret += float(r)
        done = term or trunc
    if plan:
        plan.observe(obs)
        phis.append(round(plan.phi, 4))
    caught = bool(env.is_decoy[env.attacker_pos])
    out = dict(ret=ret, detected=int(caught), goal=int(env.attacker_pos == env.goal_node), decoys=n_dec, steps=env.t)
    return out, ({"kA": phis} if method == "kA" else {}), (round(plan.b[1], 4) if plan else None)
