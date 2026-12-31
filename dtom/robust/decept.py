"""DECEPT-RL with a learned opponent model. The environment and its three attackers are used as released.

Learned part: the move distributions P(next node | node, decoy set) of the planner, which v2 and v3 wrote down from the
released attacker rules. Here a multinomial logit per training opponent is fitted to observed moves (position, neighbours, visible
decoys, distance to the goal: all in the environment's own observation and public graph). Training label: which released
agent was running. "Acts on decoys" = the agent called stealthy. The planner, the phi estimator and the rewards are unchanged.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dtom" / "ext"))
from ..adapt import decept as D  # noqa: E402
from ..ext import decept as v2  # noqa: E402

FILE = ROOT / "models" / "decept" / "learned_moves.json"
AG = ("shortest", "random", "stealthy")


def features(d, decoy, a, nb, goal):
    """One row per neighbour: closer, farther, decoy, decoy and closer, goal."""
    s = d[nb] - d[a]
    return np.stack([s < 0, s > 0, decoy[nb], decoy[nb] & (s < 0), nb == goal], 1).astype(float)


def collect(seeds, agent):
    """Moves of one agent while decoys are placed at random."""
    import networkx as nx
    Env, Cfg, _, _ = v2.load()
    out = []
    for s in seeds:
        env = Env(Cfg(n_nodes=12, horizon=30, seed=s, attacker_policy=agent))
        obs, _ = env.reset(seed=s)
        rng, n, g = np.random.default_rng([s, 21]), 12, env.goal_node
        d = np.array([nx.shortest_path_length(env.G, i, g) for i in range(n)], float)
        done = False
        while not done:
            a = int(np.argmax(obs[3 * n:4 * n]))
            free = [v for v in range(n) if v != g and obs[n + v] < 0.5]
            obs, _, te, tr, _ = env.step(int(rng.choice(free)) + 1 if free and rng.random() < 0.3 else 0)
            b, dec = int(np.argmax(obs[3 * n:4 * n])), obs[n:2 * n] > 0.5
            nb = np.array(sorted(env.G.neighbors(a)))
            if b in nb:
                out.append((features(d, dec, a, nb, g), int(np.flatnonzero(nb == b)[0])))
            done = te or tr
    return out


def fit(rows, ridge=1e-3):
    from scipy.optimize import minimize
    m = max(len(x) for x, _ in rows)
    X, M = np.zeros((len(rows), m, 5)), np.zeros((len(rows), m), bool)
    y = np.array([j for _, j in rows])
    for i, (x, _) in enumerate(rows):
        X[i, :len(x)], M[i, :len(x)] = x, True
    def f(w):
        s = np.where(M, X @ w, -np.inf)
        s = s - s.max(1, keepdims=True)
        q = np.exp(s)
        z = q.sum(1, keepdims=True)
        q /= z
        r = np.arange(len(y))
        return -(s[r, y] - np.log(z[:, 0])).mean() + ridge * w @ w, -(X[r, y] - (q[..., None] * X).sum(1)).mean(0) + 2 * ridge * w
    r = minimize(f, np.zeros(5), jac=True, method="L-BFGS-B")
    return r.x, r.fun


class Planner(D.Planner):
    """The v3 planner; only the table of move probabilities comes from the learned model."""
    W = None

    def _moves(self, goal_seeking, acts):
        if Planner.W is None:
            Planner.W = {k: np.array(v["w"]) for k, v in json.loads(FILE.read_text())["agents"].items()}
        w = self.W["stealthy" if acts else "shortest" if goal_seeking else "random"]        # no training agent wanders and avoids decoys
        s = self.d[None, :] - self.d[:, None]
        dec = self.dec[:, None, :].astype(float)
        u = w[0] * (s < 0) + w[1] * (s > 0) + w[4] * (np.arange(self.n) == self.goal)[None, :]
        u = np.where(self.A, u, -np.inf)[None] + dec * (w[2] + w[3] * (s < 0)[None])
        q = np.exp(u - u.max(2, keepdims=True))
        q /= q.sum(2, keepdims=True)
        return ((1 - v2.NOISE) * q + v2.NOISE * (self.A / self.A.sum(1, keepdims=True))[None]).astype(np.float32)


def episode(source, *a, **k):
    """source: rules (released attacker rules, v3) or learned."""
    old = D.Planner
    D.Planner = Planner if source == "learned" else old
    try:
        return D.episode(*a, **k)
    finally:
        D.Planner = old


def main():
    r = {}
    for i, ag in enumerate(AG):
        tr, va = collect(range(2_000_000 + 10_000 * i, 2_000_300 + 10_000 * i), ag), collect(range(2_100_000 + 10_000 * i, 2_100_100 + 10_000 * i), ag)
        w, ll = fit(tr)
        X = [x @ w for x, _ in va]
        vl = -np.mean([s[j] - np.log(np.exp(s).sum()) for s, (_, j) in zip(X, va)])
        r[ag] = dict(w=[round(float(x), 4) for x in w], moves=len(tr), train_loss=round(float(ll), 4), validation_loss=round(float(vl), 4), uniform_loss=round(float(np.mean([np.log(len(x)) for x, _ in va])), 4))
        print(ag, r[ag])
    FILE.write_text(json.dumps(dict(features=["closer", "farther", "decoy", "decoy and closer", "goal"], agents=r), indent=1))


if __name__ == "__main__":
    main()
