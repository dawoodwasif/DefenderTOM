"""GT-Engage (CPD-GAME v3). Attackers, environment, signals, belief updates and payoffs are the released code.

The game's own state variable is the attacker's belief p = P(the asset is a honeypot): the second-order
quantity of this paper, held and updated inside the simulator. That makes it measurable, so estimates of it
can be scored, but a defender must not read it. The released defender does read it (Game.step passes the
true belief history to Defender.choose_action); it is run as published and marked as privileged, and a
second version receives our estimate instead.

Adapter. Transferable: (i) a Bayesian estimate of what kind of attacker this is and what it believes,
(ii) reasoning depth, (iii) phi_t, the posterior that suspicion drives the attacker's choices.
Environment-specific: the 46 MITRE Engage actions replace decoy placement, and value is the game's native
defender payoff, planned with a rollout to the horizon because an action's effect on suspicion only pays later.
All planners share the rollout and see the same things: their own state (S1, S2, sweetness, C), their own
past actions and the attacker's past actions. Depth changes only the opponent model:
    K=0  no opponent model: best native payoff for the current step
    K=1  attacker type inferred; it is taken to act as if the asset were real, and its suspicion is not tracked
    K=2  its suspicion p is tracked through the public belief dynamics, and it acts on p
    adaptive  p is tracked; with probability phi_t it acts on p, otherwise as if the asset were real
Unseen by all: attacker type, p, p_0, and the noise in the signals the attacker received.
"""
import math
import random
import sys

import numpy as np

from .common import ROOT, Phi

PLAN = {"k0": "No opponent model (K=0)", "k1": "Fixed K=1", "k2": "Fixed K=2", "kH": "phi fixed at 0.5", "kA": "Adaptive DefenderToM"}
T = 5
ACT = ["RECON", "TEST", "EXPLOIT", "STEALTH", "EXIT"]
_C = {}


def load(path=None):
    """Imports the released modules and tabulates public constants once."""
    if _C:
        return _C
    p = str(path or ROOT / "external" / "gt_engage")
    if p not in sys.path:
        sys.path.insert(0, p)
    import attacker as am
    import defender as dm
    import game as gm
    import main as mm
    import mitre_effects as me
    d = ROOT / "external" / "gt_engage"
    A, D, V = mm.load_attackers(d / mm.ATTACKER_FILE), mm.load_defenders(d / mm.DEFENDER_FILE), mm.load_environments(d / mm.ENVIRONMENT_FILE)
    seen, bank = {}, []
    keys = ("mot", "skill", "knowl", "auto", "att", "risk", "affil")          # `obj` never enters the attacker's utility
    for a in A:
        k = tuple(a[x] for x in keys)
        if k not in seen:
            seen[k] = len(bank)
            x = am.Attacker(0, *k, "x")
            bank.append([x.lambda_dec, x.c_T, *(x.c_action[y] for y in ACT[:4]), x.C_det, x.delta, x.exploration_rate, x.risk_aversion,
                         x._skill_table(x.skill)["Pr_comp_base"]])
    subs = [(m, s) for m, ss in me.MITRE_ACTIONS.items() for s in ss]
    z = dict(dS1=0.0, dS2=0.0, dSw=0.0, dC=0.0)
    eff, sig, tag, cost = [], [], [], []
    for m, s in subs:
        g = me.MITRE_ENV_EFFECTS.get(m)
        e = g["sub"].get(s, g["baseline"]) if g else z
        eff.append([e[k] for k in z])
        x = me.MITRE_SIGNAL_EFFECTS.get(m, {})
        b, q = x.get("baseline", {}), x.get("sub", {}).get(s, {})
        sig.append([b.get(k, 0) + q.get(k, 0) for k in ("latency", "jitter", "banner_consistency")])
        md = me.MITRE_META.get((m, s), {"cost": 2.0, "tag": "general", "risk": "medium"})
        tag.append(md["tag"])
        cost.append(0.3 * md["cost"] + {"low": 0.1, "medium": 0.25, "high": 0.6}[md["risk"]])
    bon = {"EXPLOIT": dict(monitoring=1.5, manipulation=1.5, deception=1.5, analysis=0.7, intel=0.7),
           "RECON": dict(deception=1.2, intel=1.2, analysis=1.2, monitoring=0.4), "STEALTH": dict(monitoring=1.0, analysis=1.0), "EXIT": {}}
    bon["TEST"] = bon["RECON"]
    gain = np.array([[bon[a].get(t, 0.0) - c for t, c in zip(tag, cost)] for a in ACT])          # [attacker action, defender action]
    _C.update(A=A, D=D, V=V, Game=gm.Game, Defender=dm.Defender, bank=np.array(bank), index=seen, keys=keys, subs=subs, eff=np.array(eff),
              sig=np.array(sig), tag=tag, gain=gain, actions=me.MITRE_ACTIONS, game=gm)
    return _C


def totals(B, S1, S2, sw, C, rho, p, t):
    """The attacker's decision values, vectorised over attackers (rows of B). Checked against Attacker.choose_action in tests."""
    lam, cT, cR, cTe, cE, cS, Cd, dl, ex, ra, pc = B.T
    V = np.clip(2.0 * (0.5 + 0.3 * S1 + 0.2 * S2), 0, 10)
    H = np.clip(2.0 * (0.4 + 0.8 * C) + 1.5 * sw / 10.0, 0, 8)
    trap = np.clip(0.15 + 0.5 * C + 0.3 * np.minimum(1, rho / 5.0), 0, 1)
    ef, kd = 0.5 + 0.5 * C, Cd * (0.3 + 0.3 * ra)
    early, mid, sus = t <= 2, 3 <= t <= 5, p >= 0.5
    def fut(pn, bp):
        return dl * ((1 - pn) * V * np.clip(pc + bp, 0, 0.95) - pn * 1.5)
    bon = 1.5 * ex * early + 0.8 * ex * mid
    r = p * 0.6 * H * (1 - trap) - cT - cR - kd * np.clip(0.08 * ef, 0, 1) + fut(0.65 * p + 0.35 * 0.4, 0.18) + bon + sus * 0.8 * (0.5 + ex)
    e = p * 0.9 * H * (1 - trap) - cT - cTe - kd * np.clip(0.15 * ef, 0, 1) + fut(0.55 * p + 0.45 * 0.35, 0.28) + bon
    x = ((1 - p) * V * np.clip(pc * (0.5 + 0.04 * sw), 0, 0.95) + p * (H * (0.5 - trap) - lam * rho * trap) - cT - cE
         - kd * np.clip(0.55 * ef * (1 + 0.5 * p), 0, 1) + fut(np.minimum(1, 0.7 * p + 0.2), 0.0) - (1 - ex) * early - sus * 1.5 * (0.5 + ra))
    s = -0.15 * p * lam * rho * trap - cT - cS - kd * np.clip(0.03 * ef, 0, 1) + fut(0.9 * p, -0.05) + 0.8 * ex * mid + sus * 0.8 * (0.5 + ex)
    q = np.broadcast_to(-(3.0 + 0.5 * Cd) - 5.0 * (t < 6), r.shape)
    return np.stack([r, e, x, s, q])


def choice(B, env, p, t):
    """Action probabilities [action, attacker], with the released epsilon-greedy exploration."""
    U = totals(B, *env, p, t)
    eps = np.clip(0.05 + 0.05 * B[:, 8], 0.02, 0.10)
    P = np.broadcast_to(eps / 5, U.shape).copy()
    np.put_along_axis(P, U.argmax(0)[None], np.take_along_axis(P, U.argmax(0)[None], 0) + (1 - eps), 0)
    return P


def move_p(p, C, lat, jit, ban, sweet):
    """The released belief update (signals.update_attacker_belief), vectorised."""
    g = lambda x, m, s: np.exp(-0.5 * ((x - m) / s) ** 2) / (s * math.sqrt(2 * math.pi))  # noqa: E731
    bad = 1 - ban > 0.5
    real = np.maximum(g(lat, 0.10, 0.5) * g(jit, 0.02, 0.10) * np.where(bad, 0.5, 0.8) * np.where(sweet > 0.8, 0.3, 0.7), 1e-9)
    hon = np.maximum(g(lat, 0.10 + (1 - C) * 0.5, 0.5) * g(jit, 0.15, 0.20) * np.where(bad, 0.5, 0.6) * np.where(sweet > 0.8, 0.8, 0.5), 1e-9)
    return np.clip(0.6 * hon * p / (hon * p + real * (1 - p)) + 0.4 * p, 0, 1)


def advance(S1, S2, sw, C, e):
    """Effect of a defender action, then one step of the environment's own drift."""
    c01 = lambda x: np.clip(x, 0, 1)  # noqa: E731
    S1, S2, sw, C = c01(S1 + e[..., 0]), c01(S2 + e[..., 1]), np.maximum(0, sw + e[..., 2]), c01(C + e[..., 3])
    S2, sw = c01(0.98 * S2 + 0.01), 0.99 * sw
    return S1, S2, sw, C, S1 * sw


def own_state(env):
    h = env.honey
    return h.S1, h.S2, h.sweetness, h.C, h.rho


class Estimator:
    """What kind of attacker, what it believes, and whether its belief matters. Defender-visible inputs only."""

    def __init__(self, seed, n=4000, keep=1.0, track=True):
        c = load()
        self.c, self.rng, self.track, self.t = c, np.random.default_rng([seed, 31]), track, 0
        self.B = c["bank"][self.rng.integers(0, len(c["bank"]), n)]
        self.p = self.rng.random(n)                      # the public catalogue draws p_0 uniformly on (0, 1)
        self.w = {0: np.full(n, 1 / n), 1: np.full(n, 1 / n)}
        self.phi_ = Phi(0.5, keep)
        self.log = {0: 0.0, 1: 0.0}

    def predict(self, env, k):
        """P(next attacker action) if it ignores (k = 0) or acts on (k = 1) its suspicion."""
        q = self.p if k else np.zeros_like(self.p)
        return choice(self.B, env, q, self.t)

    def saw_attack(self, env, a):
        L = {k: self.predict(env, k)[ACT.index(a)] for k in (0, 1)}
        z = {k: float(self.w[k] @ L[k]) for k in (0, 1)}
        self.like = z
        self.phi_.update(z[1], z[0])
        for k in (0, 1):
            self.w[k] = self.w[k] * L[k] / z[k]

    def did(self, env, i):
        """The defender's own action i; the noise of the signals it caused is unknown and is sampled."""
        S1, S2, sw, C, rho = env
        s, n, r = self.c["sig"][i], len(self.p), self.rng
        lat, jit = np.clip(s[0] + r.normal(0, 0.20, n), 0, 1), np.clip(s[1] + r.normal(0, 0.25, n), 0, 1)
        ban = np.clip(s[2] + r.normal(0, 0.15, n), 0, 1)
        C2 = float(np.clip(C + self.c["eff"][i][3], 0, 1))       # the released update reads C after the action's effect
        self.p = move_p(self.p, C2, lat, jit, ban, np.clip(sw / 10 + r.normal(0, 0.03, n), 0, 1))
        self.t += 1

    def mean_p(self, phi):
        return float(((1 - phi) * self.w[0] + phi * self.w[1]) @ self.p)


class Planner:
    """Drop-in for the released Defender: same call signature, but the `beliefs` argument is ignored."""

    def __init__(self, native, method, seed, keep=1.0, n=256, model=None):
        self.c, self.m = load(), method
        self.delta_D, self.U_D_global = native.delta_D, 0.0
        self.est, self.n, self.rng = Estimator(seed, keep=keep), n, np.random.default_rng([seed, 32])
        self.hist, self.phis, self.model = [], [], model

    @property
    def phi(self):
        return {"k0": 0.0, "k1": 0.0, "k2": 1.0, "kH": 0.5}.get(self.m, self.est.phi_.phi)

    def choose_action(self, env, beliefs, last_attacker, t):
        e = own_state(env)
        self.est.saw_attack(e, last_attacker)
        f = self.phi
        self.hist.append((self.est.mean_p(f), f))
        gain = self.c["gain"][ACT.index(last_attacker)]
        q = gain if self.m == "k0" or t == T - 1 else gain + self.future(e, t, f)
        i = int(np.argmax(np.round(q, 9)))
        self.est.did(e, i)
        return self.c["subs"][i]

    def future(self, e, t, f):
        """Expected discounted native payoff after each of the 46 actions, by rollout with common random numbers.

        Later defender actions follow the best action for the attacker's step (the K=0 rule)."""
        c, n, r, E = self.c, self.n, self.rng, self.est
        acts = np.arange(n) < round(f * n)
        i = np.where(acts, r.choice(len(E.p), n, p=E.w[1]), r.choice(len(E.p), n, p=E.w[0]))
        B, m = E.B[i], len(c["subs"])
        p = np.broadcast_to(E.p[i] if self.m != "k1" else np.full(n, 0.5), (m, n)).copy()
        act, follow = np.arange(m)[:, None] * np.ones((1, n), int), c["gain"].argmax(1)
        S1, S2, sw, C, _ = (np.full((m, n), x) for x in e)
        alive, val, BB = np.ones((m, n)), np.zeros((m, n)), np.tile(B, (m, 1))
        for tau in range(t + 1, T):
            z = r.normal(size=(4, n))
            s, sw0 = c["sig"][act], sw
            C2 = np.clip(C + c["eff"][act][..., 3], 0, 1)
            if self.m != "k1":
                p = move_p(p, C2, np.clip(s[..., 0] + 0.2 * z[0], 0, 1), np.clip(s[..., 1] + 0.25 * z[1], 0, 1),
                           np.clip(s[..., 2] + 0.15 * z[2], 0, 1), np.clip(sw0 / 10 + 0.03 * z[3], 0, 1))
            S1, S2, sw, C, rho = advance(S1, S2, sw, C, c["eff"][act])
            seen = np.where(acts, p, 0.0)
            P = choice(BB, tuple(x.ravel() for x in (S1, S2, sw, C, rho)), seen.ravel(), tau).reshape(5, m, n)
            a = (np.cumsum(P, 0) < r.random(n)).sum(0).clip(0, 4)
            alive = alive * (a != 4)
            act = follow[a]
            pay = c["gain"][a, act] + p * C + 0.4 * (np.minimum(1, sw / 10) + np.minimum(1, rho / 10) - 1)
            val += alive * self.delta_D ** (tau - t) * pay
        return val.mean(1)


class Fixed:
    """Reference policies with the released call signature."""

    def __init__(self, native, kind, seed, best=None):
        self.c, self.kind, self.best, self.rng = load(), kind, best, np.random.default_rng([seed, 33])
        self.delta_D, self.U_D_global = native.delta_D, 0.0

    def choose_action(self, env, beliefs, last_attacker, t):
        return self.c["subs"][self.rng.integers(len(self.c["subs"]))] if self.kind == "random" else self.best


class NativeEstimated:
    """The released policy, given our estimate of the attacker's belief instead of the true one."""

    def __init__(self, native, seed, keep=1.0):
        self.d, self.est, self.c = native, Estimator(seed, keep=keep), load()
        self.delta_D, self.U_D_global, self.h = native.delta_D, 0.0, []

    def choose_action(self, env, beliefs, last_attacker, t):
        e = own_state(env)
        self.est.saw_attack(e, last_attacker)
        self.h.append(self.est.mean_p(self.est.phi_.phi))
        a = self.d.choose_action(env, self.h, last_attacker, t)
        self.est.did(e, self.c["subs"].index(a))
        return a


def sample(seed, risk=None):
    """One published attacker, defender and environment, as main.run_experiments draws them, from our seed."""
    c, r = load(), random.Random(seed)
    A = c["A"] if risk is None else [a for a in c["A"] if a["risk"] == risk]
    return r.choice(A), r.choice(c["D"]), r.choice(c["V"])


def episode(risk, method, seed, keep=1.0, best=("Elicit", "Personas"), watch=False):
    c = load()
    a, d, v = sample(seed, risk)
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    g = c["Game"](a, d, v, T)
    nat = g.defender
    if method in PLAN:
        g.defender = Planner(nat, method, seed, keep)
    elif method in ("random", "constant"):
        g.defender = Fixed(nat, method, seed, best)
    elif method == "native_est":
        g.defender = NativeEstimated(nat, seed, keep)
    B = c["bank"][[c["index"][tuple(a[k] for k in c["keys"])]]]
    est = Estimator(seed, keep=keep) if watch else None
    rec = dict(p_err=[], p_hat=[], p=[], sens=[], phi=[], hit={"k1": [], "k2": [], "kA": []}, ll={"k1": [], "k2": [], "kA": []})
    for t in range(T):
        e, p = own_state(g.env), g.p_honey
        sens = int(totals(B, *e, np.array([p]), t).argmax() != totals(B, *e, np.array([0.0]), t).argmax())
        ph0 = est.phi_.phi if est else None
        ok = g.step()
        if est:
            aA = g.attack_actions[-1]
            pr = [est.w[k] @ est.predict(e, k)[ACT.index(aA)] for k in (0, 1)]
            for m, f in (("k1", 0.0), ("k2", 1.0), ("kA", ph0)):
                rec["ll"][m].append(-math.log((1 - f) * pr[0] + f * pr[1]))
            est.saw_attack(e, aA)
            rec["sens"].append(sens)
            rec["phi"].append(round(est.phi_.phi, 4))
            rec["p"].append(round(p, 4))
            rec["p_hat"].append(round(est.mean_p(est.phi_.phi), 4))
            if ok:
                est.did(e, c["subs"].index(tuple(g.defense_actions[-1])))
        if not ok:
            break
    out = dict(U_D=g.defender.U_D_global, U_A=float(sum(g.U_A_realized_step)), steps=len(g.U_D_step), exploit=g.attack_actions.count("EXPLOIT"),
               exit=int("EXIT" in g.attack_actions), p_final=g.p_honey, p_mean=float(np.mean(g.belief_history)))
    return out, rec if est else None
