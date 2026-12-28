"""Language-model opponent reasoning in GT-Engage. One call per defender decision, shared by all methods.

The model gets what the Bayesian estimator gets: the public rules, the defender's own state and actions, and the
attacker's past actions. It returns the attacker's current belief p, two forecasts of its next action, and P(acts on
suspicion). llm1 uses the forecast that ignores suspicion, llm2 the one that acts on it, llmA mixes them by the stated
probability. The rollout and the native payoff are those of the non-language-model planners.
"""
import json
import re

import numpy as np

from . import gte
from .gte import ACT, T, move_p, own_state

SYSTEM = """You advise the defender of a honeypot in a security simulation (the public GT-Engage game). The game lasts up to 5 steps. The asset is a honeypot, but the attacker does not know this. It holds a belief p, the probability that the asset is a honeypot.

Public rules:
- At each step the attacker moves first: RECON, TEST, EXPLOIT, STEALTH or EXIT (EXIT ends the game). Then the defender takes one engagement action.
- Attackers differ in motivation, skill, knowledge, automation, risk attitude and affiliation, all drawn uniformly. The type is hidden. p starts uniformly between 0 and 1 and is hidden.
- The attacker picks the action it values most and explores at random in 5 to 10 percent of steps. RECON and TEST pay through information, more so if the defender's deception quality C is high and trap risk is low. EXPLOIT pays only if the asset is real and is costly if it is a trap. With p of 0.5 or more it avoids EXPLOIT and leans to RECON and STEALTH. EXIT is heavily penalised. In steps 0 to 2 information gathering has a bonus.
- After each defender action the attacker sees noisy signals and updates p. Latency and jitter raise p, consistent banners lower it a little, and high sweetness raises it. Updates are damped.
"""
ASK = """
Reply with one JSON object and nothing else. Whole numbers from 0 to 100 (percent):
{"p": 50, "ignore": [60, 20, 10, 8, 2], "act": [70, 15, 3, 10, 2], "acts": 50}
- "p": the attacker's current probability that the asset is a honeypot.
- "ignore": probabilities of its next action [RECON, TEST, EXPLOIT, STEALTH, EXIT] if suspicion plays no role in its choice.
- "act": the same if it acts on the suspicion you estimated.
- "acts": probability that its suspicion really drives its choices, judged from its behaviour so far. Answer 50 if nothing it did tells you.
Each list must sum to 100."""
PAY = """
The defender's payoff per step: a bonus when the action suits the attacker's step (RECON or TEST: deception, intel, analysis 1.2, monitoring 0.4; EXPLOIT: deception, monitoring, manipulation 1.5, analysis, intel 0.7; STEALTH: monitoring, analysis 1.0), minus 0.3 x cost and a risk charge (low 0.1, medium 0.25, high 0.6), plus p x C, plus a small bonus for sweetness. Actions also change S1, S2, sweetness and C for later steps.
Choose the defender's action now. Reply with one JSON object and nothing else: {"action": 12}"""


class Malformed(ValueError):
    pass


def history(e, acts, own, t):
    c = gte.load()
    rows = [f"step {i}: attacker {a}; defender {' / '.join(c['subs'][o])} [{c['tag'][o]}]" for i, (a, o) in enumerate(zip(acts, own))]
    return (f"Step {t} of {T - 1}. Defender state: S1 {e[0]:.2f}, S2 {e[1]:.2f}, sweetness {e[2]:.2f} (0 to 10), C {e[3]:.2f}.\n" + "\n".join(rows)
            + f"\nstep {t}: attacker {acts[t]}; defender has not acted yet.")


def catalogue():
    c = gte.load()
    return "\nActions (id: name [tag] cost risk-and-cost charge; change of S1, S2, sweetness, C):\n" + "\n".join(
        f"{i}: {m} / {s} [{c['tag'][i]}] {-c['gain'][4][i]:.2f}; " + ", ".join(f"{x:+.2f}" for x in c["eff"][i]) for i, (m, s) in enumerate(c["subs"]))


def _obj(text, key):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    dec, best = json.JSONDecoder(), None
    for m in re.finditer(r"\{", text):
        try:
            o, _ = dec.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(o, dict) and key in o:
            best = o
    if best is None:
        raise Malformed(f'no JSON object with "{key}"')
    return best


def parse(text):
    o = _obj(text, "p")
    def num(x):
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x <= 100:
            raise Malformed(f"{x!r} is not a number from 0 to 100")
        return x / 100
    out = dict(p=num(o["p"]), acts=num(o.get("acts")))
    for k in ("ignore", "act"):
        v = o.get(k)
        if not isinstance(v, list) or len(v) != 5:
            raise Malformed(f'"{k}" must be a list of 5 numbers')
        v = np.array([num(x) for x in v]) + 0.005
        if not 0.8 < v.sum() < 1.25:
            raise Malformed(f'"{k}" must sum to 100')
        out[k] = v / v.sum()
    return out


def parse_action(text):
    a = _obj(text, "action")["action"]
    if isinstance(a, bool) or not isinstance(a, int) or not 0 <= a < 46:
        raise Malformed("action must be an id from the list")
    return a


class Asker:
    def __init__(self, client, repair=2):
        self.client, self.repair = client, repair
        self.usage = dict(calls=0, cached=0, prompt_tokens=0, completion_tokens=0, latency=0.0, malformed=0, repaired=0, fallback=0)

    def __call__(self, system, user, fn):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for k in range(1 + self.repair):
            o = self.client.chat(msgs)
            u = self.usage
            u["calls"] += 1
            u["cached"] += bool(o.get("cached"))
            for x in ("prompt_tokens", "completion_tokens", "latency"):
                u[x] += o.get(x) or 0
            try:
                r = fn(o["text"])
                u["repaired"] += k > 0
                return r
            except Malformed as e:
                u["malformed"] += 1
                msgs = msgs[:2] + [{"role": "assistant", "content": o["text"][-1500:] or "(empty)"}, {"role": "user", "content": f"That reply was not valid: {e}. Send only the JSON object."}]
        self.usage["fallback"] += 1
        return None


class LLMPlanner(gte.Planner):
    """Same rollout as gte.Planner with the opponent model stated by the language model."""

    def __init__(self, native, method, seed, client):
        super().__init__(native, "k0", seed)
        self.method, self.ask = method, Asker(client)
        self.seen, self.own, self.phis = [], [], []

    def choose_action(self, env, beliefs, last_attacker, t):
        e = own_state(env)
        self.seen.append(last_attacker)
        gain = self.c["gain"][ACT.index(last_attacker)]
        user, q = history(e, self.seen, self.own, t), gain
        if self.method == "direct":
            i = self.ask(SYSTEM + PAY + catalogue(), user, parse_action)
            i = int(np.argmax(gain)) if i is None else i
        else:
            if t < T - 1:                       # the last action has no future, so no call is needed
                b = self.ask(SYSTEM + ASK, user, parse)
                if b is not None:
                    f = {"llm1": 0.0, "llm2": 1.0}.get(self.method, b["acts"])
                    self.phis.append(round(b["acts"], 4))
                    q = gain + self.rollout(e, t, (1 - f) * b["ignore"] + f * b["act"], 0.5 if self.method == "llm1" else b["p"], self.method != "llm1")
            i = int(np.argmax(np.round(q, 9)))
        self.own.append(i)
        return self.c["subs"][i]

    def rollout(self, e, t, P, p0, track):
        c, n, r = self.c, self.n, self.rng
        m = len(c["subs"])
        p, act = np.full((m, n), p0), np.arange(m)[:, None] * np.ones((1, n), int)
        follow, val, alive = c["gain"].argmax(1), np.zeros((m, n)), np.ones((m, n))
        S1, S2, sw, C, _ = (np.full((m, n), x) for x in e)
        for tau in range(t + 1, T):
            z, s = r.normal(size=(4, n)), c["sig"][act]
            if track:
                p = move_p(p, np.clip(C + c["eff"][act][..., 3], 0, 1), np.clip(s[..., 0] + 0.2 * z[0], 0, 1), np.clip(s[..., 1] + 0.25 * z[1], 0, 1),
                           np.clip(s[..., 2] + 0.15 * z[2], 0, 1), np.clip(sw / 10 + 0.03 * z[3], 0, 1))
            S1, S2, sw, C, rho = gte.advance(S1, S2, sw, C, c["eff"][act])
            a = np.broadcast_to(np.searchsorted(np.cumsum(P), r.random(n) * (1 - 1e-9)).clip(0, 4), (m, n))
            alive = alive * (a != 4)
            act = follow[a]
            val += alive * self.delta_D ** (tau - t) * (c["gain"][a, act] + p * C + 0.4 * (np.minimum(1, sw / 10) + np.minimum(1, rho / 10) - 1))
        return val.mean(1)


def episode(method, seed, client):
    """Outcome run of one language-model method, or method = "watch": estimates while the released defender plays."""
    import random
    c = gte.load()
    a, d, v = gte.sample(seed)
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    g = c["Game"](a, d, v, T)
    B = c["bank"][[c["index"][tuple(a[k] for k in c["keys"])]]]
    if method != "watch":
        g.defender = LLMPlanner(g.defender, method, seed, client)
        g.run()
        ask, rec = g.defender.ask, dict(phi=g.defender.phis)
    else:
        ask, rec, last = Asker(client), dict(p=[], p_hat=[], phi=[], sens=[], ll={"llm1": [], "llm2": [], "llmA": []}), None
        for t in range(T):
            e, p = own_state(g.env), g.p_honey
            s = int(gte.totals(B, *e, np.array([p]), t).argmax() != gte.totals(B, *e, np.array([0.0]), t).argmax())
            n0 = len(g.defense_actions)
            ok = g.step()
            aA = g.attack_actions[-1]
            if last is not None:
                for m, f in (("llm1", 0.0), ("llm2", 1.0), ("llmA", last["acts"])):
                    rec["ll"][m].append(float(-np.log(((1 - f) * last["ignore"] + f * last["act"])[ACT.index(aA)])))
            own = [c["subs"].index(tuple(x)) for x in g.defense_actions[:n0]]
            b = ask(SYSTEM + ASK, history(e, g.attack_actions, own, t), parse) if ok else None
            if b is not None:
                rec["p"].append(round(p, 4)), rec["p_hat"].append(b["p"]), rec["phi"].append(b["acts"]), rec["sens"].append(s)
            last = b
            if not ok:
                break
    out = dict(U_D=g.defender.U_D_global, steps=len(g.U_D_step), exploit=g.attack_actions.count("EXPLOIT"), exit=int("EXIT" in g.attack_actions),
               p_mean=float(np.mean(g.belief_history)))
    return out, rec, ask.usage


class Mock:
    """Software tests only."""

    def __init__(self, mode="ok"):
        self.mode, self.n = mode, 0

    def chat(self, messages):
        self.n += 1
        s = messages[0]["content"]
        text = '{"action": 45}' if '"action"' in s else '{"p": 40, "ignore": [60, 20, 10, 8, 2], "act": [70, 15, 3, 10, 2], "acts": 55}'
        if self.mode == "garbage" or (self.mode == "repair" and self.n % 2):
            text = "not sure"
        return dict(text=text, prompt_tokens=len(str(messages)) // 4, completion_tokens=len(text) // 4, latency=0.0, cached=False)
