"""A language model as the opponent model, in the same place as the filter, the public rules and the learned model.

One call per planning epoch returns two forecasts of the next attack (opponent ignores / acts on suspicion) and the
probability that this opponent acts on suspicion. All K and phi variants use the SAME answer, so on a fixed history every
comparison between them is free. The model gets the public mechanics and the alert history. It is told that the way
the attacker picks targets is unknown, and it never sees the attacker's kind, targets or beliefs.

Two readings of phi are compared on tuning histories, and one is fixed before any closed-loop run:
  stated     the model's own number, pooled over epochs in log odds (weight 0.7 on the newest, as in v2)
  evidence   likelihood ratio of the alerts under the model's own two forecasts, fed to the switching filter used everywhere else
"""
import numpy as np

from ..llm import prompts
from ..llm.schema import Malformed, extract_json

FACTS = prompts.ALLOC_FACTS
SYSTEM = FACTS + """- How the attacker chooses its targets is not known. Some attackers ignore their suspicion about decoys. Others stay away from hosts they suspect.

Forecast where the attacker's next exploits will go during the coming {W} steps. For every host give two whole numbers:
- "i": share of its exploits that would go to this host if suspicion about decoys plays NO role in its choice
- "s": share of its exploits that would go to this host if it stays away from hosts it suspects
Each of the two columns should add up to about 100 over the 8 hosts. Think about which hosts the attacker has learned to value, what it is working on now, and where it may have noticed a decoy.
Also give "acts" (0 to 100): the probability that this attacker's suspicion changes what it does, judged from its behaviour around your decoys so far. Answer 50 if nothing it did tells you.

Reply with one JSON object and nothing else.
Format: {{"beliefs": {{"h0": [12, 9], "h1": [3, 4], ...}}, "acts": 50}} where each list is [i, s]."""


def parse(text, n=8):
    o = extract_json(text)
    b = o.get("beliefs")
    if not isinstance(b, dict):
        raise Malformed("'beliefs' must be an object")
    miss = [f"h{i}" for i in range(n) if f"h{i}" not in b]
    if miss:
        raise Malformed(f"{len(miss)} hosts missing, for example {miss[:4]}")
    q = np.zeros((2, n))
    for i in range(n):
        r = b[f"h{i}"]
        if not isinstance(r, list) or len(r) != 2 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x <= 100 for x in r):
            raise Malformed(f"h{i} must be a list of 2 numbers from 0 to 100")
        q[:, i] = r
    if (q.sum(1) < 20).any():
        raise Malformed("each column should add up to about 100")
    a = o.get("acts")
    if isinstance(a, bool) or not isinstance(a, (int, float)) or not 0 <= a <= 100:
        raise Malformed('"acts" must be a number from 0 to 100')
    q = q + 0.5                                            # no host gets probability zero
    return q / q.sum(1, keepdims=True), min(0.99, max(0.01, a / 100))


def text(hist, crit, last, t, horizon, budget, W, n=8):
    """hist: per host lists of steps for scans, exploit alerts, hits, placements. Same layout as the v2 prompt."""
    rows = []
    for h in range(n):
        c = [f"h{h}", "critical" if crit[h] else "ordinary", "decoy last epoch" if last[h] else "no decoy last epoch"]
        c += [f"{nm} at {prompts.History._last(x, 6)}" for nm, x in zip(("scan alerts", "exploit alerts", "decoy hits", "decoy placed"), hist[h]) if x]
        rows.append("|".join(c))
    return (f"Step {t} of {horizon}. Decoys available for the next {W} steps: {budget}.\n"
            "One line per host: id|role|decoy|events with their step numbers.\n" + "\n".join(rows))


class Stated:
    def __init__(self):
        self.l = 0.0

    def add(self, a, w=0.7):
        x = np.log(a / (1 - a))
        self.l = x if self.l == 0.0 else (1 - w) * self.l + w * x

    def step(self, d):
        pass

    @property
    def phi(self):
        return np.array([1 / (1 + np.exp(-self.l))])


class LLMSource:
    """Plugs into game.run for one episode (E = 1)."""

    def __init__(self, crit, p, noise, client, budget, repair=2):
        self.crit, self.p, self.client, self.budget, self.repair = crit[0], p, client, budget, repair
        self.hist, self.t, self.last = [[[], [], [], []] for _ in range(p.n)], 0, np.zeros(p.n, bool)
        self.q, self.stated, self.log = None, Stated(), []
        self.use = dict(calls=0, cached=0, prompt_tokens=0, completion_tokens=0, latency=0.0, malformed=0, fallback=0)

    def update(self, scan, expl, hit, dec):
        o = [x[0] for x in (scan, expl, hit)]
        if self.t % self.p.epoch == 0:
            self.last = dec[0].copy()
            for h in np.flatnonzero(self.last):
                self.hist[h][3].append(self.t)
        self.t += 1
        for h in range(self.p.n):
            for k in range(3):
                if o[k][h]:
                    self.hist[h][k].append(self.t)
        if self.q is None:
            return np.zeros(1)
        # likelihood of this step's alerts if the attacker works on host h, with the public sensor rates; then averaged over each forecast
        p, hot = self.p, o[0] | o[1] | o[2]
        pa, kap = 0.5 * (p.alert_scan + p.alert_exploit), 0.8
        on, off = (1 - (1 - x * pa) * (1 - p.false_alert) for x in (kap, (1 - kap) / (p.n - 1)))
        base = np.where(hot, off, 1 - off)
        L = base.prod() / base * np.where(hot, on, 1 - on)
        l = np.log(self.q @ L)
        return np.array([l[1] - l[0]])

    def ask(self):
        m = [{"role": "system", "content": SYSTEM.format(W=self.p.epoch)}, {"role": "user", "content": text(self.hist, self.crit, self.last, self.t, self.p.horizon, self.budget, self.p.epoch)}]
        for _ in range(1 + self.repair):
            o = self.client.chat(m)                      # a failed request raises: the episode is dropped and run again, never filled in
            self.use["calls"] += 1
            self.use["cached"] += bool(o.get("cached"))
            for x in ("prompt_tokens", "completion_tokens", "latency"):
                self.use[x] += o.get(x) or 0
            try:
                return parse(o["text"], self.p.n)
            except Malformed as e:
                self.use["malformed"] += 1
                m = m[:2] + [{"role": "assistant", "content": o["text"][-1500:] or "(empty)"}, {"role": "user", "content": f"That reply was not valid: {e}. Send only the JSON object, with all 8 hosts."}]
        self.use["fallback"] += 1
        return None

    def utilities(self, crit):
        r = self.ask()
        if r is not None:                                # after three invalid replies the previous forecast stays; counted in `fallback`
            self.q = r[0]
            self.stated.add(r[1])
        elif self.q is None:
            self.q = np.full((2, self.p.n), 1 / self.p.n)
        self.log.append((self.q.round(4).tolist(), round(float(self.stated.phi[0]), 4)))
        return self.crit[None] * self.q[:1], self.crit[None] * self.q[1:]


DIRECT = FACTS + """- How the attacker chooses its targets is not known.

Choose where the {k} decoy(s) should go for the coming {W} steps so that as few exploits as possible reach a critical host without a decoy.
Reply with one JSON object and nothing else.
Format: {{"ranking": ["h3", "h0"]}} with the {k} host(s) you choose, best first."""


class DirectSource(LLMSource):
    """Direct prompting: the model picks the hosts itself. Baseline without any opponent model."""

    def utilities(self, crit):
        k = self.budget
        m = [{"role": "system", "content": DIRECT.format(W=self.p.epoch, k=k)}, {"role": "user", "content": text(self.hist, self.crit, self.last, self.t, self.p.horizon, k, self.p.epoch)}]
        for _ in range(1 + self.repair):
            o = self.client.chat(m)
            self.use["calls"] += 1
            self.use["cached"] += bool(o.get("cached"))
            for x in ("prompt_tokens", "completion_tokens", "latency"):
                self.use[x] += o.get(x) or 0
            try:
                r = extract_json(o["text"]).get("ranking")
                if not isinstance(r, list) or len(r) < k or any(x not in {f"h{i}" for i in range(self.p.n)} for x in r):
                    raise Malformed(f"ranking must list {k} valid host id(s)")
                u = np.zeros(self.p.n)
                for i, x in enumerate(dict.fromkeys(r)):
                    u[int(x[1:])] = 1 / (i + 1)
                self.u = u[None]
                break
            except Malformed as e:
                self.use["malformed"] += 1
                m = m[:2] + [{"role": "assistant", "content": o["text"][-1500:] or "(empty)"}, {"role": "user", "content": f"That reply was not valid: {e}. Send only the JSON object."}]
        else:
            self.use["fallback"] += 1
            if not hasattr(self, "u"):
                self.u = np.zeros((1, self.p.n))
        self.log.append(self.u[0].round(3).tolist())
        return self.u, self.u


class Mock:
    """Software tests only. Never mixed with results: everything it touches is written under results/mock."""

    def __init__(self):
        self.n = 0

    def chat(self, messages):
        import json
        self.n += 1
        if self.n % 7 == 3:
            t = "I am not sure."
        elif '"ranking"' in messages[0]["content"]:
            t = json.dumps(dict(ranking=[f"h{(self.n + i) % 8}" for i in range(2)]))
        else:
            t = "```json\n" + json.dumps(dict(beliefs={f"h{i}": [(i * 7 + self.n) % 20 + 3, (i * 5 + self.n) % 20 + 3] for i in range(8)}, acts=30 + self.n % 40)) + "\n```"
        return dict(text=t, prompt_tokens=len(str(messages)) // 4, completion_tokens=len(t) // 4, latency=0.0, cached=False)
