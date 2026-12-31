"""Method registry and the shared policy object.

Every method is (belief source, reasoning depth, score). The allocator, the response
playbook, the observation access and the budget are the same for all.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from . import beliefs as B
from .decision import allocate, hybrid, utility
from .llm import prompts, schema
from .llm.client import LLMError


@dataclass(frozen=True)
class Spec:
    name: str
    label: str
    source: str = "none"     # none | filter | llm | oracle
    depth: int = 0
    score: str = "eu"        # nothing | random | heuristic | eu | direct | hybrid
    deployable: bool = True
    phi: object = 1.0        # number: fixed; "bayes": inferred by likelihood; "llm": stated by the model

    @property
    def uses_llm(self):
        return self.source == "llm" or self.score == "direct"


SPECS = {s.name: s for s in [
    Spec("nodecoy", "No deception", score="nothing"),
    Spec("random", "Random (B1)", score="random"),
    Spec("heuristic", "Heuristic (B2)", score="heuristic"),
    Spec("eu0", "EU, no opponent model (K=0)", depth=0),
    Spec("filter1", "Bayes filter, K=1 (B3)", "filter", 1),
    Spec("filter2", "Bayes filter, K=2 (B3)", "filter", 2),
    Spec("filterhyb", "Heuristic + Bayes filter", "filter", 2, "hybrid"),
    Spec("filterH", "Bayes filter, phi fixed at 0.5", "filter", 2, phi=0.5),
    Spec("filterA", "Adaptive Bayes DefenderToM", "filter", 2, phi="bayes"),
    Spec("filterhybA", "Heuristic + adaptive Bayes", "filter", 2, "hybrid", phi="bayes"),
    Spec("direct", "Direct LLM (B4)", score="direct"),
    Spec("llm1", "LLM belief, K=1 (B5)", "llm", 1),
    Spec("llm2", "DefenderToM, K=2 (B6)", "llm", 2),
    Spec("hybrid", "DefenderToM hybrid (B7)", "llm", 2, "hybrid"),
    Spec("llmA", "Adaptive LLM DefenderToM", "llm", 2, phi="llm"),
    Spec("hybridA", "Hybrid adaptive DefenderToM", "llm", 2, "hybrid", phi="bayes"),
    Spec("oracle0", "True target distribution (reference)", "oracle", 1, deployable=False),
    Spec("oracle1", "True beliefs, K=1", "oracle", 1, deployable=False),
    Spec("oracle2", "True beliefs, K=2", "oracle", 2, deployable=False),
]}


class Policy:
    """Turns the defender's view into decoy scores. Never sees the environment or the probe."""

    def __init__(self, spec, env, view, budget, W, seed, cfg, client=None, params=None, shadow=False):
        self.s, self.env, self.k, self.W, self.cfg, self.client = spec, env, budget, W, cfg, client
        self.rng = random.Random(f"{seed}-policy")
        self.hist = prompts.History(view)
        self.single = env == "alloc"
        self.depth = spec.depth
        self.filter = None
        if spec.source == "filter" or spec.phi == "bayes":      # for a model-based method it only supplies phi
            a = (cfg["phi_prior"], cfg["phi_forget"])
            self.filter = B.AllocFilter(view, params, *a) if self.single else B.CageFilter(view, W, *a)
        self.track = B.Tracker(cfg["omega"])
        self.used_belief, self.plan_mode = 0, None
        self.usage = dict(calls=0, cached=0, prompt_tokens=0, completion_tokens=0, latency=0.0, malformed=0, repaired=0, fallback=0)
        self.raw_estimate = None
        self.rand_scores, self.rank_scores = {}, {}
        n = len(view.hosts)
        self.prior = {"interest": 1 / n, "mapped": 0.0, "aware": 0.02} if self.single else B.cage_prior(view, W)
        self.recent = {h: 0.0 for h in view.hosts}
        self.post = []

    # -------- observation
    def observe(self, v):
        if self.single:
            self.hist.update_alloc(v)
            for h in self.recent:
                self.recent[h] *= self.cfg["alert_decay"]
                self.recent[h] += (h in v.scan_alert) + 2 * (h in v.exploit_alert) + 2 * (h in v.decoy_hit)
        else:
            self.hist.update_cage(v)
            self.track.own_actions(v.completed)
            self.post += [h for k, h, ok in v.completed if k == "Restore"]
            for h in self.recent:
                self.recent[h] *= 0.97
                self.recent[h] += (h in v.conn_alert) + 2 * (h in v.proc_alert)
        if self.filter:
            self.filter.update(v)

    # -------- epoch start
    def epoch(self, v, oracle=None):
        if self.s.score == "random":
            self.rand_scores = {h: self.rng.random() + 1e-9 for h in v.hosts}
        if self.s.score == "direct":
            r = self._ask(v, prompts.direct_system(self.env, self.W, self._k_rank()),
                          lambda t: schema.parse_ranking(t, self.hist.ids, self._k_rank()))
            if r is not None:
                self.rank_scores = {h: 1 / (i + 1) for i, h in enumerate(r[:self._k_rank()])}
            # on failure the previous ranking stays; with none, no decoy is placed
        if self.s.source == "llm":
            est = self.estimate(v)
            if est is not None:
                self.raw_estimate = est
                self.track.assimilate(est)
        elif self.s.source == "oracle":
            self.oracle = oracle
        if self.s.score == "hybrid":
            u = self._eu(v)
            _, self.plan_mode = hybrid(v, self.heuristic(v), u, self.k, self.cfg["margin"], 99 if self.single else 4)
            self.used_belief += self.plan_mode

    def _k_rank(self):
        return self.k if self.single else min(3 * self.k, 20)

    def estimate(self, v, depth=None):
        d = self.depth if depth is None else depth
        return self._ask(v, prompts.belief_system(self.env, d, self.W),
                         lambda t: schema.parse_beliefs(t, self.hist.ids, d, self.single, self.prior))

    def _ask(self, v, system, parse):
        text = self.hist.alloc_text(v, self.k, self.W) if self.single else self.hist.cage_text(v, self.k, self.W)
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": text}]
        for attempt in range(1 + self.cfg["repair_attempts"]):
            out = self.client.chat(msgs)          # LLMError propagates: the episode is retried, never faked
            u = self.usage
            u["calls"] += 1
            u["cached"] += bool(out.get("cached"))
            u["prompt_tokens"] += out.get("prompt_tokens") or 0
            u["completion_tokens"] += out.get("completion_tokens") or 0
            u["latency"] += out.get("latency") or 0.0
            try:
                r = parse(out["text"])
                u["repaired"] += attempt > 0
                return r
            except schema.Malformed as e:
                u["malformed"] += 1
                msgs = msgs[:2] + [{"role": "assistant", "content": out["text"][-2000:] or "(empty)"},
                                   {"role": "user", "content": f"That reply was not valid: {e}. Send only the JSON object, with every host."}]
        self.usage["fallback"] += 1
        return None

    # -------- scores
    def belief(self, v):
        if self.s.source == "filter":
            return self.filter.belief(v)
        if self.s.source == "llm":
            return self.track.b
        if self.s.source == "oracle":
            return self.oracle(v)
        return None

    def phi(self):
        """Weight of the attacker's suspicion in the utility. Fixed depth-2 reasoning is phi = 1."""
        if self.s.phi == "bayes":
            return self.filter.act.phi
        if self.s.phi == "llm":
            return self.cfg["phi_prior"] if self.track.acts is None else self.track.acts
        return self.s.phi

    def _eu(self, v):
        b = self.belief(v)
        if self.depth > 0 and b is None:          # no valid estimate yet
            return utility(v, None, 0, single=self.single)
        return utility(v, b, self.depth, self.phi(), 0.0, self.single)

    def heuristic(self, v):
        """Tuned on tuning seeds only; see configs/protocol.yaml and docs/METHODOLOGY.md."""
        kind = self.cfg["heuristic_alloc" if self.single else "heuristic_cage"]
        if self.single:
            a = 1.0 if kind == "alerts" else 0.0
            return {h: v.weight(h) * (1 + a * self.recent[h] + (0.5 if v.decoys[h] and kind == "sticky" else 0)) + 1e-6 * self.rng.random()
                    for h in v.hosts if v.weight(h) > 0}
        s = {h: v.weight(h) / (1 + v.decoys[h]) ** 2 for h in v.hosts}
        if kind == "alerts":
            s = {h: x * (1 + self.recent[h]) for h, x in s.items()}
        if kind == "postrestore":
            for h in self.post[-self.k:]:
                if v.decoys[h] < 2:
                    s[h] += 100
        return s

    def scores(self, v):
        k = self.s.score
        if k == "nothing":
            return {}
        if k == "random":
            return self.rand_scores
        if k == "heuristic":
            return self.heuristic(v)
        if k == "direct":
            return self.rank_scores
        if k == "hybrid" and not self.plan_mode:
            return self.heuristic(v)
        return self._eu(v)

    def plan(self, v, k):
        return allocate(v, self.scores(v), k, cap=99 if self.single else 4)


__all__ = ["SPECS", "Spec", "Policy", "LLMError"]
