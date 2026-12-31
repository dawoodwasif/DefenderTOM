"""Episode loops, job grid, checkpointed execution."""
from __future__ import annotations

import copy
import functools
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

from . import beliefs as B
from .methods import SPECS, Policy

ROOT = Path(__file__).resolve().parents[1]
CORE = ["dtom/envs/compat.py", "dtom/envs/cage.py", "dtom/envs/attackers.py", "dtom/envs/alloc.py", "dtom/containment.py",
        "dtom/beliefs.py", "dtom/decision.py", "dtom/methods.py", "dtom/runner.py", "configs/protocol.yaml"]
LLM_CORE = ["dtom/llm/prompts.py", "dtom/llm/schema.py"]        # can only affect language-model episodes


@functools.lru_cache(None)
def _load(name):
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def load(name):
    return copy.deepcopy(_load(name))


@functools.lru_cache(None)
def protocol_hash(llm=False):
    """Fingerprint of everything that can change a result. Line endings are normalised for Windows.

    Language-model episodes also depend on the prompts and the output parser, so they carry a
    fingerprint of their own; editing a prompt invalidates them and leaves the baselines valid.
    """
    h = hashlib.sha256()
    for f in CORE + (LLM_CORE if llm else []):
        h.update(f.encode())
        h.update((ROOT / f).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


# ------------------------------------------------------------------ belief scoring
class BeliefScore:
    """Sufficient statistics for Brier score, ECE (10 bins) and rank accuracy."""

    def __init__(self):
        self.d = {}

    def add(self, name, p, y):
        s = self.d.setdefault(name, dict(n=0, se=0.0, y=0.0, bins=[[0, 0.0, 0.0] for _ in range(10)], auc=0.0, auc_n=0))
        ps, ys = np.array([p[h] for h in p]), np.array([float(y[h]) for h in p])
        s["n"] += len(ps)
        s["se"] += float(((ps - ys) ** 2).sum())
        s["y"] += float(ys.sum())
        for b in range(10):
            m = (np.minimum((ps * 10).astype(int), 9) == b)
            s["bins"][b][0] += int(m.sum())
            s["bins"][b][1] += float(ps[m].sum())
            s["bins"][b][2] += float(ys[m].sum())
        pos, neg = ps[ys == 1], ps[ys == 0]
        if len(pos) and len(neg):
            s["auc"] += float(((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])).mean())
            s["auc_n"] += 1


def attack_prob(p, b):
    """What the method predicts the attacker will do, including second-order effects if it models them."""
    f = p.phi() if p.depth >= 2 else 0.0
    return {h: x * (1 - f * b.aware[h]) for h, x in b.interest.items()}


def note_phi(store, policies):
    """Inferred phi at every planning step, by source. For scoring only."""
    for p in policies:
        if p.s.phi == "bayes" or p.s.phi == "llm":
            store.setdefault(p.s.name, []).append(round(p.phi(), 4))
        if p.track.acts is not None and p.s.phi != "llm":
            store.setdefault(p.s.name + ":stated", []).append(round(p.track.acts, 4))


# ------------------------------------------------------------------ episodes
def run_cage(job, cfg, client):
    from .containment import Containment
    from .envs.attackers import RED
    from .envs.cage import CageEnv
    c = cfg["cage"]
    W, spec = c["epoch"], SPECS[job["method"]]
    drop, false = job["noise"]
    env = CageEnv(RED[job["attacker"]], c["horizon"], drop=drop, false=false)
    v = env.reset(job["seed"])
    resp = Containment(v, firewall=True, sweep=job["response"] == "full")
    pol = Policy(spec, "cage", v, job["budget"], W, job["seed"], cfg["method"], client)
    shadows = [Policy(SPECS[m], "cage", v, job["budget"], W, job["seed"], cfg["method"], client) for m in job.get("shadow", [])]
    probe, score, phis = env.probe, BeliefScore(), {}

    def oracle(view):
        m, a = probe.attacker_beliefs()
        live = probe.live()
        return B.Belief({h: 0.5 if h in live else 0.05 for h in view.hosts}, {h: float(x) for h, x in m.items()},
                        {h: float(x) for h, x in a.items()})
    tokens, waiting, done, spent, active, t_plan = 0, [], False, 0, 0, 0.0
    while not done:
        for p in [pol] + shadows:
            p.observe(v)
        if job["response"] != "none":
            resp.observe(v)
        if v.t % W == 0:
            for nm, bel, t0 in waiting:
                hit = probe.touched(t0, v.t)
                score.add(f"{nm}/interest", bel.interest, {h: h in hit for h in v.hosts})
            waiting = []
            tokens = job["budget"]
            t0 = time.perf_counter()
            pol.epoch(v, oracle)
            t_plan += time.perf_counter() - t0
            for p in shadows:
                p.epoch(v, oracle)
            note_phi(phis, [pol] + shadows)
            tm, ta = probe.attacker_beliefs()
            for p in [pol] + shadows:
                if p.s.source in ("filter", "llm") and p.belief(v) is not None:
                    b = p.belief(v)
                    score.add(f"{p.s.name}/mapped", b.mapped, tm)
                    if p.depth >= 2:
                        score.add(f"{p.s.name}/aware", b.aware, ta)
                    waiting.append((p.s.name, B.Belief(attack_prob(p, b), {}, {}), v.t))
        plan = pol.plan(v, tokens) if tokens > 0 else []
        act = {}
        for a in v.zones:
            if v.busy[a] > 0:
                active += 1
                continue
            u = resp.urgent(v, a) if job["response"] != "none" else None
            if u is None:
                mine = [h for h in plan if v.agent_of[h] == a]
                if mine and tokens > 0:
                    u = ("DeployDecoy", mine[0])
                    tokens -= 1
                    spent += 1
                else:
                    u = resp.background(v, a) if job["response"] != "none" else ("Sleep", None)
            act[a] = u
        v, _, done = env.step(act)
        env.restores = getattr(env, "restores", 0) + sum(k == "Restore" for k, _, _ in v.completed)
    out = probe.summary()
    out.update(decoys_placed=spent, restores=env.restores, plan_ms=1000 * t_plan / (c["horizon"] // W), epochs=-(-(c["horizon"] - 1) // W))
    out["phi"] = phis
    return out, score.d, [pol] + shadows


def run_alloc(job, cfg, client):
    from .envs.alloc import AllocEnv, AllocParams
    c = cfg["alloc"]
    prm = AllocParams(**c["params"])
    W, spec = prm.epoch, SPECS[job["method"]]
    drop, false = job["noise"]
    env = AllocEnv(job["attacker"], prm, job["budget"], drop, false)
    v = env.reset(job["seed"])
    pol = Policy(spec, "alloc", v, job["budget"], W, job["seed"], cfg["method"], client, prm)
    shadows = [Policy(SPECS[m], "alloc", v, job["budget"], W, job["seed"], cfg["method"], client, prm) for m in job.get("shadow", [])]
    score, phis = BeliefScore(), {}

    def oracle(view):
        q, s, act = env.truth()
        if spec.name == "oracle0":
            q = act
        return B.Belief(dict(zip(view.hosts, map(float, q))), {h: 0.0 for h in view.hosts}, dict(zip(view.hosts, map(float, s))))
    done, t_plan, n_ep = False, 0.0, 0
    while not done:
        if v.t > 0:
            for p in [pol] + shadows:
                p.observe(v)
        if v.t % W == 0:
            t0 = time.perf_counter()
            pol.epoch(v, oracle)
            for p in shadows:
                p.epoch(v, oracle)
            note_phi(phis, [pol] + shadows)
            place = pol.plan(v, job["budget"])
            t_plan += time.perf_counter() - t0
            n_ep += 1
            ts = env.truth()[1]
            pend = [(p.s.name, p.belief(v), p.depth) for p in [pol] + shadows
                    if p.s.source in ("filter", "llm") and p.belief(v) is not None]
            for nm, b, d in pend:
                if d >= 2:            # truth is the attacker's own graded suspicion, thresholded at one half
                    score.add(f"{nm}/aware", b.aware, dict(zip(v.hosts, ts > 0.5)))
            pend = [(p.s.name, attack_prob(p, p.belief(v))) for p in [pol] + shadows
                    if p.s.source in ("filter", "llm") and p.belief(v) is not None]
            env.place(place)
            for p in [pol] + shadows:
                p.hist.note_placement(v.t, place)
            mark = len(env.touched)
        v, done = env.step()
        if v.t % W == 0:
            hit = set(env.touched[mark:])
            for nm, r in pend:
                score.add(f"{nm}/interest", r, {h: h in hit for h in v.hosts})
    out = env.summary()
    out.update(plan_ms=1000 * t_plan / n_ep, epochs=n_ep, phi=phis)
    return out, score.d, [pol] + shadows


def job_uses_llm(j):
    return any(SPECS[m].uses_llm for m in [j["method"]] + j.get("shadow", []))


def job_key(j):
    return "|".join(str(j[k]) for k in ("exp", "env", "attacker", "method", "model", "budget", "noise", "response", "seed"))


def run_job(job, offline=False, mock=None, override=None):
    """override: method settings, used by scripts/tune.py on tuning seeds only."""
    cfg = load("protocol.yaml")
    cfg["method"].update(override or {})
    client = None
    if job_uses_llm(job):
        from .llm.client import Client, MockClient
        if mock:
            client = MockClient(mock)
        else:
            mc = load("models.yaml")
            client = Client(mc["models"][job["model"]], mc["gateway"], ROOT / "results" / "llm_cache.sqlite", offline)
    t0 = time.time()
    fn = run_cage if job["env"] == "cage" else run_alloc
    out, bel, pols = fn(job, cfg, client)
    use = {k: sum(p.usage[k] for p in pols) for k in pols[0].usage}
    phi = out.pop("phi")
    return dict(key=job_key(job), **job, result=out, phi=phi, belief=bel, llm=use, used_belief=pols[0].used_belief,
                wall=time.time() - t0, protocol=protocol_hash(job_uses_llm(job)))


# ------------------------------------------------------------------ grid
def build_jobs(stage, only_model=None, exps=None):
    """stage: 'nonllm' or 'llm'. Jobs come out in priority order."""
    g, out, seen = load("experiments.yaml"), [], set()
    for e in g["experiments"]:
        if exps and e["id"] not in exps:
            continue
        models = e.get("models", ["none"])
        for mdl in models:
            if only_model and mdl not in ("none", only_model):
                continue
            for m in e["methods"]:
                shadow = e.get("shadow", [])
                llm = any(SPECS[x].uses_llm for x in [m] + shadow)
                if llm != (stage == "llm") or (not llm and mdl != models[0]):
                    continue
                for at in e["attackers"]:
                    for bud in e["budgets"]:
                        for nz in e.get("noise", [[0.0, 0.0]]):
                            for rsp in e.get("response", ["full"]):
                                s0, n = e["seeds_llm" if llm and "seeds_llm" in e else "seeds"]
                                for s in range(s0, s0 + n):
                                    j = dict(exp=e["id"], env=e["env"], attacker=at, method=m, model=mdl if llm else "none", budget=bud,
                                             noise=nz, response=rsp, seed=s)
                                    if shadow:
                                        j["shadow"] = shadow
                                    k = job_key(j)
                                    if k not in seen:
                                        seen.add(k)
                                        out.append(j)
    return out


def result_file(job, base):
    return base / f"{job['exp']}__{job['env']}__{job['method']}__{job['model']}.jsonl"


def valid_hashes():
    return {protocol_hash(False), protocol_hash(True)}


def done_keys(base, ph=None):
    ph, keys = ph or valid_hashes(), set()
    for f in Path(base).glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue            # a line cut off by an interruption; the job reruns
            if r["protocol"] in ph:
                keys.add(r["key"])
    return keys


def execute(jobs, base, workers, mock=None, log=print):
    """Runs missing jobs. Only this process writes results, one line per finished episode."""
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    have = done_keys(base)
    todo = [j for j in jobs if job_key(j) not in have]
    log(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run, {workers} workers, protocol {protocol_hash()} / {protocol_hash(True)}")
    t0, n, failed = time.time(), 0, []
    if not todo:
        return failed
    with ProcessPoolExecutor(workers) as ex:
        fut, it = {}, iter(todo)
        def feed():
            for j in it:
                fut[ex.submit(run_job, j, False, mock)] = j
                if len(fut) >= 4 * workers:
                    return
        feed()
        while fut:
            f = next(as_completed(list(fut)))
            j = fut.pop(f)
            try:
                r = f.result()
                with open(result_file(j, base), "a", encoding="utf-8", newline="\n") as fh:
                    fh.write(json.dumps(r) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
            except Exception as e:  # noqa: BLE001 - recorded and retried on --resume
                failed.append((job_key(j), f"{type(e).__name__}: {e}"))
                log(f"FAILED {failed[-1]}")
                if "LLM_API_KEY" in str(e) or len(failed) > 25 and n == 0:
                    for x in fut:
                        x.cancel()
                    raise
            n += 1
            if n % 50 == 0 or n == len(todo):
                el = time.time() - t0
                log(f"{n}/{len(todo)}  {el / 60:.1f} min elapsed, about {el / n * (len(todo) - n) / 60:.0f} min left")
            if len(fut) < 2 * workers:
                feed()
    return failed
