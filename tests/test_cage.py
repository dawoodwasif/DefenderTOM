"""Official simulator: integrity, information barrier, and the attacker's inert decoy lookup."""
import ast
import inspect

import pytest

from dtom.envs import attackers
from dtom.envs.cage import CageEnv, View
from dtom.envs.compat import enable_fast_path
from dtom.runner import run_job

J = dict(exp="t", env="cage", attacker="avoider", method="filter2", model="none", budget=5, noise=[0, 0], response="full", seed=1003)


def roll(env, seed, n, decoys=True):
    v, out, i = env.reset(seed), [], 0
    for _ in range(n):
        act = {}
        for a in v.zones:
            if v.busy[a] <= 0 and decoys:
                hs = [h for h in v.hosts if v.agent_of[h] == a]
                act[a] = ("DeployDecoy", hs[i % len(hs)])
        i += 1
        v, r, _ = env.step(act)
        out.append((r, sorted(v.proc_alert), sorted(v.conn_alert)))
    return out, env.probe


def test_fast_path_changes_nothing():
    a, pa = roll(CageEnv(attackers.RED["avoider"], fast=True), 1001, 200)
    b, pb = roll(CageEnv(attackers.RED["avoider"], fast=False), 1001, 200)
    enable_fast_path(True)
    assert a == b and pa.summary() == pb.summary()


def test_repeatable():
    x, y = run_job(J)["result"], run_job(J)["result"]
    x.pop("plan_ms"), y.pop("plan_ms")
    assert x == y


def test_budget_never_exceeded():
    r = run_job(dict(J, method="random"))["result"]
    assert r["decoys_placed"] <= 5 * r["epochs"]


def test_view_holds_only_plain_data():
    """The policy gets a View. No simulator object may be reachable from it."""
    env = CageEnv(attackers.RED["official"])
    v = env.reset(1002)
    assert isinstance(v, View)

    def walk(x):
        assert type(x).__module__ == "builtins", type(x)
        for y in (list(x.keys()) + list(x.values())) if isinstance(x, dict) else (x if isinstance(x, (list, set, tuple)) else []):
            walk(y)
    for x in vars(v).values():
        walk(x)


def test_policy_code_cannot_touch_ground_truth():
    """Policy modules never name the environment internals or the probe."""
    from dtom import beliefs, containment, decision, methods
    from dtom.llm import prompts
    banned = {"probe", "environment_controller", "host_states", "host_service_decoy_status", "attacker_beliefs", "_cy", "_sus", "_lo", "truth"}
    for mod in (beliefs, containment, decision, methods, prompts):
        names = {n.attr for n in ast.walk(ast.parse(inspect.getsource(mod))) if isinstance(n, ast.Attribute)}
        assert not names & banned, (mod.__name__, names & banned)


def test_prompt_does_not_name_the_attacker_or_leak_truth():
    from dtom.llm.prompts import belief_system, direct_system
    for env in ("cage", "alloc"):
        for t in (belief_system(env, 1, 25), belief_system(env, 2, 25), direct_system(env, 25, 5)):
            assert not any(w in t.lower() for w in ("avoider", "official", "finitestate", "level-2", "l2"))


def test_official_attacker_never_acts_on_detected_decoys():
    """Documents a property of the released simulator that decides what K=2 can achieve on it."""
    count = {}

    def spy(cls, name):
        class S(cls):
            def get_action(self, o, s):
                a = super().get_action(o, s)
                if isinstance(a, attackers.ExploitRemoteService):
                    h = self.host_states[str(a.ip_address)]["hostname"]
                    c = count.setdefault(name, [0, 0])
                    c[0] += h in self.host_service_decoy_status
                    c[1] += isinstance(a.exploit_action_selector, attackers.PIDSelectiveExploitActionSelector)
                return a
        return S
    for name, cls in (("official", attackers.FiniteStateRedAgent), ("repaired", attackers.RepairedRed)):
        roll(CageEnv(spy(cls, name)), 1001, 400)
    assert count["official"][0] > 20 and count["official"][1] == 0
    assert count["repaired"][0] > 0 and count["repaired"][1] == count["repaired"][0]


@pytest.mark.parametrize("m", ["heuristic", "direct", "llm1", "llm2", "hybrid", "oracle2"])
def test_every_method_runs(m):
    r = run_job(dict(J, method=m, model="MOCK"), mock="ok")
    assert r["result"]["epochs"] == 20
    if m in ("direct", "llm1", "llm2", "hybrid"):
        assert r["llm"]["calls"] == 20


def test_shadow_estimators_do_not_change_the_episode():
    a = run_job(dict(J, method="heuristic"))["result"]
    b = run_job(dict(J, method="heuristic", model="MOCK", shadow=["llm2", "filter2"]), mock="ok")
    a.pop("plan_ms"), b["result"].pop("plan_ms")
    assert a == b["result"] and {"llm2/aware", "filter2/mapped"} <= set(b["belief"])
