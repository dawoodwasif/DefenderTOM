"""phi_t: likelihood form, identifiability, use in the utility; and the v2 corrections."""
import math

import pytest

from dtom.beliefs import AllocFilter, Belief, CageFilter, PhiFilter, logit
from dtom.decision import utility
from dtom.envs.alloc import AllocEnv, AllocParams
from dtom.ext.common import Phi
from dtom.llm.prompts import belief_system
from dtom.llm.schema import Malformed, parse_beliefs
from dtom.runner import run_job

J = dict(exp="t", env="alloc", attacker="L2", method="filterA", model="none", budget=1, noise=[0, 0], response="full", seed=5003)


def test_phi_is_the_bayes_posterior_without_forgetting():
    f, g = PhiFilter(0.5, 1.0), Phi(0.5, 1.0)
    num = den = 1.0
    for a, b in ((0.3, 0.6), (0.9, 0.5), (0.2, 0.25)):
        f.update(math.log(a), math.log(b))
        g.update(a, b)
        num, den = num * a, den * b
    assert f.phi == pytest.approx(num / (num + den)) == pytest.approx(g.phi)


def test_forgetting_returns_to_the_prior():
    f = PhiFilter(0.3, 0.8)
    f.update(math.log(0.9), math.log(0.1))
    assert f.phi > 0.7
    for _ in range(60):
        f.update(0.0, 0.0)
    assert f.phi == pytest.approx(0.3, abs=1e-3)


def test_phi_does_not_move_without_suspicion():
    """No decoy was ever hit, so nothing distinguishes the hypotheses."""
    e = AllocEnv("L1", AllocParams(), 1)
    v = e.reset(3)
    f = AllocFilter(v, e.p)
    done = False
    while not done:
        v, done = e.step()              # no decoys placed
        f.update(v)
        assert f.act.phi == pytest.approx(0.5)


def test_phi_direction():
    """After a noticed decoy hit, returning to the host speaks against phi, staying away speaks for it."""
    def run(alert):
        e = AllocEnv("L1", AllocParams(), 1)
        v = e.reset(3)
        f = AllocFilter(v, e.p)
        c = sorted(v.critical)
        v.scan_alert, v.exploit_alert, v.decoy_hit = set(), set(), {c[0]}
        f.update(v)
        for _ in range(8):
            v.scan_alert, v.decoy_hit = {alert(c)}, set()
            f.update(v)
        return f.act.phi
    assert run(lambda c: c[0]) < 0.45 < 0.5 < run(lambda c: c[1])


class V:
    hosts, decoys = ["a", "b"], {"a": 0, "b": 0}

    @staticmethod
    def weight(h):
        return 1.0


def test_adaptive_utility_interpolates_fixed_depths():
    b = Belief({"a": 0.5, "b": 0.4}, {"a": 0.0, "b": 0.0}, {"a": 0.9, "b": 0.1})
    u1, u2 = utility(V, b, 1), utility(V, b, 2, 1.0)
    for f in (0.0, 0.3, 1.0):
        u = utility(V, b, 2, f)
        for h in V.hosts:           # the mixture over the two opponents, term by term
            assert u[h] == pytest.approx((1 - f) * u1[h] + f * u2[h])


def test_fixed_methods_equal_the_limits_of_phi():
    a = run_job(dict(J, method="filter2"))["result"]
    b = run_job(J, override={"phi_prior": 0.999999, "phi_forget": 1e-9})["result"]
    assert a["breach"] == pytest.approx(b["breach"])


def test_phi_record_and_stated_phi():
    r = run_job(J)
    assert len(r["phi"]["filterA"]) == 12 and all(0 < x < 1 for x in r["phi"]["filterA"])
    m = run_job(dict(J, method="hybridA", model="MOCK"), mock="ok")
    assert {"hybridA", "hybridA:stated"} == set(m["phi"])
    x = run_job(dict(J, method="llmA", model="MOCK"), mock="ok")
    assert set(x["phi"]) == {"llmA"}


def test_prompt_has_no_hint_and_states_false_identification():
    for d in (1, 2):
        p = belief_system("cage", d, 25)
        assert "quiet most of the time" not in p and "probability 0.1" in p
    assert '"acts"' in belief_system("alloc", 2, 5) and '"acts"' not in belief_system("alloc", 1, 5)


def test_acts_is_required_at_depth_two():
    ids = {"h0": "a"}
    assert parse_beliefs('{"beliefs":{"h0":[1,2,3]},"acts":70}', ids, 2, False, {}).acts == pytest.approx(0.7)
    with pytest.raises(Malformed):
        parse_beliefs('{"beliefs":{"h0":[1,2,3]}}', ids, 2, False, {})


def test_probe_can_flag_a_host_without_decoys():
    class W:
        hosts, zone = ["x", "y"], {"x": "z", "y": "z"}
        decoys = {"x": 0, "y": 3}
        conn_alert, proc_alert, analysed, completed = set(), set(), {"x": True, "y": True}, []
    f = CageFilter(W, 25)
    a0 = f.a["x"]
    for _ in range(20):
        f.update(W)
    assert a0 < f.a["x"] < f.a["y"]
    flag = 1 - (1 - f.P_MISTAKE) ** f.N_SERVICES
    assert 0.2 < flag < 0.25 and logit(0.5) == 0
