import json
import math

import numpy as np
import pytest

from dtom.beliefs import AllocFilter, Belief, Tracker, bayes, expit, logit
from dtom.decision import allocate, hybrid, marginal, utility
from dtom.envs.alloc import AllocEnv, AllocParams
from dtom.llm.schema import Malformed, parse_beliefs, parse_ranking
from dtom.runner import run_job
from dtom.stats import holm, paired


class V:
    hosts = ["a", "b", "c"]
    decoys = {"a": 0, "b": 0, "c": 0}

    @staticmethod
    def weight(h):
        return {"a": 1.0, "b": 2.0, "c": 4.0}[h]


def bel(r, m=0.0, a=0.0, c=1.0):
    f = lambda x: x if isinstance(x, dict) else {h: x for h in V.hosts}  # noqa: E731
    return Belief(f(r), f(m), f(a), c, {"interest": 0.1, "mapped": 0.0, "aware": 0.0})


def test_bayes_matches_hand_calculation():
    assert bayes(0.2, 3.0) == pytest.approx(0.6 / (0.6 + 0.8))
    assert expit(logit(0.37)) == pytest.approx(0.37)


def test_marginal_gain_decreases():
    g = [marginal(n) for n in range(5)]
    assert all(x > y > 0 for x, y in zip(g, g[1:]))
    assert g[0] == pytest.approx(1 / 3.5)


def test_utility_depths_nest():
    b = bel(0.5, 0.2, 0.4)
    u0, u1, u2 = (utility(V, b, k) for k in (0, 1, 2))
    for h in V.hosts:
        assert u1[h] == pytest.approx(u0[h] * 0.5 * 0.8)
        assert u2[h] == pytest.approx(u1[h] * 0.6)
    same = utility(V, bel(0.5, 0.2, 0.0), 2)
    assert same == pytest.approx(u1)                 # no suspicion: K=2 equals K=1


def test_low_confidence_pulls_to_base_rate():
    s = bel(0.9, c=0.25).shrunk()
    assert s.interest["a"] == pytest.approx(0.25 * 0.9 + 0.75 * 0.1)


def test_allocate_respects_budget_cap_and_sign():
    assert allocate(V, {"a": 1, "b": 3, "c": 2}, 2) == ["b", "c"]
    assert allocate(V, {"a": 0, "b": -1, "c": 2}, 3) == ["c"]


def test_greedy_is_optimal_for_one_epoch():
    import itertools
    rng = np.random.default_rng(0)
    for _ in range(50):
        u = dict(zip(V.hosts, rng.random(3)))
        best = max(itertools.combinations(V.hosts, 2), key=lambda c: sum(u[h] for h in c))
        assert set(allocate(V, u, 2)) == set(best)


def test_hybrid_switches_only_past_the_margin():
    heur = {"a": 9, "b": 0, "c": 0}
    assert hybrid(V, heur, {"a": 1.0, "b": 1.2, "c": 0}, 1, 0.25) == (["a"], False)
    assert hybrid(V, heur, {"a": 1.0, "b": 1.3, "c": 0}, 1, 0.25) == (["b"], True)


def test_hybrid_may_keep_a_decoy_where_it_is():
    """Regression: placements are renewed each epoch in CAN-Alloc, so the current host must stay eligible."""
    j = dict(exp="t", env="alloc", attacker="L1", method="filterhyb", model="none", budget=1, noise=[0, 0], response="full")
    f = dict(j, method="filter2")
    a = [run_job(dict(j, seed=s), override={"margin": 0.0})["result"]["breach"] for s in range(5000, 5020)]
    b = [run_job(dict(f, seed=s))["result"]["breach"] for s in range(5000, 5020)]
    assert np.mean(np.isclose(a, b)) > 0.6


def test_tracker_pools_log_odds_and_restore_clears_map():
    t = Tracker(0.7)
    t.assimilate(bel(0.5, 0.5, 0.5))
    t.assimilate(bel(0.9, 0.9, 0.9))
    assert t.b.interest["a"] == pytest.approx(expit(0.7 * logit(0.9)))
    t.own_actions([("Restore", "a", True)])
    assert t.b.mapped["a"] < 0.01 < t.b.mapped["b"]


# ---------------- CAN-Alloc
def test_alloc_is_deterministic_and_budgeted():
    j = dict(exp="t", env="alloc", attacker="L2", method="random", model="none", budget=2, noise=[0.3, 0.02], response="full", seed=5001)
    x, y = run_job(j)["result"], run_job(j)["result"]
    x.pop("plan_ms"), y.pop("plan_ms")
    assert x == y
    e = AllocEnv("L1", AllocParams(), 1)
    e.reset(0)
    with pytest.raises(AssertionError):
        e.place(["h0", "h1"])


def test_alloc_scripted_attacker_ignores_decoys():
    """L0 must follow the same path whatever the defender does (common random numbers)."""
    paths = []
    for place in (["h0"], ["h5"], []):
        e = AllocEnv("L0", AllocParams(), 1)
        e.reset(3)
        e.place(place)
        done = False
        while not done:
            _, done = e.step()
        paths.append(e.touched)
    assert paths[0] == paths[1] == paths[2]


def test_breach_probability_is_exact():
    e = AllocEnv("L1", AllocParams(), 3)
    v = e.reset(4)
    done = False
    while not done:
        _, done = e.step()
    assert e.summary()["breach"] == pytest.approx(1 - 0.9 ** e.n_crit)
    assert v.critical and len(v.critical) == 3


def test_alloc_filter_is_a_distribution_and_follows_alerts():
    e = AllocEnv("L1", AllocParams(), 1)
    v = e.reset(0)
    f = AllocFilter(v, e.p)
    v.scan_alert, v.exploit_alert, v.decoy_hit = {"h4"}, set(), set()
    f.update(v)
    assert sum(f.pi.values()) == pytest.approx(1)
    assert max(f.pi, key=f.pi.get) == "h4"
    v.scan_alert, v.decoy_hit = set(), {"h2"}
    f.update(v)
    assert f.a["h2"] == pytest.approx(0.5) and f.a["h1"] == 0


# ---------------- model output
IDS = {"h0": "a", "h1": "b"}


def test_parse_accepts_fences_thinking_and_keeps_last_answer():
    t = '<think>{"beliefs": 1}</think> draft {"beliefs":{"h0":[1,1],"h1":[1,1]}} ```json\n{"beliefs":{"h0":[10,20],"h1":[30,40]},"confidence":50}```'
    b = parse_beliefs(t, IDS, 1, False, {})
    assert b.interest == {"a": 0.10, "b": 0.30} and b.mapped["b"] == 0.40 and b.confidence == 0.5 and b.aware["a"] == 0


@pytest.mark.parametrize("bad", ["no json", '{"beliefs":{"h0":[10,20]}}', '{"beliefs":{"h0":[10,20,5],"h1":[1,2]}}',
                                 '{"beliefs":{"h0":[10,200],"h1":[1,2]}}', '{"beliefs":{"h0":["x",2],"h1":[1,2]}}', '{"beliefs":{"h0":[true,2],"h1":[1,2]}}'])
def test_parse_rejects_malformed(bad):
    with pytest.raises(Malformed):
        parse_beliefs(bad, IDS, 1, False, {})


def test_ranking():
    assert parse_ranking('{"ranking":["h1","h1","h0"]}', IDS, 2) == ["b", "a"]
    with pytest.raises(Malformed):
        parse_ranking('{"ranking":["h9"]}', IDS, 2)


def test_malformed_output_is_repaired_or_counted_never_invented():
    j = dict(exp="t", env="alloc", attacker="L1", method="llm2", model="MOCK", budget=1, noise=[0, 0], response="full", seed=5002)
    r = run_job(j, mock="repair")["llm"]
    assert r["repaired"] == 12 and r["fallback"] == 0 and r["malformed"] == 12
    g = run_job(j, mock="garbage")
    assert g["llm"]["fallback"] == 12 and "llm2/interest" not in g["belief"]


def test_mock_pipeline_never_falls_back_in_normal_mode():
    for env, at, m in (("alloc", "L2", "llm1"), ("alloc", "L2", "hybrid"), ("alloc", "L0", "direct")):
        r = run_job(dict(exp="t", env=env, attacker=at, method=m, model="MOCK", budget=1, noise=[0, 0], response="full", seed=5003), mock="ok")
        assert r["llm"]["calls"] == 12 and r["llm"]["malformed"] == 0


# ---------------- statistics
def test_holm_known_values():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_paired_uses_common_seeds():
    import pandas as pd
    d = pd.DataFrame([dict(method="filter2", model="none", seed=s, y=s + 1.0) for s in range(20)]
                     + [dict(method="heuristic", model="none", seed=s, y=float(s)) for s in range(5, 30)])
    r = paired(d, "filter2", "heuristic", "y")
    assert r["n"] == 15 and r["diff"] == pytest.approx(1) and math.isclose(r["lo"], 1)


def test_analysis_rejects_mock_and_other_protocols(tmp_path):
    from dtom.stats import read_results
    base = dict(protocol="x", model="none", key="k1")
    (tmp_path / "r.jsonl").write_text("\n".join(json.dumps(r) for r in (
        base, dict(base, key="k2", model="MOCK"), dict(base, key="k3", protocol="y"))) + '\n{"cut off')
    rows, sk = read_results([tmp_path], "x")
    assert [r["key"] for r in rows] == ["k1"] and sk == dict(protocol=1, mock=1, broken=1)
