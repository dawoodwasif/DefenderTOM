"""External environments. Skipped where a package or the download is missing; run in each environment (see envs/)."""
import ast
import inspect
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dtom" / "ext"))
has = lambda d: (ROOT / "external" / d).exists()  # noqa: E731


# ---------------- GT-Engage
gte_only = pytest.mark.skipif(not has("gt_engage"), reason="run scripts/fetch_external.py")


@gte_only
def test_gte_vectorised_attacker_and_belief_match_the_release():
    from dtom.ext import gte
    c = gte.load()
    from attacker import ATTACKER_ACTIONS, Attacker
    from environment import Environment
    from signals import update_attacker_belief
    r = random.Random(1)
    for _ in range(500):
        a, e, p, t = r.choice(c["A"]), r.choice(c["V"]), r.random(), r.randrange(5)
        k = [a[x] for x in c["keys"]]
        at = Attacker(0, *k, a["obj"])
        en = Environment(e["S1"], e["S2"], e["Sweetness"], e["C"], e["S1"] * e["Sweetness"], False, e["asset_value_if_real"], 2.0)
        x = [at.expected_utility(z, en, p) + at.delta * at._forecast_future(en, p, z) + at._exploration_bonus(z, t, p) for z in ATTACKER_ACTIONS]
        y = gte.totals(c["bank"][[c["index"][tuple(k)]]], *gte.own_state(en), np.array([p]), t)[:, 0]
        assert np.allclose(x, y)
        s = dict(latency=r.random(), jitter=r.random(), banner_noise=r.random(), sweetness_signal=r.random())
        q = gte.move_p(np.array([p]), en.honey.C, s["latency"], s["jitter"], 1 - s["banner_noise"], np.array([s["sweetness_signal"]]))[0]
        assert q == pytest.approx(update_attacker_belief(p, s, en, at))


@gte_only
def test_gte_payoff_and_transition_tables_match_the_release():
    from dtom.ext import gte
    c = gte.load()
    a, d, v = gte.sample(700001)
    for i in range(0, 46, 5):
        g = c["Game"](a, d, v, 5)
        e = gte.own_state(g.env)
        for k, act in enumerate(gte.ACT[:4]):
            sig = dict(sweetness_signal=0.3, honey_hint=0.2)
            want = g._defender_step_utility(act, *c["subs"][i], sig)
            assert want == pytest.approx(c["gain"][k, i] + g.p_honey * e[3] + 0.4 * (0.5 - 1))
        g.update_environment_mitre(*c["subs"][i])
        g.env.advance_time()
        assert np.allclose(gte.own_state(g.env), gte.advance(*e[:4], c["eff"][i]))


@gte_only
def test_gte_planner_ignores_the_true_belief():
    from dtom.ext import gte
    c = gte.load()
    a, d, v = gte.sample(700002)
    out = []
    for b in (None, [0.0], [1.0]):
        g = c["Game"](a, d, v, 5)
        p = gte.Planner(g.defender, "kA", 1)
        out.append([p.choose_action(g.env, b, x, t) for t, x in enumerate(["RECON", "TEST", "RECON"])])
    assert out[0] == out[1] == out[2]


@gte_only
def test_gte_language_model_path():
    from dtom.ext import gte_llm
    for m in ("watch", "direct", "llm1", "llm2", "llmA"):
        r, rec, use = gte_llm.episode(m, 700003, gte_llm.Mock("repair"))
        assert use["calls"] <= 10 and use["fallback"] == 0 and use["repaired"] == use["malformed"]
    with pytest.raises(gte_llm.Malformed):
        gte_llm.parse('{"p": 40, "ignore": [60, 20], "act": [70, 15, 3, 10, 2], "acts": 55}')
    s = gte_llm.SYSTEM + gte_llm.ASK + gte_llm.history((0.1, 0.2, 3, 0.4, 1), ["RECON"], [], 0)
    assert "true belief" not in s


# ---------------- DECEPT-RL
dec = pytest.mark.skipif(not has("decept_rl"), reason="run scripts/fetch_external.py")


@dec
def test_decept_policy_never_reads_the_attacker_label():
    pytest.importorskip("gymnasium"), pytest.importorskip("networkx")
    from dtom.ext import decept
    names = {n.attr for n in ast.walk(ast.parse(inspect.getsource(decept.Planner))) if isinstance(n, ast.Attribute)}
    assert not names & {"attacker_policy", "attacker_pos", "is_decoy"}


@dec
def test_decept_phi_recovers_the_released_attackers():
    pytest.importorskip("gymnasium"), pytest.importorskip("networkx")
    from dtom.ext import decept
    f = {o: np.mean([decept.episode(o, "kA", s)[1]["kA"][-1] for s in range(700000, 700012)]) for o in ("shortest", "stealthy")}
    assert f["shortest"] < 0.3 and f["stealthy"] > 0.7


# ---------------- YAWNING TITAN
yts = pytest.mark.skipif(not has("yt"), reason="run scripts/fetch_external.py")


@yts
@pytest.mark.parametrize("order", ["Blue_Red", "Red_Blue"])
def test_yt_model_covers_the_simulator(order):
    """Every observed transition must have positive probability under the public rules, with red ignoring decoys."""
    pytest.importorskip("yawning_titan" if False else "gym"), pytest.importorskip("tinydb")
    from dtom.ext import yt
    env, M, enc = yt.setup("diamond", 4, order)
    r, k = random.Random(0), M.k
    random.seed(0)
    p = yt.Planner(M, "k1")
    def true_state():
        o = np.asarray(env.network_interface.get_current_observation(), float).flatten()
        c, d = p.state(o)
        return sum(1 << i for i in range(k) if c[i]) + sum(1 << (k + i) for i in range(k) if d[i])
    env.reset()
    for _ in range(300):
        s, a = true_state(), r.randrange(2 * k + 1)
        n = 0 if a == 0 else (enc["restore"][a - 1] if a <= k else enc["decoy"][a - 1 - k])
        _, _, done, _ = env.step(n)
        assert M.likelihood(s, a, true_state(), 0.0) > 0
        if done:
            env.reset()
