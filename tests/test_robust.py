"""Protocol v4: runner equals v3, defender sees no hidden state, robust selection, theorems 7 to 9, language-model source."""
import inspect
import json

import numpy as np
import pytest

from dtom.adapt import alloc as A
from dtom.robust import game as G
from dtom.robust import learn, llm, predict, static

SW = dict(kind="switch", prior=0.5, hazard=0.02)


@pytest.mark.parametrize("src", ["filter", "rules"])
@pytest.mark.parametrize("phi", [0.3, SW, "truth"])
def test_runner_equals_v3(src, phi):
    Z = np.repeat(np.arange(40)[:, None] % 2, 60, 1).astype(float)
    a, b = G.run(phi, src, 6000, 40, Z, 2, (0.3, 0.02)), A.run(dict(phi=phi), 6000, 40, Z, 2, (0.3, 0.02), beliefs=src)
    assert np.array_equal(a["loss"], b["loss"])


def test_learned_source_reads_only_what_the_defender_sees():
    """The same alerts and placements give the same output, whoever the opponent is; nothing from the simulator is passed in."""
    assert list(inspect.signature(learn.LearnedSource.update).parameters)[1:] == ["scan", "expl", "hit", "dec"]
    assert list(inspect.signature(learn.LearnedSource.utilities).parameters)[1:] == ["crit"]
    src = inspect.getsource(learn.LearnedSource) + inspect.getsource(learn.Features)
    for word in ("true", "Attackers", "Z[", "tgt", ".sus["):
        assert word not in src.replace("np.minimum", ""), word


def test_shadow_does_not_change_the_episode():
    Z = np.ones((30, 60))
    a, b = G.run(0.3, "filter", 6000, 30, Z, 2), G.run(0.3, "filter", 6000, 30, Z, 2, shadow=dict(adaptive=SW))
    assert np.array_equal(a["loss"], b["loss"]) and b["shadow"]["adaptive"]["dec"].any()


def test_seen_attempts_are_unbiased():
    for noise in ((0.0, 0.0), (0.6, 0.05)):          # false alarms included: the first version forgot them and favoured hosts without decoys
        for z in (0.0, 1.0):
            x = G.run(0.5, "filter", 6000, 4000, np.full((4000, 60), z), 2, noise)["x"]
            for d in (True, False):                 # with and without a decoy on the host
                m = x["dec"] == d
                assert abs(x["credit"][m].mean() / x["true"][m].mean() - 1) < (0.08 if noise[0] else 0.03)


def test_static_rules():
    M = {"a": (1.0, 3.0), "b": (2.0, 2.0), "c": (3.0, 1.0), "d": (1.4, 2.4)}
    assert static.pick(M, "tuned", 0.0) == {"a": 1.0} and static.pick(M, "tuned", 1.0) == {"c": 1.0}
    assert static.pick(M, "minimax") == {"b": 1.0} and static.pick(M, "uniform") == static.pick(M, "tuned", 0.5)
    w = static.pick({"a": (1.0, 2.0), "c": (2.0, 1.0)}, "mixed")
    assert abs(w["a"] - 0.5) < 1e-6


def test_theorem_7():
    r = np.random.default_rng(0)
    q = np.linspace(0, 1, 101)
    for _ in range(200):
        L = r.uniform(0.1, 1, (5, 2))
        T = (1 - q) * L[:, :1] + q * L[:, 1:]
        best = T.min(0)
        for reg in (T - best, T / best - 1):
            assert np.allclose(reg.max(1), np.maximum(reg[:, 0], reg[:, -1]))
        r0, r1 = r.uniform(0.1, 1, 2)
        s = np.linspace(0, 1, 2001)
        v = r0 * r1 / (r0 + r1)
        assert abs(np.maximum(s * r0, (1 - s) * r1).min() - v) < 1e-3
        e0, e1 = r.uniform(0, 1, 2)
        if e0 + e1 < 0.98:                           # an informative rule mixed with constants beats v
            a, b = np.meshgrid(np.linspace(0, 1, 101), np.linspace(0, 1, 101))
            ok = a + b <= 1                          # a: weight of "always B", b: weight of "always A"
            x, y = a + (1 - a - b) * e0, b + (1 - a - b) * e1
            assert np.maximum(x * r0, y * r1)[ok].min() < v + 1e-3


def test_theorem_8():
    r = np.random.default_rng(1)
    for _ in range(300):
        U, eps = r.uniform(0, 1, (2, 6)), r.uniform(0, 0.2)
        H = U + r.uniform(-eps, eps, U.shape)
        f, g = r.random(2)
        mix = lambda u, x: (1 - x) * u[0] + x * u[1]  # noqa: E731
        d = H[1] - H[0]
        a = mix(H, g).argmax()
        assert mix(U, f).max() - mix(U, f)[a] <= 2 * eps + abs(f - g) * (d.max() - d.min()) + 1e-12


def test_no_disagreement_means_no_effect():
    """Theorem 9(a): three decoys, one sensible plan."""
    Z = np.ones((50, 60))
    a, b = G.run(0.3, "learned", 6000, 50, Z, 3, shadow=dict(adaptive=SW)), G.run(SW, "learned", 6000, 50, Z, 3)
    assert (a["shadow"]["adaptive"]["dec"] == a["x"]["dec"]).all() and np.array_equal(a["loss"], b["loss"])


def test_pilot_never_deploys_the_adaptive_method(monkeypatch):
    seen, real = [], G.run
    monkeypatch.setattr(predict.G, "run", lambda phi, *a, **k: seen.append(phi) or real(phi, *a, **k))
    predict.pilot(dict(predict.draw_config(1, 11), horizon=30, source="filter"), (6000, 10), (6300, 10))
    assert all(isinstance(x, float) for x in seen)


def test_llm_source():
    q, a = llm.parse('x {"beliefs": {%s}, "acts": 70} y' % ", ".join(f'"h{i}": [12, {i}]' for i in range(8)))
    assert q.shape == (2, 8) and np.allclose(q.sum(1), 1) and a == 0.7
    for bad in ("nothing", '{"beliefs": {"h0": [1, 2]}, "acts": 5}', json.dumps(dict(beliefs={f"h{i}": [10, 200] for i in range(8)}, acts=50))):
        with pytest.raises(ValueError):
            llm.parse(bad)
    box = {}
    def make(c, p, s0, noise):
        box["s"] = llm.LLMSource(c, p, noise, llm.Mock(), 2)
        return box["s"]
    for spec in (SW, dict(kind="stated"), 0.4):
        r = G.run(spec, make, 6000, 1, np.ones((1, 60)), 2)
        assert 0 <= r["loss"][0] < 3 and box["s"].use["calls"] >= 12
    s = llm.SYSTEM.format(W=5)
    assert "not known" in s and "softmax" not in s and "0.15" in s


def test_prompt_holds_no_hidden_state():
    Z = np.ones((1, 60))
    txt = []
    class C(llm.Mock):
        def chat(self, m):
            txt.append(m[1]["content"])
            return super().chat(m)
    G.run(0.5, lambda c, p, s, n: llm.LLMSource(c, p, n, C(), 1), 6000, 1, Z, 1)
    assert all(w not in "".join(txt).lower() for w in ("target", "suspicion", "responsive", "l2", "belief"))
