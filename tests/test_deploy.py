"""The three-way rule and the pilot blocks of protocol v5."""
import numpy as np

from dtom.robust import deploy as D

RULE = dict(z=1.64, model_sd=0.01, deploy_above=0.0, keep_below=0.0)


def test_rule_has_three_answers():
    x = D.recommend(np.array([0.05, -0.05, 0.005]), np.array([0.005] * 3), RULE)
    assert x.tolist() == [1, 0, -1]


def test_more_noise_never_forces_a_decision():
    p = np.linspace(-0.1, 0.1, 41)
    a, b = D.recommend(p, np.full(41, 0.001), RULE), D.recommend(p, np.full(41, 0.05), RULE)
    assert ((b == -1) | (a == b)).all()


def test_seed_blocks_do_not_overlap():
    r = [range(s, s + D.N) for s in D.POOL.values()] + [range(D.TUNE[0], sum(D.TUNE)), range(D.SEEDS[0], sum(D.SEEDS))]
    s = [x for y in r for x in y]
    assert len(s) == len(set(s))
