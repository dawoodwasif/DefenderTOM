"""Numerical checks of docs/THEORY.md on random instances."""
import numpy as np
import pytest

R = np.random.default_rng(0)


def inst(m=6, neg=False):
    U1 = R.random(m)
    return U1, U1 * R.random(m) if neg else R.random(m)


U = lambda U1, U2, x: (1 - x) * U1 + x * U2  # noqa: E731
best = lambda U1, U2, x: int(np.argmax(U(U1, U2, x)))  # noqa: E731


def reg(U1, U2, x, y):
    return U(U1, U2, x).max() - U(U1, U2, x)[best(U1, U2, y)]


def test_regret_identity_and_bounds():
    for i in range(3000):
        U1, U2 = inst(neg=i % 2)
        x, y = R.random(2)
        D, V = U2 - U1, lambda z: U(U1, U2, z).max()
        r = reg(U1, U2, x, y)
        assert r == pytest.approx(V(x) - V(y) - D[best(U1, U2, y)] * (x - y), abs=1e-12)
        sharp = abs(x - y) * abs(D[best(U1, U2, x)] - D[best(U1, U2, y)])
        assert -1e-12 <= r <= sharp + 1e-12 <= abs(x - y) * np.ptp(D) + 2e-12 <= 2 * abs(x - y) * abs(D).max() + 3e-12
        if i % 2:
            assert np.ptp(D) <= abs(D).max() + 1e-12


def test_invariance_conditions():
    for _ in range(3000):
        U1, U2 = inst(4)
        a = best(U1, U2, 0)
        if a == best(U1, U2, 1):
            assert all(best(U1, U2, x) == a for x in np.linspace(0, 1, 21))
        y, x = R.random(2)
        a, D, u = best(U1, U2, y), U2 - U1, U(U1, U2, y)
        gamma = u[a] - np.delete(u, a).max()
        if abs(x - y) * abs(D - D[a]).max() <= gamma:
            assert U(U1, U2, x)[a] >= U(U1, U2, x).max() - 1e-12


def _signal(q, m=5):
    """A random finite experiment: P(H | Z) and the exact posterior."""
    p0, p1 = R.dirichlet(np.ones(m)), R.dirichlet(np.ones(m))
    pH = (1 - q) * p0 + q * p1
    return pH, q * p1 / pH, p0, p1


def test_value_of_learning_and_information_bound():
    for _ in range(1500):
        U1, U2 = inst()
        q = R.uniform(0.05, 0.95)
        pH, phi, p0, p1 = _signal(q)
        V = lambda z: U(U1, U2, z).max()  # noqa: E731
        adaptive = sum(ph * V(f) for ph, f in zip(pH, phi))
        for s in np.linspace(0, 1, 11):
            static = sum(ph * U(U1, U2, f)[best(U1, U2, s)] for ph, f in zip(pH, phi))
            differs = any(reg(U1, U2, f, s) > 1e-12 for f in phi)
            assert adaptive >= static - 1e-12 and (adaptive > static + 1e-14) == differs
        voi, perfect = adaptive - V(q), q * V(1) + (1 - q) * V(0) - V(q)
        I = sum((1 - q) * a * np.log(a / h) + q * b * np.log(b / h) for a, b, h in zip(p0, p1, pH))
        osc = np.ptp(U2 - U1)
        assert -1e-12 <= voi <= perfect + 1e-12
        assert voi <= osc * (pH @ abs(phi - q)) + 1e-12 <= osc * np.sqrt(I / 2) + 2e-12


def test_two_plan_formula():
    for _ in range(2000):
        a1, a2, b1, b2 = R.random(4)
        if not (a1 > b1 and b2 > a2):
            continue
        U1, U2 = np.array([a1, b1]), np.array([a2, b2])
        s = (b2 - b1) - (a2 - a1)
        xc, q = (a1 - b1) / s, R.random()
        v = q * U2.max() + (1 - q) * U1.max() - U(U1, U2, q).max()
        assert v == pytest.approx(s * q * (1 - xc) if q <= xc else s * (1 - q) * xc)
        assert v <= s * xc * (1 - xc) + 1e-12


def test_calibration_bound():
    """Theorem 5 with an arbitrary, possibly badly miscalibrated estimate."""
    for _ in range(1500):
        U1, U2 = inst()
        q = R.uniform(0.05, 0.95)
        pH, c, _, _ = _signal(q)
        hat, s = R.random(len(c)), R.random()       # distinct values, so c is the calibration curve
        gain = sum(p * (U(U1, U2, k)[best(U1, U2, h)] - U(U1, U2, k)[best(U1, U2, s)]) for p, k, h in zip(pH, c, hat))
        low = sum(p * (reg(U1, U2, k, s) - abs(h - k) * np.ptp(U2 - U1)) for p, k, h in zip(pH, c, hat))
        assert gain >= low - 1e-12


def test_switch_filter_is_the_exact_posterior():
    from dtom.adapt.estimators import Switch
    h, d = 0.1, R.normal(size=12)
    s = Switch(1, 0.4, h)
    p = np.array([0.6, 0.4])
    T = np.array([[1 - h, h], [h, 1 - h]])
    for x in d:
        s.step(np.array([x]))
        p = (p @ T) * np.array([1.0, np.exp(x)])
        p /= p.sum()
        assert s.phi[0] == pytest.approx(p[1], abs=1e-9)
