"""Numerical check of the statements in Section 5 and 6 of main-v1 on random finite instances (exact expectations, no sampling)."""
import numpy as np

rng = np.random.default_rng(1)
worst = dict(value=9, regret=9, timing=9, wrong=9, static=9, adaptive=9)
strict = third = 0
for _ in range(20000):
    nH, nA = rng.integers(2, 6), rng.integers(2, 5)
    pH, phi = rng.dirichlet(np.ones(nH)), rng.beta(.5, .5, nH)                           # histories, exact posteriors
    U = rng.normal(size=(2, nH, nA)) * rng.choice([.2, 1, 3])                             # true U_1, U_2: depend on the history
    u = lambda x, W=U: (1 - x)[:, None] * W[0] + x[:, None] * W[1]                        # noqa: E731
    q, f0 = pH @ phi, rng.random()
    osc = np.ptp(U[1] - U[0], axis=1)
    i = np.arange(nH)
    plan = lambda x, W=U: u(np.broadcast_to(x, nH).astype(float), W).argmax(1)            # noqa: E731
    gain = lambda A: pH @ u(phi)[i, A]                                                    # noqa: E731
    d = gain(plan(phi)) - gain(plan(f0))
    worst["value"] = min(worst["value"], d)
    crossing = (u(phi)[i, plan(f0)] < u(phi).max(1) - 1e-12).any()
    strict += (d > 1e-12) != crossing
    y = rng.random(nH)
    R = u(phi).max(1) - u(phi)[i, plan(y)]
    worst["regret"] = min(worst["regret"], (np.abs(phi - y) * osc - R).min())
    kl = phi * np.log(np.maximum(phi, 1e-300) / q) + (1 - phi) * np.log(np.maximum(1 - phi, 1e-300) / (1 - q))
    worst["timing"] = min(worst["timing"], osc.max() * np.sqrt(pH @ kl / 2) - (gain(plan(phi)) - gain(plan(q))))   # forecasts may depend on H
    # wrong estimates and models: groups of histories share (phi_hat, U_hat)
    g = rng.integers(0, 2, nH)
    base = U[:, rng.integers(0, nH, 2)] + rng.normal(size=(2, 2, nA)) * .3
    Uh, ph = base[:, g], rng.random(2)[g]
    eps = np.abs(Uh - U).max()
    c = np.array([pH[g == k] @ phi[g == k] / pH[g == k].sum() for k in g])
    oh = np.ptp(Uh[1] - Uh[0], axis=1)
    lhs = gain(plan(ph, Uh)) - gain(plan(f0, Uh))
    res = u(c, Uh).max(1) - u(c, Uh)[i, plan(f0, Uh)]
    worst["wrong"] = min(worst["wrong"], lhs - (pH @ res - pH @ (np.abs(ph - c) * oh) - 2 * eps))
    # static floor, two plans
    r0, r1, e0, e1 = rng.random(4)
    v, s, Q = r0 * r1 / (r0 + r1), rng.random(), np.linspace(0, 1, 101)
    reg = lambda a, b: ((1 - Q) * a * r0 + Q * b * r1 - np.minimum(Q * r1, (1 - Q) * r0)).max()  # noqa: E731
    worst["static"] = min(worst["static"], reg(s, 1 - s) - v)
    worst["adaptive"] = min(worst["adaptive"], -abs(reg(e0, e1) - max(e0 * r0, e1 * r1)))
    h = rng.random() * min(r0, r1)                                                        # a third, hedging plan with regret h against both kinds
    third += h < v
print({k: float(np.round(x, 12)) for k, x in worst.items()}, "all should be >= 0 up to rounding")
print("strictness mismatches", strict, "| third plan below the two-plan floor in", third, "of 20000 instances")
