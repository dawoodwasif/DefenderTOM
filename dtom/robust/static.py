"""E2: static policies designed to be robust, and the adaptive method given the same information.

Input everywhere: M[policy] = (mean loss against unresponsive opponents, mean loss against responsive ones) on TUNING seeds.
A population with a share q of responsive opponents has loss (1 - q) M0 + q M1: linear in q, which gives three facts used here
(proofs: docs/THEORY.md, section 8)
  * the average over any set of populations equals the loss at their mean share, so "tuned for uniformly weighted populations"
    is the policy tuned at 50%;
  * the worst population of a fixed policy is q = 0 or q = 1;
  * so is the population with the largest regret.
Rules (each picks one policy, from tuning data only):
  tuned(q)        smallest loss at the training share q
  half            phi = 0.5
  uniform         smallest average loss over all shares
  minimax         smallest worst-case loss
  regret          smallest worst-case regret against the best fixed phi for each share
  mixed           randomised: one phi drawn per episode from the distribution with the smallest worst-case regret (linear programme).
                  Not asked for, but it is the strongest static policy there is, so leaving it out would flatter the adaptive method.
"""
import numpy as np
from scipy.optimize import linprog


def loss_at(m, q):
    return (1 - q) * m[0] + q * m[1]


def pick(M, rule, q=0.5):
    """M: {policy name: (loss0, loss1)}. Returns {policy: weight}."""
    k = list(M)
    a = np.array([M[x] for x in k], float)                       # [policies, 2]
    reg = a / a.min(0) - 1                                       # regret relative to the best candidate for each kind
    if rule == "tuned":
        s = loss_at(a.T, q)
    elif rule == "uniform":
        s = a.mean(1)
    elif rule == "minimax":
        s = a.max(1)
    elif rule == "regret":
        s = reg.max(1)
    elif rule == "mixed":
        n = len(k)
        r = linprog(np.r_[np.zeros(n), 1.0], np.c_[reg.T, -np.ones(2)], np.zeros(2), np.r_[np.ones(n), 0.0][None], [1.0], bounds=[(0, 1)] * n + [(None, None)])
        return {k[i]: float(w) for i, w in enumerate(r.x[:-1]) if w > 1e-6}
    else:
        raise ValueError(rule)
    return {k[int(np.argmin(np.round(s, 12)))]: 1.0}
