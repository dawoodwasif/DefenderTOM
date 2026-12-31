"""The one decision rule used by every method.

    U_K(h) = w(h) * interest(h) * [1 - mapped(h)]^{K>=1} * [1 - phi*aware(h)]^{K>=2} * D(n_h) - c

w(h)   public loss weight of the host
D(n)   gain in the chance that an exploit lands on a decoy when an (n+1)-th decoy is
       added next to about m0 real services: (n+1)/(n+1+m0) - n/(n+m0)
K      reasoning depth. K=0 uses no opponent belief: interest is set to a constant.

The allocator is a greedy top-k on scores and is identical for all methods; a method is a
score function. U is additive over hosts and D is decreasing in n, so greedy is optimal
for one epoch.
"""
from __future__ import annotations

M0 = 2.5
MAX_DECOYS = 4


def marginal(n, m0=M0):
    return (n + 1) / (n + 1 + m0) - n / (n + m0)


def utility(view, belief, depth, phi=1.0, cost=0.0, single=False):
    b = belief.shrunk() if belief is not None else None
    out = {}
    for h in view.hosts:
        n = view.decoys[h]
        u = view.weight(h) * (1.0 if single else marginal(n))
        if depth >= 1:
            u *= b.interest[h] * (1 - b.mapped[h])
        if depth >= 2:
            u *= 1 - phi * b.aware[h]
        out[h] = u - cost
    return out


def allocate(view, scores, k, cap=MAX_DECOYS):
    """Top-k hosts by score among hosts that can still take a decoy. Non-positive scores are skipped."""
    ok = [h for h in view.hosts if view.decoys[h] < cap and scores.get(h, 0) > 0]
    ok.sort(key=lambda h: (-scores[h], h))
    return ok[:k]


def hybrid(view, heuristic_scores, belief_utility, k, margin, cap=MAX_DECOYS):
    """Keep the heuristic plan unless the belief plan is better by a relative margin.

    Gain is judged by the belief's own utility for both plans. Returns (plan, used_belief).
    """
    ph = allocate(view, heuristic_scores, k, cap)
    pb = allocate(view, belief_utility, k, cap)
    gh = sum(max(0, belief_utility[h]) for h in ph)
    gb = sum(max(0, belief_utility[h]) for h in pb)
    if pb and gb > (1 + margin) * gh and gb > 0:
        return pb, True
    return ph, False
