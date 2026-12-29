# Theory: when does learning phi pay?

Everything here concerns **one planning epoch**. Nothing is claimed about long-run optimality, and section 7 shows why it cannot be. `tests/test_theory.py` checks every statement numerically on random instances.

## 0. Setting

H is everything the defender has seen before the epoch. Z in {0, 1}: the opponent does not (0) or does (1) act on decoy suspicion. A is an allocation from a finite set 𝒜 (all sets of at most k hosts). G(A) is the bounded defensive gain of the epoch.

    U_1(A) = E[G(A) | H, Z = 0],     U_2(A) = E[G(A) | H, Z = 1],     Delta(A) = U_2(A) - U_1(A)
    phi = P(Z = 1 | H),              U_x(A) = (1 - x) U_1(A) + x U_2(A)  for x in [0, 1]
    V(x) = max_A U_x(A),             A(x) = a maximiser of U_x,          osc = max_A Delta(A) - min_A Delta(A)

U_1, U_2, V and osc depend on H; we drop it from the notation. K = 1 is the rule A(0), K = 2 is A(1), a static mixture is A(phi_0) with phi_0 fixed in advance, adaptive depth is A(phi_hat) with phi_hat computed from H.

**(A1)** The defender's action depends on H and on its own randomisation only. (Holds by construction: no policy reads Z.)
**(A2)** Z is constant during the epoch. (Exact in the native games; an approximation under gradual or mid-epoch changes.)

**Link to the implementation.** With belief source `rules`, U_1(A) and U_2(A) are sums over hosts in A of w(h) P(next target = h | H, Z), so the setting holds exactly up to particle error, with "next target" standing for the epoch. The v2 formula U(h) = w D r (1 - m)(1 - phi a) is the special case Delta(h) = -w D r (1 - m) a, with the extra assumption that r is the contact rate the attacker *would* have without suspicion. The v2 filter estimates the contact rate it *observes*, which already contains any avoidance. With an opponent that avoids, it therefore counts suspicion twice. This is a limit of the v2 belief source, not of the rule.

## 1. Posterior weighting is Bayes-optimal for the epoch

**Theorem 1.** Under A1 and A2, A(phi) maximises E[G(A) | H] over 𝒜. Among all decision rules based on H, choosing A(phi(H)) maximises the expected gain of the epoch. Only the posterior mean phi matters; any further uncertainty about phi is irrelevant.

*Proof.* By A1, A is independent of Z given H, so for fixed A, E[G(A) | H] = P(Z=0|H) U_1(A) + P(Z=1|H) U_2(A) = U_phi(A). A(phi) maximises it for every H, hence also in expectation over H. If phi itself is uncertain with distribution Q given H, then P(Z = 1 | H) = E_Q[phi] and the same expression holds with the mean. ∎

If G is additive over hosts, U_x(A) = sum over h in A of u_x(h), and A(x) is the set of the k largest positive u_x(h): the greedy allocator is exact.

## 2. When phi cannot matter

**Proposition 2.** (a) If A° is optimal at x = 0 and at x = 1, it is optimal for every x in [0, 1]. Then K = 1, K = 2, every static mixture and every estimator make the same decision.
(b) Let gamma = U_y(A°) - max over A ≠ A° of U_y(A) be the margin of A° = A(y). If |x - y| · max_A |Delta(A) - Delta(A°)| <= gamma, then A° is still optimal at x.
(c) For additive gains, two hosts g, h change order at most once, at x_c = (u_1(h) - u_1(g)) / (Delta(g) - Delta(h)). If no such x_c in (0, 1) separates a chosen host from one left out, the plan does not depend on phi.

*Proof.* U_x(A°) - U_x(A) is affine in x. (a) An affine function that is non-negative at 0 and 1 is non-negative in between. (b) U_x(A°) - U_x(A) = [U_y(A°) - U_y(A)] + (x - y)[Delta(A°) - Delta(A)] >= gamma - |x - y| |Delta(A) - Delta(A°)| >= 0. (c) Solve u_x(h) = u_x(g); top-k membership changes only when a member and a non-member swap. ∎

## 3. Cost of a wrong phi

Let R(x; y) = V(x) - U_x(A(y)): the loss from planning with y when the truth is x.

**Theorem 3.**
(a) R(x; y) = V(x) - V(y) - Delta(A(y)) (x - y). V is convex and piecewise linear, Delta(A(y)) is a subgradient of V at y, so the regret is the Bregman divergence of V.
(b) 0 <= R(x; y) <= |x - y| · |Delta(A(x)) - Delta(A(y))| <= |x - y| · osc <= 2 |x - y| max_A |Delta(A)|.
(c) If suspicion can only lower the gain (Delta(A) <= 0 for all A), then osc <= max_A |Delta(A)|, and the factor 2 can be dropped.

*Proof.* V is a maximum of affine functions of x, hence convex and piecewise linear. U_x(A(y)) = U_y(A(y)) + (x - y) Delta(A(y)) = V(y) + (x - y) Delta(A(y)), which gives (a); R >= 0 because V(x) is a maximum, which is the subgradient inequality. For (b), write
R = [U_x(A(x)) - U_y(A(x))] + [U_y(A(x)) - U_y(A(y))] + [U_y(A(y)) - U_x(A(y))].
The middle term is <= 0. The outer two sum to (x - y)[Delta(A(x)) - Delta(A(y))]. The last inequality is the triangle inequality. (c) If all Delta lie in [-M, 0], their spread is at most M. ∎

The bound suggested for the paper, 2 |phi_hat - phi| max |U_2 - U_1|, is correct. (b) is sharper, and by section 2 the regret is exactly zero whenever no breakpoint lies between phi_hat and phi.

## 4. When learning beats a static mixture

**Theorem 4.** Let A1, A2 hold and let phi = P(Z = 1 | H). For every fixed phi_0,
    E[G(A(phi))] - E[G(A(phi_0))] = E[R(phi; phi_0)] >= 0,
with strict inequality if and only if, with positive probability, A(phi_0) is not optimal at phi. This includes the best static mixture in hindsight.

*Proof.* Condition on H. By Theorem 1 the expected gains are V(phi) and U_phi(A(phi_0)); their difference is R(phi; phi_0) >= 0, and it is zero exactly when A(phi_0) attains V(phi). Take expectations; a non-negative variable has positive mean iff it is positive with positive probability. ∎

A strictly positive value thus needs three things at once: evidence (phi moves away from phi_0), sensitivity (a breakpoint lies between them), and stakes (the plans differ in gain). **This is a statement about exact posteriors.** Estimators are not exact, so we need:

**Theorem 5 (calibration is what counts).** Let phi_hat be any estimate computed from H, D = (U_1, U_2) the epoch's decision problem, and c = P(Z = 1 | phi_hat, D) its calibration curve. For every fixed phi_0,
    E[G(A(phi_hat))] - E[G(A(phi_0))] >= E[R(c; phi_0)] - E[ |phi_hat - c| · osc ].
If phi_hat is calibrated given D (c = phi_hat), adaptive depth is never worse than any static mixture, however little phi_hat knows.

*Proof.* A(phi_hat) and A(phi_0) are functions of (phi_hat, D). For an action that is a function of (phi_hat, D), the expected gain given (phi_hat, D) is E[U_Z(A) | phi_hat, D] = U_c(A), because U_1 and U_2 are fixed by D. So the difference is E[U_c(A(phi_hat)) - U_c(A(phi_0))] = E[R(c; phi_0)] - E[R(c; phi_hat)], and R(c; phi_hat) <= |phi_hat - c| osc by Theorem 3. ∎

**Reading.** Gain = *resolution* of phi_hat, valued by the decision, minus its *miscalibration* times sensitivity. An estimator that drifts without cause (CAGE-4 in v2) has a small first and a large second term: a static mixture is then the better choice. Tempering the evidence (lam < 1) reduces the second term when the likelihood model is too sure of itself.

## 5. How much information is worth

**Proposition 6.** Let q = P(Z = 1) before any evidence and let D not depend on the evidence.
(a) *Learning Z exactly* is worth q V(1) + (1 - q) V(0) - V(q) >= 0 per epoch. An exact posterior phi is worth E[V(phi)] - V(q), which lies between 0 and that value.
(b) *Two competing plans* A (better at small phi) and B (better at large phi) with breakpoint x_c and s = Delta(B) - Delta(A) > 0: V(x) = U_x(A) + s (x - x_c)_+. Knowing Z is worth s q (1 - x_c) if q <= x_c and s (1 - q) x_c if q >= x_c. The maximum over q is s x_c (1 - x_c), at q = x_c.
(c) *Information bound:* E[V(phi)] - V(q) <= osc · E|phi - q| <= osc · sqrt(I(Z; H) / 2), with the mutual information I in nats.

*Proof.* (a) Jensen for the convex V; the upper bound because phi in [0, 1] and convexity give V(phi) <= (1 - phi) V(0) + phi V(1), whose mean is (1 - q) V(0) + q V(1). (b) U_x(B) - U_x(A) is affine with slope s and zero at x_c. Insert into (a). (c) E[V(phi)] - V(q) = E[V(phi) - U_phi(A(q))] = E[R(phi; q)], because E[U_phi(A(q))] = U_q(A(q)) = V(q). Apply Theorem 3(b). E|phi - q| is the expected total variation distance between P(Z | H) and P(Z); Pinsker and Jensen give sqrt(I / 2). ∎

**Consequences we test.**
1. *Population:* no value at q = 0 or 1, most value where the population share is near the breakpoint of the decisions at stake.
2. *Timing:* summed over epochs, the value is at most sum_t osc_t sqrt(I_t / 2). If the large osc_t come first and information comes last, a nearly perfect final estimate is worth almost nothing.
3. *Budget:* with enough decoys for all critical hosts there is one sensible plan, Proposition 2(a) applies, and the value is zero.
4. *Horizon:* I_t cannot decrease on average for a fixed Z, so the per-epoch value of an exact posterior tends to grow with time while osc_t stays up.

## 6. Changing opponents

If Z_t is a two-state Markov chain that flips with probability h per step, independently of the defender, then the recursion p <- p (1 - h) + (1 - p) h, followed by Bayes' rule with the step's likelihood ratio, is the exact posterior P(Z_t = 1 | H_t), and Theorems 1 to 5 apply with it (A2 at the epoch scale). `Switch` implements this. For small h the first step acts as forgetting with factor about 1 - 2h towards phi = 0.5. Exponential forgetting in log odds (v2) is a heuristic for the same purpose.

## 7. What does not follow

- **Not long-run optimal.** The epoch rule ignores that a decoy also produces evidence about Z. Example: two epochs, plan B yields 0.01 less now but reveals Z, and plan A reveals nothing. If knowing Z is worth more than 0.01 in epoch 2, the epoch rule is wrong. The plan also changes the attacker's later beliefs.
- **Better estimates need not improve outcomes.** U_1 and U_2 are themselves estimated. If they are wrong, moving phi towards the truth can lower the realised gain. All results hold for the gain under the defender's own U_1 and U_2; the experiments measure the real one.
- **Not a full recursive model.** Z is one bit.
