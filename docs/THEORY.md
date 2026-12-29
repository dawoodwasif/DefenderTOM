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

---
*Sections 8 to 10 were added with protocol v4. Sections 0 to 7 are unchanged.*

## 8. What a static policy can and cannot insure against

Let L(pi, q) be the expected episode loss of policy pi in a population with a share q of responsive opponents, L_z(pi) its loss against kind z, and Pi a finite set of static policies (here: fixed phi). Let L*(q) = min over Pi of L(pi, q).

**Theorem 7.**
(a) L(pi, q) = (1 - q) L_0(pi) + q L_1(pi). For any distribution over populations with mean share m, the average loss equals L(pi, m). Tuning for uniformly weighted populations is the same as tuning at 50%.
(b) The worst population for a given pi is q = 0 or q = 1. The same holds for the absolute regret L(pi, q) - L*(q) and for the relative regret L(pi, q) / L*(q) - 1 (if L* > 0).
(c) *Two plans.* Let A be right for Z = 0 and B for Z = 1, with loss r_0 > 0 for playing B when Z = 0 and r_1 > 0 for playing A when Z = 1. Every static policy, randomised ones included, has worst-case regret at least v = r_0 r_1 / (r_0 + r_1). Playing A with probability r_0 / (r_0 + r_1) attains v.
(d) An adaptive rule that plays B with probability e_0 when Z = 0 and A with probability e_1 when Z = 1 has worst-case regret max(e_0 r_0, e_1 r_1). It beats *every* static policy if and only if this is below v. If its evidence is informative at all (e_0 + e_1 < 1), mixing it with the constant plans gives a rule that does.

*Proof.* (a) Condition on Z; linearity in q. (b) A linear function on [0, 1] is largest at an end point. L* is a minimum of linear functions, hence concave, so L - L* is convex and is largest at an end point. For the ratio, {q : L(pi, q) <= c L*(q)} is the set where the convex function L - c L* is at most 0 (c >= 0), hence an interval; a function with convex sublevel sets is largest at an end point. (c) A static policy plays B with some probability s whatever Z is; its regrets are s r_0 and (1 - s) r_1. Their maximum is smallest where they are equal, at s = r_1 / (r_0 + r_1), with value v. (d) The first two claims are immediate. Static policies are the points of the segment e_0 + e_1 = 1. The equaliser lies strictly inside that segment. If (e_0, e_1) lies below the segment, the triangle spanned by it and the two ends (1, 0), (0, 1) contains points that are smaller than the equaliser in both coordinates. Each is a mixture of the adaptive rule and the constant plans. ∎

**Reading.** Robust tuning moves along the segment: it buys protection against one population with loss in the other. Only information moves a policy below it. How far is an empirical question (experiment E2), and the bar set by v can be low when one of r_0, r_1 is small.

## 9. When the opponent model is itself learned or wrong

Let Û_1, Û_2 be the values the defender computes and suppose |Û_z(A) - U_z(A)| <= eps for every plan and both kinds. Â(x) maximises Û_x, and osc^ is the oscillation of Û_2 - Û_1.

**Theorem 8.** (a) V(phi) - U_phi(Â(phi_hat)) <= 2 eps + |phi_hat - phi| osc^.
(b) For any fixed phi_0, with c as in Theorem 5,
    E[G(Â(phi_hat))] - E[G(Â(phi_0))] >= E[R^(c; phi_0)] - E[|phi_hat - c| osc^] - 2 eps,
where R^ is the regret computed from Û.

*Proof.* (a) U_phi(A(phi)) - U_phi(Â) <= Û_phi(A(phi)) - Û_phi(Â) + 2 eps <= R^(phi; phi_hat) + 2 eps, and Theorem 3(b) applies to Û. (b) For fixed plans A, B: U_c(A) - U_c(B) >= Û_c(A) - Û_c(B) - 2 eps. Take A = Â(phi_hat), B = Â(phi_0), and apply Theorem 5's proof to Û. ∎

**Reading.** Not knowing the opponent's decision rule costs at most 2 eps per epoch on top of the cost of a wrong phi. Adaptation is guaranteed to help only if the value its model promises exceeds 2 eps. The first term says why a better opponent model can be worth more than a better phi; the last says why a promise made by a poor model is not evidence. That is why the diagnostic below scores plans against observed attacks and not against the model.

**Implicit adaptation.** A model that predicts the next target from the history without naming the opponent's kind estimates U_phi directly, with phi the posterior *under the training population*. In a stationary problem with the training population it is therefore as good as explicit adaptation with the same information. The explicit form adds two things: the prior on phi can be changed without retraining, and the hazard of a change can be modelled.

## 10. From one epoch to an episode: what a pilot can predict

Let pi be the policy that plays in the pilot (a fixed phi_0) and pi' the adaptive policy. g_t(H, A) is the expected gain of epoch t, bounded in [0, G_max]. Define the *shadow value*
    S = sum over t of E_pi[ g_t(H_t, A'_t) - g_t(H_t, A_t) ],
where A'_t is the plan pi' would choose at the history H_t that pi created. Let kappa_t = P_pi(A'_t differs from A_t) and tau the first epoch in which they differ.

**Theorem 9.** Let J be the expected total gain of an episode.
(a) If the plans never differ in the pilot (kappa_t = 0 for all t), then J(pi') = J(pi) exactly, over the whole episode.
(b) In general |J(pi') - J(pi) - S| <= 2 G_max · sum over t of P_pi(tau < t) <= 2 G_max · sum over t of min(1, sum over s < t of kappa_s).
(c) S is exact for the last epoch and for any single epoch in which pi' replaces pi, and it equals the sum of the one-epoch values of Theorems 4 and 5.

*Proof.* Couple the two processes by using the same random numbers. Up to and including tau they have the same history, so epoch tau contributes the same difference to J(pi') - J(pi) and to S, and earlier epochs contribute zero to both. This gives (a). After tau, each epoch contributes a number in [-G_max, G_max] to either side, so the two differ by at most 2 G_max, which gives the first bound; the second is the union bound. (c) is the definition. ∎

**Estimating S without the simulator.** Attack attempts on host h in epoch t that show up in the defender's sensors, divided by the public probability that an attempt shows up, are unbiased for the attempts made. If attempts within an epoch do not depend on that epoch's own placement (**A3**, true up to decoy hits and value signals inside the epoch), then for additive gains S is estimated by crediting both plans with the weighted attempts on the hosts they cover.

**What is a theorem and what is a prediction.** (a) is a guarantee: no disagreement, no effect. The sign and size of the effect over an episode are *not* guaranteed: the bound in (b) is loose, and long episodes with many disagreements can depart from S. Whether S predicts episode outcomes well enough to be useful is tested in experiment E3.
