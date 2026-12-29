# What can be claimed, and what cannot

## Strongest defensible claims

1. **Learning whether an opponent acts on suspicion can beat every fixed policy, including the best one tuned for the condition.** Confirmed on new seeds in 7 of 14 CAN-Alloc conditions at or above the pre-set 2% (3.2 to 11.7% fewer expected breaches), among them the native game with two decoys (4.5% [3.0, 6.1]). It also beats phi = 0.5 there by 7.4% and the tuned heuristic by 5.9%.
2. **Its main value is robustness.** A fixed phi tuned for the wrong population costs 11.8% and 20.4% with two decoys, against the adaptive method tuned on the same wrong data. The price is about 3 to 4% when no opponent is responsive and the fixed policy was tuned for few or none.
3. **We can say in advance where it cannot help,** and the experiments agree: when the plans coincide for every phi (three decoys, GT-Engage: zero or below 0.01%), when the decisions that matter come before the evidence (DECEPT-RL: even the truth after two moves is worth nothing), and when suspicion rarely arises.
4. **It can hurt, for a reason the theory names.** With a crude opponent model and very clear alerts the adaptive method was 8.6% *worse* than the best fixed phi: confident, miscalibrated inference (Theorem 5). In DECEPT-RL with costly decoys it was 3.1% worse than the tuned phi = 0.9, though 9.2% better than phi = 0.5.
5. **The theory is exact for one epoch:** posterior weighting is optimal, the loss from a wrong phi is a Bregman divergence bounded by |phi_hat - phi| times the spread of U_2 - U_1, learning has positive value exactly when evidence can cross a decision boundary, and calibration is enough to guarantee no harm.

## What must not be claimed

- That adaptive reasoning improves defence in general. **No external public environment shows a gain over the best tuned fixed phi.**
- That the new switching filter is the reason. The v2 estimator is as good, and slightly better in four CAN-Alloc conditions (0.5 to 2.0%, uncorrected). Plain Bayes without forgetting is 1 to 3% better when decoys are always noticed or alerts are lost, and about 1.5% worse when opponents change. Switching pays only for change. The improvement over v2 comes from a better opponent model (`public rules`), used by fixed and adaptive methods alike.
- That it improves with longer interaction or in proportion to the accuracy of phi.
- Long-run optimality, or that better beliefs always give better outcomes.
- Anything about language models yet.

## Remaining weaknesses

1. **All confirmed gains are in CAN-Alloc, our own abstract game.** A reviewer will say so first. The external environments confirm the *boundary* half of the story, not the *benefit* half.
2. **The best results assume that the attacker's decision rule is known** and only its responsiveness is not. With the rough filter the native gain is 0.7% (one decoy) or none (two decoys).
3. **Effects are modest:** about 3 to 5% in the typical favourable case. The planner that is told Z gains only 7.0% in the native two-decoy game, so little more is available there.
4. Two opponent types and one bit of responsiveness. Partial responsiveness is covered only by the gradual schedule.
5. In 1-decoy games the public-rules beliefs are *worse* than the rough filter for every method; with the best belief source for each, the adaptive gain is 0.7%.
6. The heuristic wins when decoys are rarely noticed (2.5%) and when alerts are very clear and beliefs rough (9%).
7. CAGE-4 is underpowered for effects below about 6.6% and has shown no gain from depth in three protocols. In v3 the arm without any decoys even had the best mean score (5.3% better than adaptive, interval -1.1 to 11.4%). With our budget and response playbook CAGE-4 is not evidence that decoys help, and the paper must say so.
8. The one-epoch theory ignores that decoys also generate evidence. Planning for information is open.
9. The avoider in CAGE-4 and the responsiveness schedules are ours.
