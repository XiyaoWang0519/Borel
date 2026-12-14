[中文](critic-and-advantage.md) | **English**

# Training signal: the Critic and the estimate of "how much better this play was"

During training, for every play the model makes, it estimates how much better that play was than average (the advantage), then adjusts the probability of playing it by that amount. The current method is GAE: it combines the Critic's value estimates (the Critic is a network that sees all four hands during training and scores a position) with the result the deal actually ended with. After a given play, all four players choose every play by sampling from probabilities, and those random choices bring noise into the advantage estimate.

Q refers to a different kind of Critic: one that scores each available play in the same position separately. With Q, the effect of the later random choices can be averaged out by probability and subtracted (Q-boosting, called VRPO in the paper). Whether it makes the training signal more accurate has to be checked offline first, and only then decided whether it goes into training.

## Known conclusions

- 2026-10-03/04, the old main line u15094 (not the current Lemma): replaying the same position 64 times, about 69% [66%, 71%] of the variance in a single deal's result comes from the four players' random choices. Removing only our side's random choices removes at most about 12%; it only helps if the four players' decisions are chained together. The Q fitted at that time cut the squared error of the estimate by about half, but almost entirely through overall shrinkage; its correlation with the true value was only +0.013 [−0.012, +0.037] higher than the current method, an interval that spans zero, so it was not connected to training. [Design and October results](../reports/vrpo-design-2026-10-04.md)
- 2026-12-09, phases 0-3 of the Borel 2 plan were changed to re-measure on the current Lemma, looking at within-group noise and the regression slope, to avoid mistaking "overall shrinkage" for an improvement. [Plan](../reports/borel2-research-plan-2026-12-09.en.md)

## 2026-12-09: the offline pipeline runs end to end on Lemma

The October scripts were deleted from the repository on November 29 and their interfaces were out of date, so this time they were ported as `eval/q_offline.py` (the play table, fitting and evaluation follow the October approach). Each random play is now "take a position on the cumulative probability table using one uniform random number", and each replay has its own random-number sequence, so the course of a replay depends only on the starting position, the public record, the forced play and its own random numbers.

Checks were run on this machine's CPU with the Lemma u007688 slim archive (`scale-bplus-2026-12-07`), with 6 deals, 4 positions per deal, and 16 replays per position. Two seat rules were run: all four players sampling, and the rule used in training (one learner samples, and each of the others plays the highest-scored play with probability one half). Each took about 50 seconds, and the two results agreed:

| Check | Result |
|---|---|
| Replay a whole deal from the deal onward using the recorded random numbers | 6/6 deals identical (every play and the final level change) |
| The replay's starting position, four hands and public record match the original deal | 48/48 positions all identical |
| Replay from a position using the original deal's subsequent random numbers | 48/48 positions reproduce the original deal |
| All four players play the highest-scored play, replayed twice from the same position | 48/48 identical, showing there is no random source other than play sampling |
| Starting play probabilities: difference between computing one at a time and computing in batch | maximum 7.3×10⁻⁷ |
| Each replay's four-player outcome: same for teammates, opposite for the two teams | all satisfied; the average outcome from the opponents' view is exactly the negative of our side's |
| With zero value estimates and λ=1, the four-player chain and the own-team chain both give every play an advantage equal to the team's result | 12/12 deals satisfied |

The sign of the Critic was also checked (24 positions per seat rule, judging direction only, not a measurement): for the same position, the correlation between the estimates from the actor's view and from the next player's view is −0.93 and −0.89, and from the partner's view +0.94 and +0.83; the actor's estimate correlates with the mean result of the 16 replays at +0.89 and +0.91. The root mean square of the sum of the actor's and next player's estimates is 0.62 and 0.92 levels, not zero: the Critic was trained only on positions where it is its own turn to play, so the next player's view is outside the training distribution. Q's four-player chain uses only the estimate from each play's own actor's view, then flips the sign by team, so it is not affected by this.

The whole pipeline (collection, fitting Q, evaluation) ran end to end with 24 + 8 + 12 deals and 36 ground-truth positions (each replayed 16 + 16 times), in about 1 minute. This little data only shows that the pipeline runs and does not compare methods. At this speed, the formal comparison of 2,000 positions with 48 + 48 replays each would take about 2 hours on this machine (4 processes); confirm before running it. The formal comparison is left for the final Lemma. The raw output was not checked in (temporary directory).
