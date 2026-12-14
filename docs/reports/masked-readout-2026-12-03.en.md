[中文](masked-readout-2026-12-03.md) | **English**

# Does the Model Read Out the Masked "Who Played What" Information? (2026-12-03)

## Conclusion

In u20212 and u8809 from the November 30 training line, the internal state used to make decisions carries **only a little** of the information "which ranks each player has played this deal". Guessing it from the unmasked inputs alone (cards not yet seen, how many cards each player has left, and so on) explains 36.8% of the variation. Adding the model's internal state raises that only to 38.5%. Giving the masked part directly gives 99%. u20212 is slightly higher than u8809 (adding the state explains 1.7 percentage points more for u20212, 0.8 for u8809). Only one split was used this time, and no interval was computed.

Inferred (not measured directly): this line plays without really knowing "which player has played which ranks"; it knows only which cards in total are still unseen and how many cards each player has left. The scoring part can read history only from this state, so information that did not enter the state cannot be used. Giving the model this information directly (removing the mask, or using the paper's rank-by-rank layout) may leave room for improvement.

## Method

- Checkpoints: u20212 (SHA-256 `88e7d5e8…`, slim copy `15203aee…`) and u8809 (slim copy, see [u8809 evaluation](greedy-fresh-u8809-2026-12-02.en.md)).
- Each checkpoint plays all four seats itself, 60 self-play matches (seeds starting at 2026120401, one per match), on the local CPU, about 16 minutes each. Each time the model plays a card, we record the state it used to decide (512 dimensions; the scoring part reads history only from here), the full observation (including the part masked during training and play), and the match number. u20212 has 51,919 decisions in total, u8809 has 49,507.
- What is being guessed: at each decision, how many cards of each rank the next player, partner, and previous player have played this deal (3 players x 15 ranks, 2 through A plus the small joker and big joker). This is exactly the masked part; from the unmasked part alone one can compute the total of the three players but not tell who played them. We also guess each of the three players' previous play type.
- Readout method: linear regression (with shrinkage, strength chosen on validation matches held out within the training matches), split by match: 48 training matches, 12 test matches. A two-layer small network was also run; the direction of the result is the same, but the small network overfits on the unmasked inputs, so the linear result is used.

## Results

Linear readout, 12 test matches:

| Input | u20212 variance explained | u20212 rank cells all correct | u8809 variance explained | u8809 rank cells all correct |
|---|---:|---:|---:|---:|
| Unmasked part only | 36.8% | 41.9% | 36.2% | 42.4% |
| Internal state only | 33.7% | 43.2% | 32.0% | 43.0% |
| Unmasked part + internal state | **38.5%** | **44.4%** | **37.0%** | **44.2%** |
| Full observation (upper bound, small network) | 99.3% | 99.8% | 99.2% | 99.6% |

"Variance explained" is the share of variance explained by the guesses (R²). "Rank cells all correct" counts only cells where the other three players together played that rank (only those cells have a "who played it" question), and is the share where the rounded prediction equals the true number of cards.

Previous play type (small network, average of 3 seeds): unmasked part only 86.1%, internal state only 90.3%, full observation 99.8% (u20212); for u8809, 85.4%, 90.0%, 99.8%. The information about the current trick is not masked and already contains most of the previous play, so the baseline is high to begin with.

## Limitations

- Only one match-level split was used and no interval was computed; the difference between u20212 and u8809 is small and does not show that the readout ability is getting stronger.
- The readers are linear and a small network. A stronger reader might find more, but the scoring part is itself only a few layers of network, and information that a linear reader cannot read it probably cannot use either.
- The positions in self-play have a different distribution from those against DanLM.
- Only things within this deal were asked, not the previous deal (the kind of question tested on November 14).

## Data and code

- [Results](data/masked-readout-2026-12-03/results.json): both the linear and small-network sets, all metrics for each checkpoint and each input.
- [Collection and small-network readout](data/masked-readout-2026-12-03/masked_probe.py) · [Linear readout](data/masked-readout-2026-12-03/ridge_probe.py): `collect` plays self-play with `eval.arena.play_matches` and records by hooking onto `decision_states`; the training code is unchanged.
- The raw state files (about 200 MB per checkpoint) were staged only on this machine and were not saved to `.work/`.
