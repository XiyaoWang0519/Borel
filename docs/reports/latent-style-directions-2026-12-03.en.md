[中文](latent-style-directions-2026-12-03.md) | **English**

# Can Adding a Random Direction Inside the Model Produce a Strong Player with Its Own Style (2026-12-03)

Afternoon of December 3, 2026, Toronto. Local evaluation only, no training. This is a preliminary test for the [opponent styles plan](opponent-styles-plan-2026-12-03.en.md): the personality is not defined by people, but taken as a direction in the model's internal representation.

**Conclusion: it can produce a stable style, and half of the directions are not noticeably weaker; but most of the differences among this batch of random directions fall on the same "aggressive-passive" axis, so the diversity is not yet enough.**

## What was done

- Model: u16740 of the November 30 training line (1.097 billion decisions), evaluation copy SHA-256 beginning `23dfd01c85f49db1`. Code commit `0dde43d`.
- Method: before each play, the model computes the situation into a 512-dimensional internal state and then scores each candidate. At test time a fixed direction is added to this state, the same for the whole batch of hands: `state + strength × state length × direction`. No weight is changed.
- How directions are drawn: u16740 first played 6 matches against itself, collecting 4,116 real internal states, and the way they vary was computed (the top 8 principal directions account for 53% of the variation, the top 32 for 81%). Directions are drawn at random following this pattern of variation, i.e. "directions along which real situations already vary".
- Games: each direction played DanLM v1 on the first 200 deals of the standard deal set (seed 2026111001), swapping seats on each deal, 400 deals in all, with the higher score of the two sides taken. The unmodified original served as the control on the same 400 deals, paired deal by deal. Intervals come from 5,000 resamples over deals.
- 12 random directions × two strengths (0.5 and 1.0), 24 groups and 9,600 deals in total, 20 minutes on the Mac.

Three ways of modifying the model were tried first (80 deals each); only the one above clearly had an effect:

| Method | Strength | Share of plays that differ from the original |
|---|---|---|
| Completely random direction added to the internal state | 1.0 | 7.5% |
| Direction drawn from the real pattern of variation, added to the internal state | 0.5 | 12.2% |
| Random offset added to the last-layer scoring weights | 1.0 | 4.3% |

(The original compared against itself also differs by about 3%, caused by plays that differ only in suit for the same rank.)

## Results (strength 0.5, 400 deals per direction)

The original scored −0.170 levels per deal on these 400 deals. "Change" is the per-deal level difference paired with the original.

| Direction | Strength change [95% interval] | Plays differently | Bombs per deal | Pass when opponent's cards are on top | Beat partner's cards | Lead single | Lead pair | Lead straight | Play big joker with hand ≥20 cards |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | — | 2.7% | 3.14 | 44.9% | 14.4% | 42.2% | 17.4% | 7.3% | 32.8% |
| 6 | −0.003 [−0.20, +0.19] | 15.5% | 2.92 | 51.9% | 13.2% | 44.6% | 16.7% | 6.1% | 44.8% |
| 8 | −0.025 [−0.20, +0.16] | 11.2% | 3.19 | 43.2% | 16.0% | 41.9% | 18.6% | 8.3% | 32.8% |
| 1 | −0.030 [−0.20, +0.15] | 11.8% | 3.04 | 41.1% | 19.6% | 42.4% | 16.1% | 8.6% | 29.6% |
| 5 | −0.030 [−0.21, +0.15] | 13.7% | 2.90 | 49.4% | 17.2% | 48.8% | 15.0% | 6.5% | 34.1% |
| 3 | −0.050 [−0.23, +0.13] | 18.0% | 3.02 | 52.2% | 12.2% | 43.8% | 21.1% | 5.7% | 43.2% |
| 4 | −0.102 [−0.30, +0.10] | 18.4% | 3.20 | 35.7% | 20.4% | 47.3% | 15.2% | 8.1% | 29.6% |
| 12 | −0.135 [−0.35, +0.09] | 15.7% | 3.24 | 33.4% | 20.2% | 45.0% | 15.2% | 8.6% | 29.8% |
| 11 | −0.205 [−0.39, −0.03] | 15.3% | 3.14 | 39.1% | 20.6% | 34.4% | 20.1% | 9.7% | 27.4% |
| 7 | −0.297 [−0.50, −0.09] | 19.5% | 3.19 | 36.3% | 20.6% | 39.0% | 19.3% | 9.2% | 28.5% |
| 2 | −0.535 [−0.74, −0.34] | 25.8% | 2.46 | 58.3% | 9.9% | 46.0% | 17.4% | 4.8% | 40.1% |
| 9 | −0.623 [−0.83, −0.41] | 24.7% | 2.49 | 58.5% | 11.9% | 36.9% | 19.9% | 6.2% | 39.7% |
| 10 | −1.090 [−1.29, −0.89] | 35.0% | 2.01 | 63.3% | 11.3% | 46.7% | 17.6% | 4.3% | 43.8% |

What was measured:

1. **The style really changed, and it is stable.** Split each direction's 400 deals into two halves by deal number and compute the style statistics for each half: if a direction passes more in one half, it also passes more in the other. Across the 12 directions, the correlation between the two halves is between 0.78 and 1.00 (pass rate and the share of bombing opponents are 1.00, leading pairs is lowest at 0.78). This is not random jitter; the same direction plays the same style every time.
2. **The style differences are not small.** The share of passes when the opponent's cards are on top ranges from 33% to 63% (original 45%); the share of beating partner's cards from 10% to 21% (original 14%); leading singles from 34% to 49%; playing the big joker while many cards remain from 27% to 45%.
3. **Half of the directions showed no measurable weakening.** 5 of the 12 have a strength change within −0.05, with an interval of about ±0.19, so no difference from the original can be measured, yet 11% to 18% of their plays differ from the original. Two more are at −0.10 and −0.14, with intervals spanning zero. The other 5 are clearly weaker.
4. **The ones that lose the most are the "too passive" ones.** Directions 2, 9 and 10 pass 58% to 63% of the time and bomb only 2.0 to 2.5 times per deal, losing 0.5 to 1.1 levels.
5. **Strength 1.0 is clearly weaker in almost all cases** (11 of 12, −0.4 to −2.8 levels; the mildest is −0.17 [−0.36, +0.02]). Strength 0.5 is already close to the upper limit most directions can tolerate.

## How "different" these directions are

Decomposing the changes of the 12 directions across the 11 style statistics together: **65% of the difference falls on one axis**, the second takes 21% and the third 10%. The first axis is "aggressive-passive": a direction that passes more also bombs less (correlation −0.99), beats partner less (−0.94), leads fewer straights (−0.92) and plays the big joker earlier (+0.88). Whether to lead a single or a pair has little to do with this axis (0.19, 0.25) and belongs to other axes.

So directions drawn this way are not yet "infinitely many personalities": they are mainly different settings of the same knob, plus two or three small differences. The reason is that directions are weighted by "size of real variation" when drawn, and the few largest principal directions take most of the weight.

## Not measured

- Whether these styles can be recognized from the public plays of the first few deals, and whether playing against them after recognition wins more. This is the plan's "value test", not done this time.
- Only 11 coarse style statistics were used. A direction with no visible statistical difference may still differ on specific hands, and vice versa.
- Strength was measured only against one opponent, DanLM, over 400 deals. With an interval of ±0.19 levels, "no weakening measured" does not mean "equally strong".
- Measured only in single deals against DanLM, with history cleared every deal; performance over a full match with the direction held fixed was not measured.

## What could be done next (not executed)

1. **Make the directions more diverse**: when drawing, flatten the top few dozen principal directions (no weighting by size of variation), or first remove the "aggressive-passive" axis and then draw, to see whether more mutually uncorrelated styles can be obtained.
2. **Set the strength per direction**: 400 deals take about 40 seconds, so each direction can be tuned automatically to "just not noticeably weaker".
3. **Value test**: from the table above, pick a few directions whose strength did not drop and whose style differs a lot (for example 3, 4, 5) as opponents, and replay the "can we win more after figuring them out" test.
4. Another report the same day computed a direction governing bombs from "deals where two models disagree" ([style in the weights](style-weights-2026-12-03.en.md)). That kind of direction and the random directions here can be put into the same pool.

## Data

- [Per-direction summary and scripts](data/latent-style-2026-12-03/summary.json): `summary.json` holds the strength and style statistics of the 25 groups; `steer_probe.py` is the modification and the games, `analyze.py` and `consistency.py` are the statistics.
- Per-deal records are in local `.work/latent-style-2026-12-03/` (`main.jsonl` 248 MB, `calib.jsonl` is the trial run of the three methods, `states.npz` is the pattern of variation of the internal states), not checked in.
