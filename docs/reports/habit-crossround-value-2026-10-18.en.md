[中文](habit-crossround-value-2026-10-18.md) | **English**

# Phase 0b: decision value of cross-deal history (2026-10-18)

Status: complete, 700 matches per style, run as planned. Matches 0–198 ran on local CPU (reference rollout); the rest locally would have taken about 15 hours, so after the user stopped it, matches 199–699 were run on a rented RTX 4090 with the [batched engine](batched-rollout-design-2026-10-18.en.md), costing $0.50. The model is frozen and not trained. This is Phase 0b of the [style labels vs public history plan](habit-attention-ab-plan-2026-10-17.en.md).

## What was done

- The opponents are the September 30 opponent pack (u2623 plus a `z·b·f` bias). The styles are pass b=1 and bomb b=2, chosen in [Phase 0a](habit-identifiability-2026-10-17.en.md), with z drawn once per match. Both styles use the same deals and the same z.
- The first two deals are played normally to build up history, without search. In the third deal, once someone has ≤10 cards left, our side runs paired search at every step: 4 candidates × 64 worlds × two values of z.
- Two planners are compared: the **whole-match** planner weights by the ideal posterior computed from the opponents' actions over the whole match, and the **this-deal-only** planner weights by the posterior computed from the opponents' actions in this deal. When the two posteriors differ by < 0.05, both sides simply use the blueprint, with no search.
- Pairing: when the two planners choose the same move they share one trajectory, and they fork after the first disagreement. The primary metric is the difference in our side's win rate in the third deal, with a 95% interval by bootstrap over matches.
- Seed 17102200. The two segments use the same deals, z and in-game randomness; the only difference is the randomness inside the search rollouts: the CPU segment uses the reference sampler and the GPU segment uses a counter-based sampler. The two have the same distribution, but the specific draws differ. The batched engine's reference mode matches the CPU version bit for bit on both CPU and CUDA.

## Results

| Style | Segment | Matches | Whole match | This deal only | Difference (pp) | 95% interval | Forked deals |
|---|---|---:|---:|---:|---:|---|---:|
| pass b=1 | CPU 0–198 | 199 | 61.3% | 60.8% | +0.50 | [−3.52, +4.52] | 58 |
| pass b=1 | GPU 199–699 | 501 | 62.7% | 63.7% | −1.00 | [−3.39, +1.40] | 152 |
| **pass b=1** | **Pooled 0–699** | **700** | 62.3% | 62.9% | **−0.57** | **[−2.71, +1.57]** | 210 |
| bomb b=2 | CPU 0–198 | 199 | 61.3% | 61.3% | 0.00 | [−3.02, +3.02] | 38 |
| bomb b=2 | GPU 199–699 | 501 | 64.7% | 64.7% | 0.00 | [−1.60, +1.60] | 64 |
| **bomb b=2** | **Pooled 0–699** | **700** | 63.7% | 63.7% | **0.00** | **[−1.43, +1.29]** | 102 |

PPO return difference (pooled): −0.009 [−0.090, +0.074] for pass b=1, +0.011 [−0.043, +0.067] for bomb b=2.

(Correction 2026-10-18: an earlier version of this report used only the 199 matches of the CPU segment, and the pass b=1 interval written then was [−3.02, +4.02]. That analysis read the files in a different order, so the bootstrap resampling also differed; the same data now gives [−3.52, +4.52], with the point estimate unchanged.)

## Interpretation

- On these two weak styles, **cross-deal history has almost no value** in the endgame: the point estimates are −0.6 and 0, and the intervals rule out gains above about +1.6 points (pass) and +1.3 points (bomb).
- Taken together with [Phase 0a](habit-identifiability-2026-10-17.en.md): a strong style (pass b=4) is worth targeting, but it shows itself within the deal, so cross-deal memory is not needed; weak styles (b=1, b=2) need cross-deal memory, but it is worth almost nothing. **Among opponents of the "single-axis logit bias" kind, no setting was found that both needs cross-deal memory and is worth targeting.** So training the three arms with this kind of opponent, and comparing FULL against ROUND, cannot measure whether attention can read cross-deal history. Phase 1 of the plan should not be started on this kind of opponent.

## Limitations

- Search was done only in the endgame. The opening and midgame also use cross-deal information and are not covered here, so the measured value may be low.
- The styles are single-axis biases only. Real opponents' habits may concentrate on a few key decisions, and the value could differ.
- The two segments use different rollout samplers; reported separately, their results point the same way, both near zero.

## Speed and cost

- CPU segment: 3 low-priority processes, about 68 matches/hour. The remaining 1000 matches at this speed would take about 15 hours.
- GPU segment: Vast instance 56518117 (RTX 4090 + 32 cores, $0.42/h), 4 processes sharing one card, about 1,900 matches/hour. Started at 03:50 and destroyed at 04:45 (with one stretch restarted after running out of GPU memory). Cost $0.50, balance down from $3.26 to $2.76. A single CUDA search was 8 times faster than on the CPU of the same machine; with 4 processes and 4096 lines per batch, GPU memory is close to the 24 GB limit, and one process ran out of memory twice, then skipped the completed matches and continued after restart.

## Artifacts

- Code: [habit_crossround_value.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/habit_crossround_value.py) (CPU segment), [habit_crossround_batched.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/habit_crossround_batched.py) and [batched_rollout.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/batched_rollout.py) (GPU segment).
- CPU segment data is in `.work/habit-crossround-2026-10-17/`, where matches 0–198 of the 400 count toward the results. GPU segment data is in `.work/gpu-0b-2026-10-18/out/` (plus `pooled-summary.json`, per-process logs, `lifecycle.jsonl`).
