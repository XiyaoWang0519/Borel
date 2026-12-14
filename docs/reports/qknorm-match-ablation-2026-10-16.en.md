[中文](qknorm-match-ablation-2026-10-16.md) | **English**

# Q/K two-arm endpoints: full-match FULL/ROUND ablation (2026-10-16)

Status: **all 2,048 matches are complete; the paired intervals of FULL−ROUND at both endpoints cover zero, so there is not yet evidence of a net gain from cross-deal history.** The user authorized only a full-match history ablation of the frozen endpoints,
with no further training and no change to the main line. It follows the [short full PPO A/B](qknorm-short-ppo-2026-10-16.en.md).

## Pre-fixed design

- control and norm16 are both the u94608 endpoints of the previous round; the latter underwent, at the fork, one joint Q/K norm 16
  and an Adam `m/a`, `v/a²` transport, and then completed 120 updates; both are frozen this time.
- control checkpoint SHA256:
  `a3d5e42ea6f6dc9a4b514f1bce948a061ee4be0b08c376dc8ce659ccf46948c7`.
- norm16 checkpoint SHA256:
  `64d3fbd56bb7ea6968a4a54b3b7fd06f9d505c844920b2aa7c8636e4bcb22bdb`.
- The two own-side players use the same endpoint and switch FULL/ROUND together. In FULL, the encoder and reader
  read the whole match's public history; ROUND uses the native `RoundEventStore` and the collector's round-stream
  path, encoding only the public events of the current deal (including tribute), restarting from position 0/BOS each deal, while keeping the true deal index.
  Game state, legal candidates, private observations and the current level are not reset.
- The two enemy players use the same frozen Transformer snapshot, with a fixed identity for the whole match, always FULL.
  The four opponents come from the four most recent eligible snapshots of the common u94488 parent: u94482,
  u94484, u94486, u94488, with the acting-weight SHA verified one by one. The two arms' own new opponent pools are not used,
  and no MLP, hand-made style tilt, search or extra visible information is added.
- **256 predetermined match seeds × both team assignments swapped = 512 full matches per condition**.
  Four conditions give 2,048 matches in total; each opponent accounts for a balanced 64 seeds × 2 matches. 16 waves, 32 slots per wave.
  Main seed `16102671`, with explicit `VecEnv.reset(match_seeds=...)`; identical across all four conditions.
  Swapped teams use the same physical-seat deals, and we do not claim that the deal-by-deal trajectories stay identical after the actions diverge.
- Actions are sampled from the original policy softmax at temperature 1; each seed/seat has an independent RNG, using an FP64
  inverse CDF, so the random numbers are unaffected by the order in which other matches finish, the batch width or the order of opponent calls.
  The corresponding random streams are shared across team swaps, FULL/ROUND and endpoints; after divergence the consumption of each stream naturally diverges.
  Tribute and return tribute keep the native fixed heuristic.
- Each slot counts only its pre-designated first match, and all slots must finish; the matches that the early finishers automatically restart
  are neither run for inference nor scored. Each wave-condition allows at most 20,000 vector steps, and exceeding it is a failure,
  with no slow matches dropped. Each worker has a hard cap of 1,800 seconds, with no automatic sample enlargement or resubmission.

## Metrics and interpretation boundary

The primary metric is the **full-match win rate FULL − ROUND** for each endpoint. The two team-swapped matches of the same seed are averaged first,
then resampled by seed within the four frozen opponent strata; 20,000 paired cluster bootstrap resamples, analysis
seed `16102672`. The paired structure across the four conditions is kept, and point estimates with 95% CIs are reported; the two primary comparisons additionally get
97.5% intervals, as a Bonferroni family-wise 95% judgment. Only a lower bound above 0 counts as evidence of positive
gain; an interval that includes 0 does not mean equivalence or prove that "history is useless".

Secondary metrics are the mean number of deals per match, cumulative return per match, the per-deal mean return computed per match first, and the number of paired win/loss
reversals; the difference in history gain between norm16 and control is an exploratory interaction and does not replace the respective
primary comparisons. Deals within the same match must not be treated as independent samples.

The four opponents are only snapshots within the most recent six updates of a single parent, so their behavioural diversity is limited.
The conclusions are limited to the overall match gain of these short-run endpoints against this frozen pool, and cannot exclude a cross-deal
adaptation gain against other styles, nor can they be used to declare the norm scheme better than the original one or to approve long training. ROUND removes both the history
content and resets the cross-deal encoder context and positions, so what is measured is the net gain of the complete cross-deal context,
not something attributable solely to "recognizing the opponent's habits". Ablating both own-side players at once also does not separate partner modelling from opponent modelling.

## Implementation and checks

Entry points: [evaluation script](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_match_ablation.py);
[statistics script](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_match_summary.py). It reuses the model, native
public-history store and KV inference of the matching qknorm branch; an extra collector subclass only controls independent sampling,
filtering of completed matches and skipping replay saving. It builds no trainer and calls no backward/optimizer.
The implementation code stays in the separate bench scripts, with no change to the production train/eval/C++ implementation.

Four targeted tests passed: independent seat RNG does not change with batch order, legal sampling of the ragged inverse CDF,
explicit seeds not being overwritten by the collector reset while waiting for all predetermined matches to finish, and the bootstrap
keeping the four-condition pairing and the opponent-stratum weights. Five related checks of the native ROUND path also passed (one environment-conditional
test was skipped); these small-model tests do not replace the endpoint match results.
A CPU local small sample ran through with 8 matches per condition, and for both endpoints the first-deal action digests of FULL/ROUND are identical match by match;
the formal evaluation also uses identical first-deal action digests as a gate. The small sample is not counted in the 2,048 matches.

The original plan was to use cluster CPUs; job 7966 stayed PENDING because of a node reservation and was cancelled without running.
The formal path is local CPU / PyTorch 2.14.0, with four single-threaded workers in parallel, each worker
handling one wave; it reuses the qknorm source model of the matching checkpoint (SHA256
`8019503df4a65e88583081633ee89b1caaf4b5070b8ba0562c15ccf6d15a0bd4`).
The previous round's CUDA PPO used PyTorch 2.11; the four conditions this time are paired within the same local runtime,
and we do not claim that this CPU sampling is bitwise identical to a CUDA rollout. The existing main-line job was not interfered with.

Local evidence directory: `.work/qknorm-match-ablation-2026-10-16/`, containing the runner, logs,
per-match raw records and metadata. `.work` is ignored local evidence, not a portable dependency.

## Results

All 16 workers exited with code 0, and all fixed 64 wave-conditions completed, totalling **2,048 matches,
23,196 deals, 1,626,538 explicit decisions** (including heuristic exchanges, excluding the engine's internal automatic passes).
It took 360.50 seconds; the longest match was 25 deals, with no timeouts, no slow matches dropped, and no non-finite/illegal action exceptions.
All predetermined records were verified by seed, team and opponent, and the source/configuration/opponent metadata of the four conditions are consistent.

**All 1,024 pairs of first-deal action digests are identical** between FULL and ROUND at each endpoint. An additional instrument symmetry
check used exactly the same parent actor as both own side and enemy: four new seeds each with teams swapped,
eight matches in total; each pair has the same action digest, number of deals and number of decisions, with returns sign-flipped, final win/loss complementary, and exactly 4/8 wins.
This instrument check is not part of the formal sample. The endpoint checkpoints and the SHA of the model/cache source code used are all unchanged.

### Primary metric: full-match win rate

| Endpoint | FULL | ROUND | FULL−ROUND | Paired 95% CI | 97.5% CI for the two-comparison correction |
|---|---|---|---:|---:|---:|
| Original control | 150/512 = 29.30% | 133/512 = 25.98% | +3.32 pp | [−1.56, +8.01] pp | [−2.15, +8.59] pp |
| norm16 / moment transport | 172/512 = 33.59% | 165/512 = 32.23% | +1.37 pp | [−3.52, +6.25] pp | [−4.30, +6.84] pp |

Numbers of pairs where FULL wins and ROUND loses / the reverse: control **85/68**, norm16 **86/79**.
Both arms have positive point estimates, but neither passes the predetermined positive-gain threshold; the intervals still allow a gain or loss of several percentage points,
so equivalence, "not using history at all" or "cross-deal history is useless" cannot be declared.

The history-gain interaction of norm16 relative to control is **−1.95 pp**, 95% CI
**[−8.98, +5.27] pp**, with no sign that the norm scheme strengthens the cross-deal gain. Under FULL the win-rate difference of norm16 relative to
control is **+4.30 pp**, 95% CI **[−0.98, +9.38] pp**, which is also an exploratory,
unestablished advantage. The absolute win rates of both endpoints against the shared parent pool are below 50%; this is not a
strength conclusion about the main line or other opponents. There is no formal strength comparison of the pre-fork learner against the same four-snapshot pool this time, so the cause of this
absolute level cannot be attributed solely to the short-run updates, the norm transport or the CPU runtime.

FULL−ROUND point estimates within the four opponent strata (descriptive only, with no within-stratum significance selection):

| Opponent update | control | norm16 |
|---|---:|---:|
| u94482 | +3.91 pp | +0.78 pp |
| u94484 | +7.81 pp | +4.69 pp |
| u94486 | −1.56 pp | +1.56 pp |
| u94488 | +3.12 pp | −1.56 pp |

### Secondary metrics (descriptive)

| Condition | Mean deals/match | Mean cumulative return/match | Mean over matches of the per-deal mean return computed per match first |
|---|---:|---:|---:|
| control FULL | 11.232 | −4.3555 | −0.5079 |
| control ROUND | 11.086 | −5.0117 | −0.5682 |
| norm16 FULL | 11.426 | −3.6582 | −0.4083 |
| norm16 ROUND | 11.561 | −3.6504 | −0.4137 |

**Decision: this round only establishes the integrity of the evaluation; it does not establish a match gain from cross-deal history, nor that the norm transport strengthens
that gain. The isolation is maintained: no change to the main line, no further training, and no automatic increase of the match budget.** If the recognition
ability is to be improved later, a narrower effect threshold or a frozen Transformer opponent pool with more behavioural difference must be set out separately;
this record is not authorization for a follow-up experiment.

Raw records: `results/wave-00..15/{metadata.json,waves.jsonl,complete.json}`;
analysis: `summary.json`; completion status: `local-workers.json`; instrument symmetry: `symmetry.json`;
source and native extension SHA: `source-manifest.json`, all in the `.work` evidence directory above.
Recomputation entry point:

```sh
.work/external/danlm-venv/bin/python bench/qknorm_match_summary.py \
  --root .work/qknorm-match-ablation-2026-10-16/results \
  --output .work/qknorm-match-ablation-2026-10-16/summary.json
```
