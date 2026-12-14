[中文](history-overnight-large-2026-09-28.md) | **English**

# Large-Model Overnight Training: 1,024 Tables × 7.3 Hours (2026-09-28)

Status: finished. One Vast RTX 4090 (machine 20082), $6.00 for this run; including the failed sweep and several launch retries, about $6.56 for the whole night. The instance has been destroyed, and the API confirms 0 remaining.
This is a single-seed, single-run engineering result, not a pre-declared controlled experiment.

## Results

Evaluation of the endpoint (update 675, **44.2 million decisions**) on 256 duplicate deals:

| Opponent | Net levels/round | 95% interval | Full-match win rate |
|---|---:|---|---:|
| B11 main | **−0.36** | [−0.53, −0.20] | 22% |
| segment-2 endpoint (MLP continued training) | −0.70 | [−0.86, −0.54] | 14% |
| M1 (MLP at 71 million decisions) | **+0.87** | [+0.72, +1.03] | 89% |

For comparison: all earlier Transformer endpoints against B11 were between −1.0 and −1.44, with full-match win rate no higher than 5.5%. The best cell of the September 27 2×2 experiment was −1.00, at about 4.2 million decisions and 32 tables.

## Learning curve (one point per 2 million decisions, 64 deals, single-point noise about ±0.3)

| Decision range | Points | Mean vs B11 |
|---|---:|---:|
| 0–10M | 4 | −1.10 |
| 10–20M | 5 | −0.74 |
| 20–30M | 5 | −0.54 |
| 30–40M | 5 | −0.56 |
| 40–44M | 2 | −0.64 |

- **Up to 4.2 million decisions**: essentially consistent with the curve of the 32-table large model in the 2×2 experiment (−1.09 at 4.1 million decisions; the three seeds of the 2×2 experiment at 4.2 million decisions were −1.24, −1.15 and −0.95). No sign that more tables lowered learning efficiency per decision. This compares one seed against a historical curve; it is not a concurrent A/B.
- **After about 20 million decisions, the curve levels off around −0.55**; the 64-deal evaluation can no longer resolve further improvement. Entropy fell from 1.56 to 0.64 with no collapse; the largest approx KL was 0.029, with no spikes.

## Configuration

- **Model**: history Transformer, width 128, 4 layers, 8 heads, from random initialization.
- **Recipe**: the large_recent cell of the 2×2 experiment: entropy coefficient 0.03, auxiliary response 0.1, an opponent pool made of the 4 most recent snapshots, 2 epochs.
- **Tables and batch**: `num_envs` 1,024, 65,536 decisions per update; `minibatch_matches` 64, 16 minibatches per epoch, the same as with 32 tables. About 32 optimizer steps per update, comparable to B11's MLP PPO.
- **Inference switches**: `--causal-sdpa --rollout-kv-cache --rollout-batched-attention --rollout-wide-projection --rollout-private-graphs --rollout-triton-cache --learner-batched-attention`. FP32 throughout, TF32 off.
- **GPU bitwise and tolerance checks**: Triton (including tiling), CUDA Graph, wide projection and learner-side batched attention all passed on the 4090 before the corresponding optimization was turned on.
- **Code version**: `0b642a7`; the kit is in `.work/longrun-large-2026-09-28/`, including `probe_train.py`, `lifecycle.py`, `curve.json`, `final/`.
- **Endpoint checkpoint**: `final/final-u675.pt`, SHA256 `a3b4643c…`.

## Throughput

Large-model probe, early in training with short histories:

| Tables | Decisions/s | Peak GPU memory (reserved) |
|---:|---:|---:|
| 256 | 4,120 | 4.2 GB |
| 1,024 | 5,118 | 9.8 GB |
| 2,048 | 5,115 | 23 GB, close to the 24 GB limit |

- **Steady-state measurement**: once histories grow longer, the whole-run average at 1,024 tables was about **2,200 decisions/s**. In the 2×2 experiment the large model ran at about 340 decisions/s per cell, so this is about 6.5 times faster.
- **The bottleneck is collection**: each update spends about 30 s collecting and about 10 s learning; average GPU utilization was about 48%, and the training process used only about 1.2 CPU cores fully.
- **Too many opponent snapshots chop up the batch**: the opponent snapshot assigned to each match at its start is kept until the match ends, and a new snapshot is added every 2 updates, so 14–15 snapshots are resident at once. The 1,024 tables are split into about 15 policies for separate inference, about 890 policy calls per update.
- **GPU memory**: actual allocation peaked at 16.4 GB (allocated); no out-of-memory occurred.

## Problems along the way and fixes

1. **Failed sweep (about $0.35)**: the kit's remote daemon verification step called the Vast API with `PUT state=running`, which restarts a running container. The sweep therefore produced no data. Changed to read-only GET verification.
2. **Background processes were killed when SSH exited**: the Vast image kills background processes started from an SSH session; they are now started by supervisord.
3. **Three launch failures**: a temp-file race, an overly strict supervisord startup check, and the orchestrator's `sys.path` missing the source directory. Each was destroyed automatically within 1–7 minutes, about $0.15 in total.
4. **Mid-run adjustment**: after training started, the `expandable_segments` memory setting and a "recover from latest.pt after a crash" mechanism were added and training was restarted, discarding the first 22 updates. Recovery was not triggered at any point during the night.

## Suggested next steps

1. **Raise collection speed.** One option is to scale snapshot frequency with the number of tables, or cap the number of resident snapshots (this changes training dynamics and needs an A/B); the other is to run 2–4 actor processes. The GPU is idle half the time now, and about 30 CPU cores on the machine are unused.
2. **The curve levels off after about 20 million decisions; find the cause before adding more training.**
   - Possibility one: the opponent pool holds only the most recent few snapshots, so the self-play learning signal is insufficient;
   - Possibility two: the learning rate or entropy coefficient is no longer suitable at large batch;
   - Possibility three: the 64-deal evaluation can no longer resolve small improvements. The 20M, 30M and 40M points could be re-measured on 256 deals.
3. **Add a small-model control.** Run a small model with the same 1,024 tables and the same duration; only that can answer "is the large model better". Only the large model was run tonight.

## Follow-up: 256-deal curve (September 28, local CPU)

The same 256 duplicate deals (`history-budget-2026-09-27/evaluation/freeze.json`, identical to the endpoint evaluation), so paired comparison on the same deals is possible. Results are in `.work/longrun-large-2026-09-28/replot-256/`.

| Update | Decisions | vs B11 | 95% interval | Full-match win rate |
|---:|---:|---:|---|---:|
| 155 | 10.2M | −0.76 | [−0.92, −0.60] | 7% |
| 310 | 20.3M | −0.63 | [−0.78, −0.47] | 15% |
| 465 | 30.5M | −0.63 | [−0.78, −0.47] | 25% |
| 620 | 40.6M | −0.42 | [−0.58, −0.25] | 23% |
| 675 | 44.2M | −0.36 | [−0.53, −0.20] | 22% |

Paired differences (same deals, 4,000 bootstrap resamples, unit: net levels/round): 20M→30M +0.00 [−0.20, +0.21]; 30M→40M +0.21 [+0.01, +0.41]; 20M→44M +0.27 [+0.07, +0.47].

Conclusion: after 20M the curve did not really level off; it only slowed, to about +0.1 per 10 million decisions. The "leveling off" on the 64-deal curve was mostly caused by noise.
