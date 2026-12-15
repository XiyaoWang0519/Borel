[中文](history-factorial-2026-09-27.md) | **English**

# Capacity × Opponent Pool 2×2 (Entropy Coefficient 0.03 Recipe)

Date: 2026-09-27. Status: complete. Based on the development set only; a diagnostic result that promotes no model. Estimated training cost $9.52 (cap $12); all pods are deleted and RunPod is disabled from now on.

## Design

- **Base recipe:** the entropy group from the previous screening round, i.e. T7 arm B plus entropy coefficient 0.03. Seeds 2026092721–23, each run exactly 2,048 updates.
- **Four cells:**

| Cell | Model | Opponent pool |
|---|---|---|
| small_recent | width 64, 2 layers | the 4 most recent snapshots only |
| small_wide | width 64, 2 layers | plus a history archive |
| large_recent | width 128, 4 layers, 8 heads (actor about 1.36M parameters, 3.7 times the small model) | the 4 most recent snapshots only |
| large_wide | width 128, 4 layers, 8 heads | plus a history archive |

- **History archive:** one snapshot is saved every 32 updates, at most 16 are kept, and when the limit is exceeded every other one is deleted so the archive spans the whole training run. Half of the snapshot seats are drawn from the archive. The archive contains only Transformer history versions of this lineage; at the user's request, no MLP is used as a training opponent.
- **Reuse:** small_recent directly reuses the three runs of the previous entropy group; only the other three cells × three seeds are newly run.
- **Main comparisons:** the capacity main effect and the opponent-pool main effect, each averaged over the other factor, paired by seed and deal. Secondary comparisons: the interaction, each cell's difference from small_recent, full-match win rate, and the segment-2 baseline. The decision rule is the same as in the previous round.
- **Note:** the reused cell was run earlier on other pods under the old health check; the entropy group never showed a spike, so the health check did not act on it.

## Code

- `HistoryPopulation` gains archive parameters, off by default. When off, behavior and random-number consumption are bit-for-bit identical to before the change, covered by tests.
- `HistoryPPOConfig` gains `population_archive_every`, `population_archive_size` and `population_archive_share`.
- Execution module: `infra/history_factorial_experiment.py`.

## Preflight and cost

- **Preflight:** about $0.18. 168 GPU tests passed; steady-state speed with three cells concurrent was 6.4 s/update for small_wide and 7.1–7.3 s/update for large; peak GPU memory about 1.5 GB; resume on GPU worked normally.
- **Budget:** the user chose option A, a total cap of $12 (including preflight). Each pod was capped at $3.80 and 5.1 hours; the price ceiling was set to $0.75/h and the actual quote was $0.72/h. The estimate is about 4.35 hours per pod, about $9.6 in total.
- **Launch:** all three pods were created successfully on the first attempt, with host CPU quota 23.8 each and 168 tests passing. Initial speed was 4.9–5.4 s/update for small_wide and 5.2–6.2 s/update for large, slightly faster than preflight.

## Run log

- **Pods 21 and 23 were torn down by the local monitor:** around 16:30–16:50 (Eastern time), sync failed on all three pods at once, and two of the monitors failed 3 times in a row and, as designed, tore down their pods. Training itself was always healthy. The most likely cause is that the large-model checkpoints are 80–120 MB and exceeded the 90 s sync timeout; a brief local network interruption may also have contributed. Either would cause sync failures and we cannot tell them apart. The locally synced `latest.pt` at that time was at updates 1376–1600.
- **Recovery:** `resume --unverified` resumed from the locally synced `latest.pt`. These files are written atomically on the pod, and their local hashes were recorded at resume, but there is no full download verification manifest.
- **First restart failed:** the resume bundle was about 248 MB and exceeded the monitor's 60 s upload timeout, so both pods were torn down before the workload started, costing about $0.09.
- **Monitor changes:** the sync timeout was changed to 300 s; the upload timeout is now computed as 1 MB per second plus 60 s; tolerance for consecutive sync failures went from 3 to 12 (30 s apart, about 10 minutes). The pod-side watchdog and the independent guard still bound the spending.
- **Ledger correction:** the pre-launch check counted the cost of running pods twice (once already in the balance change, then again at the full cap); this is fixed.
- **Pod 22** ran all 2,048 updates with the old monitor. It also had two sync failures along the way and later recovered.

## Results (three seeds, endpoint at update 2,048, 256 duplicate deals plus 64 full matches)

**Main comparisons** (net levels per round versus B11 main; brackets are paired seed-and-deal bootstrap intervals)

| Comparison | Difference | 95% interval | 97.5% interval | Per seed |
|---|---:|---|---|---|
| Capacity main effect (large − small) | −0.081 | [−0.202, +0.041] | [−0.222, +0.059] | −0.05 / −0.14 / −0.06 |
| Opponent-pool main effect (wide − recent) | −0.095 | [−0.210, +0.020] | [−0.231, +0.039] | −0.11 / −0.10 / −0.07 |
| Interaction | +0.101 | [−0.175, +0.369] | — | +0.20 / +0.19 / −0.09 |

Against segment-2: capacity −0.014, opponent pool +0.007, both close to 0.

**Endpoint per cell** (net levels versus B11 main · full-match win rate, for seeds 21 / 22 / 23 in that order)

| Cell | Result |
|---|---|
| small_recent (reused) | −1.00 · 1.6% ／ −1.00 · 5.5% ／ −1.07 · 5.5% |
| small_wide | −1.21 · 2.3% ／ −1.20 · 3.9% ／ −1.10 · 3.1% |
| large_recent | −1.15 · 2.3% ／ −1.24 · 1.6% ／ −1.09 · 3.9% |
| large_wide | −1.16 · 3.1% ／ −1.24 · 3.1% ／ −1.20 · 0.8% |

**Learning curves** (three-seed mean, 64 deals versus B11 main, one point every 256 updates; slope per 1,000 updates, first half / second half)

| Cell | 256 → 2048 | Slope first half / second half |
|---|---|---|
| small_recent | −1.56 −1.53 −1.44 −1.16 −1.38 −1.37 −1.25 −0.97 | +0.50 / +0.53 |
| small_wide | −1.61 −1.40 −1.35 −1.11 −1.21 −1.12 −1.25 −1.20 | +0.60 / −0.03 |
| large_recent | −1.71 −1.62 −1.38 −1.32 −1.39 −1.12 −1.28 −1.11 | +0.56 / +0.26 |
| large_wide | −1.54 −1.37 −1.38 −1.43 −1.23 −1.02 −1.14 −1.26 | +0.12 / −0.09 |

**Entropy:** the new three cells end with overall entropy 0.62–0.81 and lead entropy 0.90–1.30, similar to the entropy group, with no collapse.

## Interpretation

- **At a training volume of about 4.2 million decisions, neither enlarging the encoder nor widening the history opponent pool brought a benefit.** Against B11 main the point estimates are even slightly negative (all three seeds in the same direction), but the intervals all contain 0; against segment-2 they are essentially 0. By the pre-declared rule, both are recorded as "no improvement".
- **The large model's late-stage slope is not steeper** (three-seed mean), which does not support the explanation that "the large model simply lacks training volume". However, the 64-deal curve points still carry about ±0.12 of error.
- **Caveat on the reused cell:** it was run earlier on other pods and is not a paired control run concurrently with the new cells; its endpoint (−1.00) is noticeably better than its curve point at update 1,792 (−1.25), which may be endpoint noise. So "the new cells are slightly worse" should not be over-read; the safer conclusion is "no improvement".
- **Comparison with DanLM:** DanLM's encoder has only about 890,000 parameters but was trained on about 2 billion decisions. These results are consistent with "the main gap is training volume", and the next step should focus on throughput and long training rather than a deeper encoder.

Files: `.work/history-factorial-2026-09-27/comparison.json`, `results/`, `curves/`.
