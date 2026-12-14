[中文](sequence-decoder-nearest-pair-2026-11-17.md) | **English**

# Implementation and preflight of the multi-layer sequence decoder, card-counter input trimming and nearest-pair opponent pool (2026-11-17)

> 2026-11-29 update: the queued training described here was abandoned on November 20 in favor of training a large model from scratch; see [STATUS.md](../STATUS.en.md).

Status: **implemented, and passed the local and Velocity CPU preflight (`22039`) as well as the L40S real-card gate and DDP smoke verification (`22040`, `22049`); the two-card L40S formal long training job (`22048`) is waiting in the queue for the second card to free up; full production-scale GPU throughput and playing strength in matches have not been measured.** The paused original main-line directory and checkpoints were left untouched, read-only.

On November 18, job 22087, which keeps the current-trick table information, replaced the original submission 22048; see the update at the end for details.

## 1. Scope and motivation

Aimed at three structural and population problems located by the diagnoses of November 12–15 (see [root-cause diagnosis](history-root-cause-2026-11-12.en.md), [reader mechanism comparison](history-reader-mechanism-2026-11-14.en.md), [filtered pool diagnosis](filtered-history-diagnosis-2026-11-13.en.md)):

1. **Saturation of the private reader and the single-step linear-average bottleneck**: in the original single-layer unnormalized cross-attention, inflated Q/K norms make the weights near one-hot and the gradients vanish, and the single-slot linear average dilutes sparse events. Adds an optional multi-layer Pre-LN `PrivateCrossDecoder` ([train/history_decoder.py](../../train/history_decoder.py)), containing per-head `QK-Norm`, multi-slot private queries (`--private-query-slots`), a Pre-LN ReLU FFN, and a relative `(rel_seat, round_diff, step_diff)` log-attention bias based on the query projection.
2. **Stripping the `obs` history-summary shortcut and keeping the card counter**: the original `1849`-dim `obs` ([cpp/include/gd/encoder.h](../../cpp/include/gd/encoder.h)) contains the unordered cumulative played cards `Played`, the latest step `LastAction`, the current table snapshot `Trick` and the tribute summary, so the policy can decide without reading `PublicStream`. Adds `--private-obs-mode`:
   - `card_counter` (the configuration put into production this time): permanently keeps **382 dims** of private hand, basic state and live card-counter remaining-card information (`OwnHand [0:108]`, `Unseen [108:216]`, `CardsLeft [648:732]`, `FinishStatus [732:748]`, `Levels [748:787]`, `WildHeld [787:790]`, `WildUnseen [790:793]`, `WildFlags [793:805]`, `Phase+Roles [1430:1439]`), and linearly anneals all **1,467 dims** of action-history summary (`Played [216:648]`, `Trick [805:968]`, `LastAction [968:1430]`, `Tribute+KnownHoldings [1439:1849]`) to zero from `0.0` to `1.0` according to `obs_mask_prob` within `--obs-mask-warmup-updates`; `SequenceRolloutBuffer` stores the `obs_mask_prob` at sampling time per decision row, which guarantees that unfinished-deal samples carried across updates recompute `ratio == 1.0`; `HistoryCritic` keeps reading the full privileged `obs + hidden`.
   - `private_only`: keeps only the 171 dims of strictly private and level/phase information (masking 1,678 dims).
   - `full` (default): the original path stays bitwise unchanged.
3. **Fixing the sliding-window collapse of the opponent pool and the probe drift on restart**: the original online `strength_behavior` pool evicts `oldest` unconditionally when full; at the `u234993` save point it was measured `archive_replacements = 2460, archive_rejects = 0`, the 16 archive snapshots collapsed into the last `480` updates, and every restart redrew the probe from a new rollout buffer. In [train/history_population.py](../../train/history_population.py), adds `--population-archive-filter nearest_pair`:
   - first evict over-age old snapshots by `--population-archive-max-age-updates`;
   - when the pool is full, among $K+1$ candidates merge the pair with the smallest pairwise policy TV (evicting the one with the older `update`), protecting the early and middle styles that differ;
   - `build_behavior_probe` uses an independent fixed-seed environment to draw non-forced decisions stratified into six strata by `(round == 0 vs round >= 1) × (early/middle/endgame hand size)`, and serializes them into `population.state_dict()["behavior_probe"]`, keeping the probe constant across `--resume` and multi-process DDP; when `--init-checkpoint` inherits snapshots, `metadata["update"]` is rebased by `- source_update` to `<= 0` (keeping `source_update`).
4. **High-speed inference and lossless migration**:
   - `BatchedHistoryCache`, `ForkedHistoryCache`, `PagedHistoryCache` and merged snapshot inference/encoding ([train/history_snapshot_batch.py](../../train/history_snapshot_batch.py) `--batch-snapshot-policies --batch-snapshot-encoder`) all support `PrivateCrossDecoder` and a separate `obs_mask_prob` per snapshot; `NumpyHistoryActor` explicitly raises an error rejecting non-`full` / multi-layer decoder configurations; `cpp/` has zero changes.
   - [train/history_sequence_migrate.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/train/history_sequence_migrate.py) supports calibrating the old `private_reader` output mean, near-identity initialization of `PrivateCrossDecoder`, migrating Adam first/second moments by parameter name, and converting the resident `population` snapshots.

## 2. Source, checkpoint identity and verification results

| Item | Value |
|---|---|
| Baseline commit | `073e433` (based on `8e7851088f213dbba0e34e6e927eca4f5bafb32f`; the production package includes the CUDA 1-ULP test tolerance fix below) |
| Engine digest `engine_digest` | `248f048a3a7e56d1feba574fb4358216f5f393503b3eb8629d6415de6e6c31cb` |
| Production source package SHA-256 (`gz-seq-cc-np-2026-11-17.tar.gz`, 393 files) | `7890151cf7c0b40c9d436ae2591e48de01d0a3db520771d3fd19c5a4e1cc4cd3` (first gate package `ea279e0d850efda4f5b512499906fb7c250b7c0f3c53bf4dd703dd3f9b8796f5`) |
| Production source manifest `source_sha256` | `f8577241af5ee63935d4ec03c1d4dde920fb7441941dd25280a6c54335dc36c0` (first version `16da8d29efde60ddfda922d1912e6aa9a27f1ac3e3d5461a5a7992b792936ef3`) |
| Read-only source checkpoint `u234993.pt` SHA-256 | `68df2615d2cc697afe1d61e633d8e867abc01c7e1c795a1065cef48916b3af7b` |
| Migrated initial checkpoint `u234993-seq-cc-np.pt` SHA-256 | `3931c4ca835fdba5b462e615b0197181ed5c1afc8f8abb40f785b0519cc6c613` |

### Local tests and baseline checks

- C++ unit tests `./build/cpp/tests/gd_tests`: `87 test cases, 0 failed assertions`.
- Full Python suite `pytest -q tests`: `1,764+ passed, 375 skipped` (the macOS CPU host skips CUDA cases); the new and extended dedicated suites (`test_history_decoder.py`, `test_history_sequence_decoder.py`, `test_history_sequence_migrate.py`, `test_history_population_filter.py`, `test_history_population.py`, `test_history_snapshot_batch.py`) cover slice boundaries, 4-way dispatch consistency (`< 1e-5`), merged snapshot inference/encoding consistency (`< 2e-5`), `ratio == 1.0` with mixed `obs_mask_prob` carried across updates (measured `ratio_dev = 3.004e-5`), `--init-checkpoint` rebasing, and zero probe resampling on `--resume`.
- Byte-level regression of the default old path: `bench.training_revision --verify --device cpu --case snapshots --updates 2` passed (`verification: true`).
- Simulated comparison of drift policies over 1,240 archive steps (`archive_every=32, archive_size=16`, corresponding to the span `u155776..195424`):
  - `strength_behavior`: `archive_age_span = 480`, `archive_min_pair_tv = 0.0543`, `archive_mean_pair_tv = 0.1292`;
  - `nearest_pair` (`max_age=40000`): `archive_age_span = 39,616`, `archive_min_pair_tv = 0.1819`, `archive_mean_pair_tv = 0.6763`.

### Velocity compute-node preflight and queued configuration

- The compute-node preflight and migration job **`22039` (`gz-seq-cc-np-prep`, `max-compute-11`) completed (`COMPLETED, ExitCode 0:0`, elapsed `00:05:19`)**:
  - built the Linux `_gd_core` locally in `/dev/shm` and passed the zero-`/home`-mapping guard;
  - the node ran 11 core test suites: **`233 passed, 50 skipped`**;
  - migrated from the read-only `u234993.pt` to produce `u234993-seq-cc-np.pt` (`decoder_layers=3, query_slots=4, obs_mode=card_counter, archive_filter=nearest_pair, archive_max_age_updates=40000`): on 248 heldout decisions `tv_mean = 0.002618`, `tv_median = 0.000465`, on 240 multi-candidate decisions `greedy_change_share = 0.0`, across all 24 heads `one_hot_share_max = 0.0`, and the gradients of `private_decoder` (77/77) and `stream` (48/48) are all finite and nonzero;
  - pre-built and wrote the fixed-seed `20261117` **128-row stratified probe** (8 matches, 63 cross-deal decisions, 128 non-forced decisions) and the fingerprints of the 16 inherited archive snapshots.
- L40S real-card gate and DDP smoke verification (**`22040`**, **`22049`**):
  - The first two-card job `22040` passed the two-card ECC/matmul health probe at startup, and passed **`140`** of the 142 CUDA gate items (all the new `PrivateCrossDecoder`, `card_counter`, `nearest_pair` and `test_history_snapshot_batch.py` CUDA tests passed), and stopped before launching `train.history_ddp` only because two existing paged-KV comparisons in `test_history_paged_cache.py` showed a **1 ULP (`2.98e-7`, `-3.7623320` vs `-3.7623317`)** strided-view floating-point tail difference under the byte-for-byte `float32` `logp` `tobytes()` assertion (all action choices, random streams and integer columns were bitwise identical, consistent with the Tier-2 numerical classification of the CUDA paged pool in `train/history_config.py`).
  - After relaxing only the CUDA floating-point columns to `atol=2e-6` in [tests/test_history_paged_cache.py](../../tests/test_history_paged_cache.py) and [tests/test_history_snapshot_batch.py](../../tests/test_history_snapshot_batch.py) (the CPU still stays byte-identical, and discrete actions and random state stay bitwise identical), the single-card L40S verification job **`22049`** passed the formal gate (`10 passed in 6.42s`) and ran 2 complete CUDA DDP updates from the migrated checkpoint `u234993-seq-cc-np.pt` (`u2`: `policy_loss = 0.04237`, `entropy = 0.44664`, multi-process parameter check and archive write-out normal, without touching the formal output directory).
- Two-card long training job **`22048` (`gz-seq-cc-np`)**:
  - Currently queued in the `normal` partition waiting for the second L40S to free up (`PENDING (Resources)`, `gres/gpu:2, 32 CPUs, 160G, 12:00:00`, the node currently has `2/3` GPUs occupied by existing jobs, SLURM's estimated start time `2026-11-18T10:57:53 UTC`);
  - after starting it runs with 8 DDP ranks (`num_envs=128, steps_per_update=64, minibatch_matches=8`, `obs_mask_warmup_updates=1500`, the full set of paged/merged-snapshot speed-ups), 12-hour slices gracefully write out and automatically resubmit up to `--updates 40000` (output directory `~/guanzero/runs/seq-cc-np-u234993/`, with a `STOP` marker supported to halt).

## 3. Limitations and items to verify

1. **Two-card full-load throughput is to be recorded once the formal job starts**: the single-card small-scale CUDA gate and the 2-update DDP smoke have been measured and passed on the L40S; the steady-state sampling/learning throughput and GPU memory use of two cards, 8 ranks × 128 envs, will be written to `metrics.jsonl` after `22048` starts with the second L40S.
2. **Playing strength and sequence usage await independent evaluation after training**: the post-migration `tv_mean = 0.0026` and the simulated diversity metrics only demonstrate smoothness of initialization and properties of the archive algorithm, and are not evidence of improved playing strength; after the transition to `obs_mask_prob = 1.0` completes (for example `u3000`, `u10000`, `u20000+`) they must be tested independently by paired evaluation against DanLM on a fixed deal set and by sequence-replacement intervention.
3. **Artifact paths**: the local preflight and packaging receipts are in the ignored directories `.work/filtered-pool-smoke-2026-11-17/` and `.work/velocity-seq-np-2026-11-17/velocity-launch-receipt.json`; the remote kit and checkpoints are in `~/guanzero/seq-cc-np-2026-11-17/`, and the run output is in `~/guanzero/runs/seq-cc-np-u234993/`.

## 2026-11-18 update: keep the current-trick table information

`card_counter` now always keeps `Trick` (`obs[805:968]`) and the original remaining-card information.
The number of kept dims rises from 382 to 545, and the number of annealed masked dims falls from 1,467 to 1,304.
Local tests related to PPO masking consistency, caches and merged snapshots: 91 passed, 56 skipped (CUDA).

Velocity job 22048 was cancelled while on no allocated node and with zero run time, and was replaced by 22087.
The new job keeps 2 L40S cards, 8 DDP ranks, the 1,500-update masking anneal and the 40,000-update
target, with output to `runs/seq-cc-trick-np-u234993`. The initial masking probability is 0, and it reuses the original migrated
checkpoint, with the same SHA-256 as above. The separate launch bundle is at
`~/guanzero/seq-cc-trick-np-2026-11-18/`, and `bundle.json` records the source and submission script
hashes. The source digest is
`9467b6ee31485cd8e191d8cf6cf6db7c385c9dbce134413db0ccb659efbefe10`.
When the job was released it was still queued, and the modified CUDA gate will run when the first slice starts.
