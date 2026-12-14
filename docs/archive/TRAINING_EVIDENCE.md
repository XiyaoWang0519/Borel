# Training implementation receipts and experiment history

> Archived on 2026-11-29. Historical record, kept unchanged below; paths, commands and "pending" items may no longer exist (see [code cleanup](../reports/code-cleanup-2026-11-29.en.md)). Current state: [STATUS.md](../STATUS.en.md).

Chronology moved from `TRAINING.md` on October 6, 2026. These are dated
measurements and run-specific settings, not a current launch recipe. Use
[STATUS.md](../STATUS.en.md) for orientation, [TRAINING.md](../TRAINING.md) for operations
and the [report index](../reports/README.en.md) for the complete evidence catalog.
Relative links and original section titles are preserved. Check code and the
run manifest before reusing flags, defaults, checkpoint paths or budgets.

## Implementation status and entrypoints

T7 connection ablation is implemented with `response_mode=none|auxiliary|explicit`;
the default remains `none`. The [three-arm plan](../reports/history-response-plan-2026-09-26.md)
defines the public response target, paired seeds, fixed endpoints and approved
compute cap. `python -m infra.history_response_experiment prepare --output DIR`
creates reviewable kits only. The $6 cloud campaign was corrected after same-host device measurements:
CPU environment simulation with CUDA model inference and learning delivered
1.80x concurrent decision throughput versus CPU (`--rollout-device` is optional;
default shares the learner device).
[Device-placement report](../reports/history-device-placement-2026-09-26.md).
The three-seed comparison finished on September 27 UTC ($3.84 of $6):
`auxiliary` beat PPO-only by about +0.3 levels per round (exploratory, three
seeds), `explicit` was not better than `auxiliary`, and all endpoints still lose
to B11. [Results](../reports/history-response-results-2026-09-27.md).

The history-RL route completed a bounded RTX 4090 cold-start/resume/population
pilot on September 26 UTC. The [T4 receipt](../reports/history-t4-pilot-2026-09-26.md)
records its measured configuration and limits. Larger runs still need their
own measurement and explicit compute budget; legacy MLP configs do not apply.

| Existing entrypoint/component | Current role |
|---|---|
| `train.dmc`, `train.ppo`, M1/B8/B11 configs | Old MLP training path; not the new launch command |
| `train.behaviour_probe` | Offline behavior-cloning/next-event diagnostic; no cold-start RL or strength claim |
| `train.history_model` | T1 contract: `PublicStream`, `HistoryActor` (public-only `encode_stream`, full canonical candidate head), `HistoryCritic`, `history_ppo` checkpoint marker. CPU-verified 2026-09-25 |
| `train.history_rollout`, `train.history_ppo`, `train.history_population` | Cold-start sequence trainer with same-lineage frozen seats, match-pinned assignment, learner-only rows, atomic optimizer/RNG/population resume, source/engine/token identity checks and device-local sampler. Verified in T4: 200 CUDA updates, real resume and 34,204 historical-policy decisions |
| `train.history_ddp` | Opt-in data-parallel trainer (September 26): each rank is a full `HistoryTrainer` with its own environments; per-minibatch gradients averaged over gloo on CPU; parameter checksum verified across ranks every update; resume supported. `world_size = 1` is bitwise the base trainer. Engineering-verified; changes the effective batch, so it needs a development A/B before use as evidence ([run 2](../reports/history-recipe2-2026-09-26.md)) |
| `eval.history_policy` | T3 adapter: history policies receive every public action in every evaluator and reset per match/leg; `load_policy` returns it for `history_ppo` checkpoints |
| `train.belief_experiment`, `train.memory_experiment` | Historical supervised experiments; not architecture gates |
| `scripts/preflight.sh` | Existing MLP update/resume check; cannot certify the new sequence trainer |
| `eval.arena`, `eval.duplicate`, `eval.batched`, `eval.danlm.arena` | Evaluators with history hooks (T3); `eval.probes`, `eval.tribute`, `eval.stage_b_baseline`, `eval.record_games` remain unhooked and fail explicitly with a history policy |
| `infra.runpod`, `infra.watchdog`, `infra.sync` | Existing lifecycle components whose trainer wiring must be verified |

The old `infra/run_train.sh`/bootstrap path was built around MLP configs and
preflight. Verify its actual module, config and lifecycle behavior before
reusing it for the new trainer. No proposed config field is an implemented CLI.

## Verified bounded T4 workload

The [T4 run contract](../reports/history-t4-readiness-2026-09-26.md) records the
prelaunch budget and frozen evaluators; the [completed receipt](../reports/history-t4-pilot-2026-09-26.md)
records the approved execution and teardown. `infra.history_pilot prepare --kit DIR`
writes an allowlisted source archive, manifest, payload/setup.sh, payload/run.sh,
config and a separate local evaluation directory. It does not allocate compute.
Preparation uses Python 3.12 at `.work/external/danlm-venv/bin/python` on this
checkout because `.venv` is absent. Run with `PYTHONPATH=python:oracle:.`.

After explicit rental approval, `infra.runpod create` allocates the one reviewed
resource and `infra.history_monitor` immediately starts an independent provider
guard, waits for SSH, verifies the uploaded archive, builds and launches the
bounded workload. Neither old preflight nor MLP training is invoked. The monitor
syncs without deletion, inspects learning metrics every 30 seconds, checks
completed artifacts against remote SHA-256 values, deletes only its owned pod
and records provider readback. Guard availability still depends on this Mac
and provider connectivity; it is not a provider-enforced TTL.

`bench.history_ppo` first measures actual growing full-match prefixes for 4/8/16
environments at width 64, two layers, FP32, no TF32 and no snapshot mixing. It
reports all-seat collection decisions/sec, unique learned rows/sec, epoch
exposures/sec, prefix lengths and CUDA peak allocated/reserved memory. A case
must reach a mean prefix of at least 720, retain half of its throughput near
144 tokens and reserve less than 70% of device memory. These are predeclared
engineering stop rules, not universal hardware performance claims. A failed
sweep ends the workload; batch KV cache work then needs full-prefix parity,
weight-version invalidation and raw-history rebuild tests before another run.

Only a passing measured configuration enters the bounded population pilot.
The first completed updates create snapshots; a save/resume exercise restores
actor, critic, optimizer, sampler and population, discards incomplete rounds
and reconstructs new histories. The current implementation has no persistent
cache. Evaluation reads only the frozen development deals through
`python -m eval.history_frozen --freeze FILE --candidate FILE --output FILE`.
It writes duplicate raw legs and same-seed full-match seat-swap pairs, with
whole-pair bootstrap intervals. There is no final-test switch.
`--backend batched --device mps` (or `cuda`) plays all deals and match slots in
VecEnv waves with the collector's KV cache. On October 1 2026 it reproduced the
scalar CPU reports of u2623, u3534, u4309 and u4650 exactly (1,024 deals, 256
match pairs) in 2-3 minutes per checkpoint on the Mac's MPS, against 30-55 minutes
scalar. Agreement within measurement error, not bit identity, is the acceptance
bar for other devices; do not mix tables from different evaluators without it.

The completed run selected eight environments: collection retained 67.2% of
its speed as mean prefix grew from 166 to 754 tokens. It completed 200 updates
and 63,948 learner training rows. All 54 remote artifacts were hash-verified,
the pod was deleted, and independent provider readback showed zero pods / $0
hourly spend. Initial/final development scores improved but full-match wins
remained 0/16 against each frozen MLP. This is no playing-strength promotion.

The population pilot reached 2,403-token prefixes and 24.31 GB allocator
reservation despite only 1.55 GB peak allocated tensor memory. The short-sweep
memory margin therefore does not certify sustained headroom. Profile before
scaling; no persistent KV cache or asymptotic scaling improvement is claimed.

## Recipe runs after T4 (September 26)

Five bounded CPU-on-pod recipe runs are summarized in
[the recipe summary](../reports/history-recipe-summary-2026-09-26.md). Development
findings, all against the batch-size kit's A-arm control with in-pod controls:
two PPO epochs is a seed-robust improvement (the `HistoryPPOConfig` default is
already `epochs=2`; the T4/batch kits overrode it to 1); data-parallel
collection and current-policy-only self-play speed learning further; four
epochs, a 16-snapshot population, GAE lambda 1.0 and critic lr 1e-3 were worse.
None is a strength claim. The kit tooling (`prepare.py`, `arm.py`,
`arm_ddp.py`, `recipe.py`, `lifecycle.py`, `analyze.py`, `pooled.py`) lives in
`.work/history-recipe-kits/`; `lifecycle.py` keeps the cumulative ledger.
The small history model trains faster on the pod's CPUs than on its GPU;
training on CPU is the FP32 reference path covered by the equivalence tests.

## Speed options after the refactor (September 29)

The [refactor report](../reports/training-stack-refactor-2026-09-29.md) adds
four opt-in, resume-overridable options: `--rollout-paged-cache` (one page
pool for every identity's public KV cache; bitwise on CPU; replaces
`--rollout-triton-cache`), `--batch-snapshot-encoder` (one merged snapshot
encode per step), `--learner-length-groups N` (learner encode in length
groups, each stream only as far as its rows read) and `--rollout-page-span`
(page-padded rather than power-of-two attention spans). The last three are
tier 2. Default behaviour is bitwise unchanged on CPU. On an M4 Pro CPU all
four together took 87 s per 10 production-architecture updates against
149 s; GPU speed is unmeasured. `python -m bench.history_arms` compares
options in-run from a checkpoint without touching the lineage; the report
lists the GPU gate and A/B commands.

Two learner-side changes followed (September 29). Always on, tier 1: the
batched match attention's layout (each row's rank within its match and the
slot count) is planned on the host in `training_batch` and uploaded with the
batch, removing a device bincount/argsort and one host sync per attention
call (per length group); the auxiliary mode's zero response bridge is skipped
under `no_grad`/inference, adding the same exact zero as before. Opt-in, tier
2, resume-overridable: `--learner-chosen-response` (auxiliary mode only) runs
the response head on executed candidates only, the rows its loss reads; the
policy still scores every legal candidate. `tests/test_history_learner_layout.py`
checks the layout bitwise under strict deterministic algorithms and the chosen-only
loss/gradients to FP32 tolerance. The [September 30 RTX 4090 comparison](../reports/history-learner-cuda-2026-09-30.md)
passed all eight new CUDA cases and matched default losses/actor gradients bitwise
against origin/main on a frozen 2,047-row batch. Chosen-only improved the grouped
learner probe about 10%, but complete PPO updates improved only 1.5%, within
process variation; ungrouped updates showed no gain. This does not establish a
reliable whole-update speedup or playing-strength improvement. Existing packed
float-field offsets are preserved because odd-row alignment changes reduction
bits. The chosen-only flag remains opt-in.

The [October 1 host optimization](../reports/training-stack-2026-10-01.md) factors
learner match IDs once per compact buffer, batches response-label calculations,
and vectorizes merged snapshot layouts. Trainer-owned collection validates KV
cache weights at the start and end of its frozen interval; standalone collectors
keep per-encode checks. Empty/singleton packed tensor transfers also handle
non-unit strides. These changes preserve the existing configuration and packed
float alignment. Local component gains range from 1.18x for batch preparation
to 14x for response labels, with exact CPU update/replay comparisons. Complete
PPO and GPU throughput gains remain unmeasured; no numeric-mode flag was promoted.

The [October 1 speed deep dive](../reports/speed-deep-dive-2026-10-01.md) reads the
u2623-u4902 run's counters and adds, CPU-verified only: `--rollout-prefill-learner-cache`
(opt-in, resume-overridable, tier 2 on learner seats: the learner's public KV
cache is rebuilt for all current matches in one batched pass per chunk at the
start of each collection); a separate page pool for the learner under
`--rollout-paged-cache`, returned before every PPO update; `--profile-learn`
(synchronized learn-phase times in `learn_phase_seconds`); and a kernel-level
profile of chosen updates through `GUANZERO_TORCH_PROFILE_DIR` and
`GUANZERO_TORCH_PROFILE_UPDATES`. With every new flag off, four CPU updates
match `main` exactly in three configurations. No GPU measurement exists yet; the
prepared kit is `.work/speed-prep-2026-10-01/`.

## Auxiliary heads on the shared encoder (October 2)

`--aux-heads next,belief,outcome` (any subset; `train/history_aux.py`, report
[aux-heads-2026-10-02](../reports/aux-heads-2026-10-02.md)) adds supervised heads
that read the encoder or decision state and never enter the scoring path:
`next` predicts the next public token at every encoded stream position (all
seats and phases; factorised over the token's fields, not a flat action
vocabulary), `belief` predicts for each card the relative seat of every unseen
copy from the stored hidden counts, `outcome` regresses the acting team's round
return. Their summed loss enters the actor loss with `--aux-coef` (default 0.1),
ramped linearly over `--aux-warmup-updates` updates from the heads' insertion.
Metrics: `aux_loss`, `aux_coefficient`, `next_loss`, `next_type_accuracy`,
`next_seat_accuracy`, `next_cards_exact`, `belief_loss` against
`belief_baseline` (the hand-size proportional guess that uniform determinization
implies), `outcome_loss` against `outcome_baseline` (target variance).

A trained lineage takes the heads on resume:
`--resume latest.pt --resume-set aux_heads=next,belief,outcome --resume-set
aux_coef=0.1 --resume-set aux_warmup_updates=200`. Head weights start fresh,
every other weight and its Adam moments continue, the policy is identical at
insertion (checked bitwise on u9989's weights), the change is recorded in
`config_changes` and `progress.aux_start_update`, and old population snapshots
load without head weights (snapshot digests and saved snapshots exclude heads).
Heads cannot be removed. With `aux_heads` empty the trainer is bitwise the
previous code (three single-threaded CPU updates in the production
configuration match commit `fabcb71`). CPU cost at the production architecture:
learn +4 to +6 percent, collect unchanged. Readiness: CUDA-gated and run
(Oct 3 2026): from u9989, one night, control -1.635 / next -1.649 / all three
heads **-1.558** against DanLM (±0.035; report). The heads are a production
option; a resume with `--resume-set aux_heads=...` is the launch path. The lineage
continued from the full arm's endpoint u15094 (decision of Oct 3 2026).

## Learning-rate decay (October 4)

`--resume-set lr_final=3e-05 --resume-set lr_decay_start=U --resume-set
lr_decay_updates=N` scales both optimizers' rates linearly from `lr` to
`lr_final` between absolute updates U and U+N, then holds; `lr_scale` is
logged per update; off by default (`e2b8862`). Run once (Oct 3/4, from u15094,
[report](../reports/lr-decay-weight-avg-2026-10-04.md)): decay vs constant-rate
control +0.052 [+0.000, +0.109] head to head, indistinguishable against DanLM
(-1.357 vs -1.356). Kept for release models, not routine nights. **At the time of this October 4 report, the main
lineage continued from the constant-rate arm's endpoint u20264 (1,328.0M
decisions, -1.356 against DanLM),
`.work/lr-decay-2026-10-03/kits/main/download/results/segments/lr-main/latest.pt`.**

## Planted-habit diagnostic (September 30)

Diagnostic only, with the three exceptions approved on September 30 (fixed
styled opponent pack, continuation from a trained checkpoint, ORACLE reads the
true style); see the [plan](../reports/history-habit-diagnostic-plan-2026-09-29.md)
and [phase 0](../reports/history-habit-phase0-2026-09-30.en.md). `--habit-pack CKPT`
replaces the snapshot population with a frozen copy of CKPT whose logits get
`z * habit_strength * f(a)` on the `--habit-axis` feature, z = ±1 fixed per
match; the learner is one team (two seats) per match. `--habit-init CKPT`
continues from CKPT's weights and Adam moments at the configured learning rate
(lineage `habit-<view>-...`, `habit_init` recorded). `--habit-view full|round|oracle`:
ROUND reads a per-round stream from position 0 (`RoundEventStore`), ORACLE adds
a zero-initialised style embedding to the private query
(`HistoryPolicyConfig.style_input`, recorded in checkpoints only when on).
Requires `snapshot_updates 0`, no merged snapshot inference, no private graphs
for ORACLE. `eval/history_habit_eval.py` plays a checkpoint against the pack
through the same collector. `tests/test_history_habit.py` checks, per view and
with the production CPU flags, that collected and recomputed log-probabilities
agree and that the first PPO minibatch starts at ratio 1. The [phase 1a receipt](../reports/history-habit-phase1a-2026-09-30.en.md) records
completed CUDA gates and ORACLE/ROUND training. FULL was not run; each arm had
one training seed, so the result does not establish that history is harmful.

## Moved from TRAINING.md on 2026-11-29

The operator guide was rewritten on this date. Below are the previous sections,
word for word under their original headings (one heading level deeper, relative
links adjusted), in their original order. They are records, not instructions:
for anything you want to run, use [TRAINING.md](../TRAINING.md). Seven headings
that only pointed back to this file were deleted.

Known to be out of date in the text below (found when it was moved):

- `.venv` does not exist on the development machine.
- The action-set label is `full_face_multisets_v2`, and the same day's
  [review](../reports/play-support-review-2026-11-29.en.md) withdrew "Botzone tracks
  each card ID" and "preserves both full-house points".
- The next-trick-leader head **is** in use: from the second slice of the
  November 27 run, and on every resume of the November 29 run.
- The wider decision path has since been trained, timed and scored
  ([November 27 report](../reports/large-vs-old-2332M-2026-11-27.en.md)).
- `train/ppo_actors.py` was removed; only `train/history_ddp.py` calls
  `infra/node_local.py`.
- `.work/lineage/archive.py` covers only the old main line.
- The November 8 main run is stopped.

### Rollout speed options (November 18, 2026)

`train.history_ppo` and `train.history_ddp` accept three independent, opt-in
flags. All three default to off, including when reading older checkpoints.

| Flag | Where it acts | Requirements |
|---|---|---|
| `--rollout-triton-paged-attention` | Public encoder attention reads page tables directly during learner and snapshot collection. The collection cache metrics report kernel calls. | Paged KV cache, FP32, NVIDIA CUDA and Triton with supported head depth |
| `--rollout-decoder-kv-cache` | Projects each newly encoded public token once per private decoder layer for learner seats. Pages are released before PPO learns and rebuilt on demand. | Paged KV cache and a private sequence decoder |
| `--rollout-compact-snapshot-kv` | Projects occupied streams in the merged snapshot decoder when its sequence dimension is at least 64 and some stream slots are empty. | Private sequence decoder and merged snapshot policies |

For a resume, use the existing `--resume-set rollout_decoder_kv_cache=true`
syntax with each desired option. A resume across source identities also uses
the existing `--allow-source-change` mechanism. PPO recomputes from the public
token stream. At width 128 with three FP32 decoder layers the learner pool uses
192 KiB more per 64-token page, plus a transient gathered batch during inference.

The [implementation and replay results](../reports/velocity-rollout-optimizations-2026-11-18.en.md)
cover the queued sequence-decoder configuration. The
[October L40S measurements](../reports/paged-attention-prototype-2026-10-18.md)
cover an earlier model. For full PPO timing on the current configuration use a
scratch directory and a training checkpoint from that recipe. For example, in
an allocation with two visible L40S GPUs:

```sh
python -m bench.history_arms --resume "$CHECKPOINT" --output "$NEW_SCRATCH_DIR" \
  --device cuda --world-size 8 --spread-gpus --warmup 25 --blocks 4 --block-updates 6 \
  --arm base= --arm cache=rollout_decoder_kv_cache=true
```

Use a baseline checkpoint with all three switches off. Compare each switch
independently and then the combination. The benchmark records global decisions
per wall second, the slowest rank's update time, and the largest per-rank
allocation and reservation. Check whole-GPU memory as four ranks share each
card. Checkpoint writes are outside the timed updates.

### Choose the entrypoint

November 3, 2026 operational receipt: the [bounded Velocity league continuation](../reports/league-resume-2026-11-03.md)
uses an isolated copy of the campaign source with corrected same-shape archive
probe rebinding. Its two arms stop at update 130,000, with 12-hour Slurm
allocations. The later user-authorized automatic-continuation amendment queues
afterok successors for healthy deadline stops, honoring STOP and durable-sync
failures; crash retries remain disabled. This is a scoped experiment
continuation; the original campaign source and main training remain unchanged.
Read its source identity, checkpoint and storage-check evidence before reusing
that launcher; older campaign wrappers automatically resubmit.

The later [November 3 page-span receipt](../reports/league-page-span-2026-11-03.md)
records current-checkpoint numerical gates and one-GPU/four-rank complete-PPO
measurements before enabling `rollout_page_span=true` in the filtered arm.
Near already had this flag enabled. Preserve the arm's global batch/rank layout,
FP32 and full history; the measured gain is scoped to that option and workload.

| Task | Owning module / document |
|---|---|
| Sequence self-play PPO | `train.history_config`, `train.history_ppo`, `train.history_rollout`, `train.history_population` |
| Multiple training ranks | `train.history_ddp`; check the run's actor/rank and batch semantics |
| Load a history checkpoint for evaluation | `eval.history_policy`, `eval.policies` (`history_ppo` checkpoint marker) |
| Frozen development evaluation | `eval.history_frozen`; scalar / batched backend parity is workload-specific |
| External-agent evaluation | `eval.danlm.arena`; retain failed deals, exclusions and candidate-filter statistics |
| Paired checkpoint comparison | `eval.paired` on two `eval.danlm.arena duplicate` or two `eval.lineage_eval` outputs over one deal set |
| Checkpoint weight averaging | `train.checkpoint_average`; evaluation-only output, never a resume point |
| Test-time search | `eval.search`; [search evidence](../reports/strength-summary-2026-10-04.md) |
| Botzone package | `eval/botzone/`; [deployment receipt](../reports/botzone-search-2026-10-04.md) |
| Legacy MLP path | `train.dmc` and the M1 config only. The Stage B PPO/league trainer (`train.ppo`) and its B8/B9/B11 configs were removed on November 29, 2026 ([record](../reports/code-cleanup-2026-11-29.en.md)); existing MLP checkpoints still load through `eval.policies` |

Inspect the module's current CLI/config and checkpoint source identity before
launching. `scripts/preflight.sh` is the legacy MLP (DMC) preflight. The old
`infra/run_train.sh` RunPod wiring was removed on November 29, 2026. Local artifact paths and approved budgets in old reports do not
identify today's checkpoint or authorize a new rental.

Run configuration and CLI parsing live in `train.history_config`, which uses
only the standard library; `train.history_ppo` owns the training lifecycle.
`train.public_history` owns the NumPy public token schema and raw match streams,
shared by training, caches, evaluators and historical log writers.
`eval.history_events` captures engine actions and manages evaluator streams;
`eval.history_policy` runs the actor. `train.advantages` supplies the shared GAE
calculation; history rollout keeps its round-terminal, zero-bootstrap interface.
The original module imports remain available as compatibility exports.

### Local development checks

The [history-stack follow-up](../reports/history-stack-2026-09-26.md) adds optional
`--causal-sdpa` and `--rollout-kv-cache` paths. The
[bounded CUDA comparison](../reports/history-stack-cuda-2026-09-26.md) passed
98 Python checks and measured 1.76x / 1.50x full-update KV throughput with
all-current / mixed seats. Both remain off by default: fixed-fixture numerical
equivalence and engineering throughput do not certify long-run playing quality.
Every optimization must preserve model capability, FP32, full event history,
canonical legal support and PPO/reward/population semantics. Controlled replay
and development-baseline strength checks remain the sustained quality gate.
The cache is public-only and partitioned by
policy/environment/match; learner updates invalidate it and PPO retains full
gradient recomputation. `--profile-collection` enables synchronized diagnostic
phase timers, which must be excluded from ordinary throughput comparisons.
`--batch-snapshot-policies` (off by default; `--resume-set` may switch it and
records the change) evaluates every frozen snapshot identity's rows of a
vector step in one merged actor call over stacked head weights. It is
acceptance tier 2 for snapshot seats only (FP32 reduction-order noise; the
same uniforms from the same generator in the same order); learner rows and
sampling are unchanged and snapshot seats bypass private graphs. CPU tests
pass. On one RTX 4090 the CUDA gate passed (max merged vs per-identity
log-prob difference 9.5e-7 at production size) and an in-run A/B measured
1.355x decisions/s with 4 ranks
([report](../reports/history-snapshot-batching-2026-09-28.en.md)); no strength claim.
`rollout_trim_cuda_cache` (`--rollout-trim-cuda-cache auto|true|false`,
resume-settable and recorded) calls `torch.cuda.empty_cache()` after collect and
after learn; `auto` (default) follows the merged-snapshot arm, because with the
arm on no snapshot private graph is captured, so nothing else trims and each
rank's reserved memory ratchets. Switching the arm on also trims right after
the snapshot graphs are released. Allocator timing only: CPU tests show rows,
choices, weights and sampler bitwise unchanged; every metrics line records
reserved/allocated bytes before and after each trim and its seconds
(`cuda_trim`, `cuda_trim_seconds`). The CUDA gate passed on one RTX 4090
(bitwise apart from process-wide allocator counters) and a 30-update check kept
nvidia-smi flat at 0.12 s per update
([report](../reports/history-snapshot-batching-2026-09-28.en.md)).
`bench.history_stack` alternates dense/SDPA/KV cases with fixed learning rules
and records full-update throughput/memory. CPU mode requires `--collect-only`
and charges a learner-cache rebuild each chunk unless explicitly disabled for
a frozen-cache diagnostic. Source changes preserve the original T4 archive;
they do not silently bypass checkpoint source identity for resume.

Python profile (diagnostic, off by default): with
`GUANZERO_CPROFILE_DIR=<dir>` in the environment, `train.history_ppo` and
every `train.history_ddp` rank run `trainer.run()` under `cProfile` and write
`<dir>/rank-<r>.prof` (`pstats` format; the single-process trainer is rank 0)
when the run returns, including after a SIGTERM/SIGINT stop, or fails. Nothing
trained or sampled changes, but profiler overhead inflates every timing field,
so a profiled run is not a throughput measurement. It covers each rank's main
thread only; read it with `python -m pstats <dir>/rank-0.prof`. C functions
are folded into their Python callers' own time; `GUANZERO_CPROFILE_BUILTINS=1`
lists them, but under Python 3.12 some torch C calls then drop the enclosing
frames (`run`, `update`, `collect`) from the call tree.

Use the existing Python environment with the matching C++ extension. Fresh
installation uses Python 3.11+, C++20, CMake 3.24+ and Ninja:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt -r requirements-train.txt
./scripts/check.sh
```

The check script covers the engine and existing Python suites. Inspect its
current options before adjusting worker counts. Local tests and bounded
plumbing checks do not establish GPU throughput or playing strength.
Sustained model training runs remotely, not on this Mac.

The Transformer-specific readiness checks must cover:

1. Fresh actor/critic/heads and optimizer states; no old MLP checkpoint or
   replay loaded, including indirect reference and pool imports.
2. Every distinct house play is selectable from the default Full candidates. No MLP
   top-k, union-of-M1-candidates or reference-KL path survives in the learner.
3. Public prefixes include all observed seats and passes in order. No future
   action, opponent hand/legal list, private tribute flag or engine-private
   forced-pass flag enters the actor or shared cache.
4. Full-match history boundaries, prefix carry-over, reward attribution and
   gradients into the history encoder are correct across PPO minibatches.
5. Stored collecting policy version, candidates and loop count reproduce
   behavior log-probabilities; old-policy PPO ratios remain valid.
6. Cache/full-prefix parity, invalidation after weight updates, and isolation
   across environments, matches, seats and different snapshot weights.
7. Actual optimizer update, atomic checkpoint, interruption, resume, finite
   parameters and population-state restore for the new trainer.
8. Scalar/batched/external evaluators feed every available public event and
   reset history correctly; unsupported history policies fail explicitly.

Private cross-attention audit and Q/K normalization (October 18, 2026;
[report](../reports/private-attention-audit-2026-10-18.md)).
`python -m eval.private_attention_audit --out DIR CKPT...` collects one CPU
self-play sample of whole matches (`--sampler`, `--save-sample`/`--load-sample`
reuse it across checkpoints) and writes `audit.json` and `summary.md`:
saturation, landing, history-swap sensitivity, math-SDPA q/k gradients, Adam
state and dead ReLU units, stratified by round and tribute round. It is CPU
only and launches no training. `--private-qk-norm none|query|qk`
(`HistoryPolicyConfig.private_qk_norm`, default `none`) is an architecture
arm for a fresh lineage: `none` keeps the current lineage's architecture
record, state dict and outputs; a resume cannot change it; merged snapshot
inference (`--batch-snapshot-policies`) and the Botzone NumPy actor refuse
the other arms. `--private-fusion sum|split`
(`HistoryPolicyConfig.private_fusion`, default `sum`) is a sibling arm:
`split` reuses `attention_norm` on the q_proj input and fuses the reader
output under its own `reader_norm`, replacing the `query` arm (the two are
mutually exclusive); it carries the same resume and guard restrictions.

Full house action enumeration (November 29, 2026). Self-play and the archive
behavior probe use `ActionConfig.full()` with `suit_dedup = false`,
`prune_dominated_readings = false` and `wild_usage = all`. Every distinct
multiset of faces and every legal declaration reaches the candidate scorer.
Manifests and probes identify this contract as `full_face_multisets_v1`.
On a new lineage, the archive rebuilds probes created under the older action set.
The house rules identify the two copies of one face. Botzone tracks each actual
card ID and preserves both full-house points. See the
[entry-point and referee checks](../reports/play-information-2026-11-29.en.md).
`train.history_ppo` and
`train.history_ddp` expose `--wild-usage all|minimal` (default `all`) and
record `wild_usage` in checkpoint configs, manifests and behavior-probe
metadata; `--resume-set wild_usage=all|minimal` switches the option on resume
and rebuilds the archive behavior probe when changed. Changing
`cpp/include/gd/config.h` changes `engine_digest`, so starting a new lineage
from pre-change checkpoints uses `--init-checkpoint` rather than `--resume`.

Dead-unit fix, candidate scorer inputs, critic seat input and the tribute-keeping
observation mode (November 27, 2026;
[diagnosis](../reports/plateau-diagnostics-2026-11-27.en.md),
[run plan](../reports/from-scratch-run-2026-11-27.en.md)). All are off by default; with
them off the model is unchanged. `--negative-slope S` makes every hidden unit a
leaky ReLU (no new parameter; a resume may set it with `--resume-set
negative_slope=S`). The others add parameters or change the actor input and are
therefore only for a run from random initialization: `--hidden-norm` (LayerNorm
before each activation of the action scorer and the critic tower);
`--candidate-afterstate` (the action tower also reads the hand a candidate leaves,
243 features computed from the acting seat's own hand and the candidate,
`train.history_candidates`); `--candidate-context` (the scorer also reads the
element-wise maximum of the decision's action-tower outputs);
`--critic-seat-identity` (the critic also reads, for the three other seats, whether
a frozen snapshot plays there and its age; never an actor input; evaluation passes
nothing and reads zeros); `--private-obs-mode card_counter_tribute` (`card_counter`
plus `obs[1439:1849]`, the round's public tribute exchanges and known tribute
holdings). Callers of `HistoryActor.candidate_logits` / `candidate_outputs` must
pass `obs=inputs.obs` for an afterstate actor; the call raises otherwise. The
merged snapshot head implements all of them; `eval.botzone.numpy_actor` refuses
them. Launch gate on the target GPU: `tests/test_history_negative_slope.py -k cuda`
and `tests/test_history_candidate_features.py -k cuda`.

Next-trick-leader head (November 27, 2026; implemented and tested on CPU, not
used by any run). `--aux-heads` accepts a fourth name, `lead`: for the executed
candidate, predict which seat leads the next trick of the round (relative seat
0 to 3), or that the round ends first. The label is read from later public
events alone (`train.history_response.next_leader_labels`); on engine games the
inferred trick openings equal the engine's leading flag at every decision
(`tests/test_history_lead_head.py`). The head reads the scorer's input of the
executed candidate, never enters the scoring path, and its loss joins the other
auxiliary losses under `--aux-coef`. Logged as `lead_loss`, `lead_accuracy` and
`lead_baseline` (accuracy of always naming the minibatch's most common class).
It can be added to a trained run: `--resume-set aux_heads=next,belief,outcome,lead`
keeps every existing weight and Adam moment, and the policy is unchanged at the
moment of insertion. A resume keeps Adam moments by position, so the head is
registered after every other parameter; the three earlier heads sit before the
private decoder, and adding one of those to a decoder model is now refused
instead of misaligning the moments. No strength evidence exists for this head.

Multi-layer sequence decoder, card-counter observation masking and `nearest_pair`
population archive (November 17, 2026;
[report](../reports/sequence-decoder-nearest-pair-2026-11-17.en.md)).
`--private-decoder-layers L --private-query-slots K` (`train.history_decoder`)
replaces the single-layer private cross-attention with an `L`-layer Pre-LN
per-head QK-normalized cross-decoder with `K` query slots and query-conditioned
relative `(seat, round, step)` attention biases. `--private-obs-mode`
(`full|card_counter|card_counter_tribute|private_only`, default `full`) controls actor observation
masking via `--obs-mask-warmup-updates`. As of November 18, `card_counter` retains
545 dimensions, including hand, level/role, remaining-card counter and the
current trick (`obs[805:968]`). It masks 1,304 dimensions in the played-card,
last-action, tribute and known-holdings summaries. `private_only` retains 171
strictly private dimensions. `HistoryCritic` keeps full `obs + hidden`. The offline checkpoint
converter `train.history_sequence_migrate` was removed on November 29, 2026
([record](../reports/code-cleanup-2026-11-29.en.md)); `--init-checkpoint` still continues a
new lineage (rebasing inherited snapshot updates to `<= 0`). Both ordinary/paged KV caches and `--batch-snapshot-policies` /
`--batch-snapshot-encoder` support these options; `eval.botzone.numpy_actor`
refuses them explicitly. `--population-archive-filter nearest_pair`
(`train.history_population`, with optional `--population-archive-max-age-updates`
and persistent stratified `--population-behavior-probe-rows` /
`--population-behavior-probe-seed`) merges the closest behavioral pair when the
archive is full instead of dropping the oldest snapshot.

#### Wider decision path (2026-11-18)

For a randomly initialized lineage, `--private-hidden 512 --private-layers 3
--trunk-hidden 1024` enables the wider private MLP and residual state trunk.
The public reader still runs at `--width 128 --layers 4 --heads 8` in the target
configuration, with `--private-decoder-layers 3 --private-query-slots 4`.
The new path requires a sequence decoder, full history (`--window 0`), no style
input, `--private-qk-norm none` and `--private-fusion sum`. All three observation
modes work. The private decision representation feeds belief, outcome and the
candidate head. The next-token head reads the public encoder at its original width.

Set `--action-width 128 --fusion-width 1024 --critic-width 512 --critic-layers 3`
for the target candidate and value towers. The actor has 6,269,945 parameters, or
6,578,150 with response and all three auxiliary heads. The critic has 1,555,969.
Leaving the new private and trunk fields at `0, 2, 0` keeps the previous actor
and its original `model_config` record. Resume uses the checkpoint architecture.
The new architecture dimensions are unavailable through `--resume-set`.

Ordinary and paged caches, learner decoder K/V caching, and merged snapshot
inference/encoding with compact projections passed the local CPU checks. The
CUDA private graphs, NumPy Botzone actor and both migration tools reject the
wider path. The three evaluation entry points passed local CPU smoke checks.
On CPU, batched greedy evaluation replays close top logits at scalar shape and
uses the resulting strict argmax. The November 19 Velocity gate passed the
single-device CUDA tests on both L40S cards and stopped on a legacy frozen
replay tolerance failure. Eight-rank CUDA validation, throughput, peak memory
and playing strength are unmeasured. See the
[gate result](../reports/large-decision-trunk-plan-2026-11-18.md#11-velocity-门禁结果2026-11-19).

#### Runtime refactor (2026-10-18)

The [October 18 implementation and measurements](../reports/training-throughput-refactor-2026-10-18.md)
cover these changes:

- `VecEnv.drain_public_batch` returns owned public-token arrays for batch
  validation and stream ingestion. Rebuild the matching C++ extension with
  `cmake --build build -j` in an already configured build to enable it. Older
  extensions, custom environments and specialized event stores retain the
  scalar drain/ingest path. Event order and public/private boundaries remain
  the same.
- Ordinary and merged snapshot KV appends reserve their combined missing pages
  once. Existing pages, zero padding and the pool's reset/high-water policy are
  preserved; new physical page IDs are internal allocator metadata.
- The learner reuses actor gradient norms for encoder diagnostics and skips
  copying a next-token auxiliary input through a one-part concatenation.
  Clipping, FP32 overflow checks and auxiliary objectives remain the same.
- Every private-attention route now shares the existing math-SDPA guard for
  grad-enabled CUDA calls, including default, singleton and windowed batches.
  This extends the recorded backward safety fix; CPU, inference and public
  attention retain their previous backend dispatch.

Architecture, FP32, full match history, complete legal support, PPO/population
semantics and checkpoint/token schemas are unchanged. Local CPU verification
matched the original revision's byte fingerprints across dense, paged and
merged-snapshot cases for two PPO updates plus checkpoint resume. The report
contains suite results, component measurements and their limitations. Target
CUDA acceptance and throughput remain pending; no production deployment or
playing-strength result is recorded for this refactor.

From the repository root, use fresh output paths:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=python:oracle:.
.venv/bin/python -m bench.training_revision --verify --device cpu \
  --case paged --updates 2 --output .work/throughput-check/verify-paged
.venv/bin/python -m bench.history_public_events --output .work/throughput-check/events.json
.venv/bin/python -m bench.history_page_pool --device cpu --output .work/throughput-check/pages.json
.venv/bin/python -m bench.history_gradients --device cpu
```

Repeat verification with `--case dense` and `--case snapshots`, each in its own
output directory. For revision comparisons, run the same harness file against
each checkout's source and matching extension. `--verify` includes instrumented
state/trajectory hashing and a resumed update; omit it for separate alternating
timing trials with identical settings and warmup. Component scripts isolate
event ingestion, page allocation and gradient diagnostics, respectively; their
ratios do not substitute for complete-PPO collect/learn/wall measurements.

### Freeze the run manifest before the remote pilot

These are required manifest contents, not a ready-to-use config schema:

| Area | Record |
|---|---|
| Identity | Source revision plus dirty-source digest, engine digest, architecture, tensor/token schema, random seeds |
| Initialization | Fresh actor/critic/heads; no teacher checkpoint, optimizer or old replay |
| Observations | Full raw public match history, positions/seat/round/phase, private query fields, explicit reveal policy |
| Actions | Full house action set by default, with explicit ablation settings |
| Learning | PPO/GAE/reward boundaries, optimizer and entropy schedule, auxiliary losses and their own-self-play provenance |
| Population | Current/past Transformer identities, sampling schedule, match-stable assignments, snapshot participation counters |
| Recurrence | Standard or looped, supported depths, training-depth distribution, stored per-action depth, gradient/truncation policy |
| Evaluation | Frozen MLP checkpoint hashes/settings, development seed set, unopened final seed set, checkpoint-selection rule |
| Compute | Actual GPU/CPU quota/RAM, precision, environment count, cache/replay budget, evaluation resource share |
| Lifecycle | Explicit time/cost cap, guard, save/sync interval, artifact destination and verified teardown mechanism |

Training seats use current/past Transformer versions only. The initial
population consists of current-policy copies; frozen snapshots enter once
they exist. Fixed heuristic tribute/back-tribute is a declared exchange-only
exception, identical across arms. No MLP, greedy or styled play opponent is
silently added to improve a weak cold-start curve.

### Google Colab compute

Checked November 15, 2026. [Google One Help](https://support.google.com/googleone/answer/14534406?hl=en)
lists 200 Colab compute units (CCUs) for Google AI Pro in Canada. The
[Colab FAQ](https://research.google.com/colaboratory/intl/en-GB/faq.html)
says eligible paid plans receive the grant monthly based on the signup date,
automatically on the same Google account. Free trials are excluded; for a
family plan, the benefit is for the plan manager. The signed-in
[Colab plan page](https://colab.research.google.com/signup) showed **0 CCUs**
and Settings → Subscription did not show an active entitlement. The cause
was not verified. Check the Google One membership account and paid status
and recheck the Colab balance before budgeting any paid GPU time.

Once units are available, use Colab for short, restartable single-GPU work:
CUDA parity and component benchmarks for paged attention on a compatible GPU,
small frozen-checkpoint evaluations on fixed deals, or isolated reader
diagnostics that benefit from CUDA. Keep CPU-only probes local and long,
multi-GPU PPO runs on Velocity. Colab GPU models and session lifetimes vary;
CCUs do not imply a fixed number of GPU hours.

For a first pilot, pin source, checkpoint and seeds, record the assigned GPU
and software versions, cap the run at 30 minutes, and record the before/after
CCU balance. Save logs and results outside the temporary VM between batches
and disconnect afterward. Report component timings separately from full PPO
throughput or playing strength. No Colab experiment has been launched.

### Remote GPU pilot

Choose hardware and budget for the actual history/loop workload using
[COMPUTE_GUIDE.md](COMPUTE_GUIDE.md), not the previous MLP throughput.

1. Inspect provider inventory and existing owned resources; obtain the live
   quote and effective CPU quota. Record both total budget and elapsed-time cap.
2. Provision only the intended node under its unique manifest. Reconcile an
   ambiguous create response before retrying. A machine still initializing
   is not a failed placement; wait for runtime/SSH evidence.
3. Start the independent guard and verify ownership, deadline and teardown
   scope. A local guard requires the local machine/network to remain available;
   it is not a provider-enforced TTL. Do not assume a pod-scoped credential
   can delete the pod unless that operation was verified.
4. Upload an explicit source allowlist and the run manifest. Exclude secrets,
   local credentials, `.git`, unrelated `.work` data and old training datasets.
   No MLP checkpoint is needed by the training process. If evaluation shares
   the host, keep evaluator assets and outputs outside the training manifest.
5. Verify CUDA rather than silently falling back to CPU. Build the correct
   extension and run the new trainer's bounded update/resume checks.
6. Measure history lengths, cache/activation memory, active snapshots,
   collect/learn time and decisions per second. For loops also measure latency
   at the declared depths. Reduce environment count before silently truncating
   match history. Record any declared context ablation separately.
7. Run the bounded pilot and immutable development evaluations. Continue only
   within the actual approved experiment scope and measured resource limits.

The original fixed reward is the engine's per-round team level return, with
level-A handling preserved. Full-match win rate is an independent metric.
Do not make old MLP agreement or old MLP evaluation scores an online reward.

### Checkpoint, resume and teardown

Persist model/critic/auxiliary parameters, optimizers, counters, RNG state,
config, source identities and Transformer population metadata. Save immutable
evaluation checkpoints alongside an atomically replaced latest checkpoint.
Plan save plus sync intervals to bound recoverable lost work to ten minutes.

Resume only the same verified Transformer lineage/config. Restoring weights
alone is a warm start, not exact training-state recovery. If environments
restart, explicitly discard partial trajectories and caches and reconstruct
fresh histories; if live state is restored, verify its exact consistency.
Never resume an MLP checkpoint as the new actor or reuse old-weight caches.

Sync completed files without deleting destination data. Verify source/output
manifests and hashes, selected checkpoints, logs, raw evaluation legs and
population records before planned teardown. Interrupt/failure paths must
retain the last valid checkpoint and record any incomplete artifacts.

The `infra.runpod` inspect/status/guard/delete helper was removed on November 29,
2026; recent kits call the provider CLI from their own scripts. Pass an explicit
credential source and unique resource manifest. Secrets stay out of logs and
uploaded source. Provider teardown must target the owned resource and be
verified by provider readback (`confirmed_gone` for that helper), including
remaining hourly spend/resources. Stopping Python is not stopping billing.
Do not keep a failed node running indefinitely because artifact transfer failed;
follow the bounded shutdown plan and report any loss.

Main-lineage archive (October 6, 2026). `.work/lineage/main/` keeps one main-path
checkpoint per 100M self-play decisions plus the named milestones (u675 ...
u35588), as `u<update>-<decisions>M.pt` with `.work/lineage/index.json`
(source, decisions, sha256). `python .work/lineage/archive.py --apply` adds new
ones: local files are hard links, Velocity files are pulled over the UW VPN
and checked for lineage id and progress. Run it whenever a remote run is
checked or synced; cluster home directories are wiped each term, and
pre-u675 snapshots were lost to an earlier cleanup. Cleanup scripts must treat
`.work/lineage/` as protected. Side arms (wide, lr-decay, aux-control, ...)
share the lineage id but are not on the main path and are not archived there.

### Velocity node-local staging (October 25, 2026)

Velocity `/home` is NFS shared with other users of `max-compute-11`. Its
bandwidth is fine (cold 25–106 MB checkpoints read in about 0.1 s), but every
file open costs about 0.1 s, so Python imports from an NFS conda env starve the
node: with none of our jobs running, `import numpy` from `~/guanzero/env` took
18 s cold, and copying the 6 GB env tree crawled at 0.05 MB/s. Rules for every
GuanZero SLURM job on Velocity (scripts in `scripts/velocity/`, deployed to
`~/guanzero/bench-kit/`):

- Source `gz_job_env.sh` (training kits source its wrapper `shm_stage.sh`,
  which also stages the run dir). Never `conda activate ~/guanzero/env`.
- `/dev/shm/$USER` must be a directory owned by the job's uid with mode 0700,
  not a symlink; anything else exits 2 (`/dev/shm` is world-writable, so another
  account could otherwise plant `bin/python` or `.staged_ok`).
- The env is `/dev/shm/$USER/gz-env-local`, built from the internet by
  `build_shm_env.sh env` (uv, Python 3.12.14, `requirements-velocity.txt`, the
  cu128 torch index; about 30 s) under flock, complete only with `.staged_ok`.
  A missing env is rebuilt from the internet; a failed build fails the job.
  There is no fallback to the NFS env.
- The source tree is staged by `build_shm_env.sh src` from a tarball or
  directory into `/dev/shm/$USER/src/<name>-<key>`. The key is the sha256 of the
  tarball, or of a directory's `source-identity.json`. A changed source therefore
  gets a new stage, and a stage in use by a running job is never replaced. A
  directory with no receipt (a git checkout) gets a fresh, unshared copy each
  time. Extraction uses Python's `tarfile` `data` filter, which rejects members
  or links that escape the stage. The tree is checked file by file against
  `source-identity.json` (the trainer refuses a tree that has neither that
  receipt nor `.git`). A
  tree that ships `python/gd/_gd_core*.so` keeps it, since rebuilding could change
  the engine a run started with. Kit `*.py` files are copied to shm, and the job
  `cd`s into shm, because `python -c`/stdin put the cwd on `sys.path`.
- `PYTHONPYCACHEPREFIX`, `TMPDIR`, `XDG_CACHE_HOME`, `TORCHINDUCTOR_CACHE_DIR`,
  `TRITON_CACHE_DIR`, `CUDA_CACHE_PATH`, pip and uv caches all point into
  `/dev/shm/$USER`; `PYTHONNOUSERSITE=1`.
- The run dir lives in `/dev/shm/$USER/runs/<run>`. It is seeded from
  `~/guanzero/runs/<run>` (without the periodic `update-*.pt`; the population
  lives in `latest.pt`) and synced back every 300 s or more, plus on exit. Append-only
  `*.jsonl`/`*.log` copy only their new tail (`rsync --append`). Other files
  go to a temporary name and are renamed, so `/home` never holds a torn
  `latest.pt`. Local `update-*.pt` copies already on `/home` are pruned. Only
  the SLURM `.out` is written to `/home` directly. Seeding uses `rsync --update`,
  so a local checkpoint newer than `/home` is not rolled back. Sync runs only
  for a run dir the wrapper staged (`GZ_STAGE_RUN=1`); a kit that sets `R`
  itself keeps its own I/O.
- Sync failure stops the job. Each rsync is bounded by `GZ_SHM_SYNC_TIMEOUT`
  (600 s), and `$R/.gz-sync-status` holds the last outcome. After 3 consecutive
  failures, or 1200 s without a successful sync, the loop writes
  `$R/.gz-sync-failed`, logs `gz_job_env FATAL`, and sends TERM to the batch
  shell. The kits treat TERM as "stop cleanly, do not resubmit". The EXIT trap
  then makes one more sync attempt and exits 4, so `sacct` shows the job as
  FAILED. The shm copy stays in place; resubmit by hand once `/home` is healthy.
  Stopping bounds the work held only in node RAM to about 20 minutes, and stops
  a hammering resubmit loop against a sick NFS server.
- The GPU count comes from `squeue -O tres-alloc`; with no `gres/gpu` there,
  the job is CPU-only and every GPU is hidden (`CUDA_VISIBLE_DEVICES=`). IDX
  comes only from this node's per-node `GRES=` line in `scontrol show job -d`,
  never from the rest of that text. Job names, commands and comments are
  user-controlled, and a comment can contain newlines that forge whole lines.
  A malformed IDX, more than one per-node line, an IDX count that differs from
  the GPU count, or an IDX that disagrees with `SLURM_JOB_GPUS` exits 2.
- Guards: the job exits 2 if `sys.prefix` or `torch.__file__` resolve under
  `/home`, if the env path is under `/home`, or if torch sees more GPUs than
  SLURM allocated. `CUDA_VISIBLE_DEVICES` is set to the allocated UUIDs; a
  repaired card left out of gres stays visible through the device cgroup and
  must not be used. The env's `sitecustomize.py` refuses to start any
  interpreter, including spawned workers, whose prefix, `sys.path` or
  torch/numpy resolve under `/home`. With `GZ_REQUIRE_NODE_LOCAL=1`,
  `train.history_ddp` ranks and PPO actors check again through
  `infra/node_local.py`.

Checks after a (re)submit: the `.out` shows `guard ok` with a `/dev/shm`
prefix, the allocated GPU, and a `/dev/shm` run dir. `ls -l /proc/<pid>/fd`
for our Python processes shows no `/home` paths except the `.out`. A sync
line appears every 5 minutes. Cold NFS `import numpy` is near the 18 s
zero-load baseline. Evidence:
[velocity-nfs-staging-2026-10-25](../reports/velocity-nfs-staging-2026-10-25.md).

### Independent evaluation

**Yardsticks from October 3, 2026.** B11 is saturated (the lineage wins ~86% of
matches; the three Oct 3 arms were indistinguishable on 256 deals while DanLM
separated them), so a nightly report uses: the external yardstick, DanLM on
4,000 deals (±0.035); the internal yardstick, the new endpoint against the
previous lineage endpoint on 2,000 deals (`python -m eval.lineage_eval`,
batched MPS, about 7 minutes; identical checkpoints score exactly 0); and B11 on
256 deals as a one-line sanity check only. `scripts/eval_night.sh SEGMENT NAME
BASELINE.pt` runs all three plus a checkpoint curve against the baseline
(`scripts/eval_night_summary.py` prints it). First use: u15094 vs u9989 +0.198
[0.141, 0.259] on 2,000 deals; then u20264 vs u15094 +0.243 [0.184, 0.298].

**Paired records and averaging (October 18, 2026).** `eval.danlm.arena duplicate`
writes `per_deal`: both legs of every deal (our reward, round win, decisions,
divergence counts and, for a failed leg, the fatal kind, its detail and any
reading substitution earlier in that trick), plus `excluded_deal_ids`,
`failed_legs_by_kind`, `deal_set_sha256`, `checkpoint_sha256` and
`source_sha256`. Headline numbers and their bootstrap are unchanged.
`eval.lineage_eval` adds `deal_set_sha256` and `excluded_deals` (always 0:
one engine plays both sides). Two runs on the same deals, seed and opponent
(DanLM spec, or lineage baseline SHA) pair deal by deal:

```sh
python -m eval.paired u86800-danlm.json m7-danlm.json --output u86800-minus-m7.json
```

It reports A − B on the deals both runs scored (whole-deal bootstrap and
normal interval), the round-win-rate difference, the excluded deals of each
run with reasons, a worst-case bound had they been scored, and the unpaired
standard error and per-deal correlation, which show how much pairing helped.
Arena outputs from before this date have no `per_deal` and must be rerun.
`python -m train.checkpoint_average --output avg4.pt A.pt B.pt C.pt D.pt`
writes the uniform mean of the actor and critic weights of N checkpoints of
one lineage and architecture, recording its inputs under `averaged_from`. It
has no optimizer state, and `train.history_ppo` refuses to resume it. See the
[October 18 receipt](../reports/paired-eval-checkpoint-average-2026-10-18.md).

**Engine digest, version 2 (October 3, 2026).** `infra.history_artifacts.engine_digest`
covers the game-dynamics sources only (`cpp/include/gd/*.h`, `cpp/src/*.cpp`
minus the evaluation-only `search.h`/`search.cpp`; `python/bindings.cpp` is out).
A resume accepts an older checkpoint when the version-2 digest recomputed from
its recorded per-file hashes matches (`engine_compatible`); frozen evaluation
files may carry either digest; the B11 freeze was rewritten with the new one.

Freeze MLP evaluator checkpoint hashes and their exact policy semantics before
the pilot. An old checkpoint may load its own reference inside the evaluator
to reproduce its old behavior; that reference must not enter the learner.
Retain raw paired legs, complete-match records, exclusions and runtime settings.

Existing MLP-only evaluator example (runnable with an actual compatible
checkpoint; it does not certify support for a new Transformer checkpoint):

```sh
PYTHONPATH=python:. .venv/bin/python -m eval.arena \
  --agent /absolute/path/to/legacy-checkpoint.pt --opponent greedy \
  --deals 1000 --matches 100 --seed 20260925 \
  --device cpu --output /absolute/path/to/evaluation.json
```

For the new player, add the verified history-aware invocation here after T3.
Use same-deal team swaps and full matches against fixed MLPs. Pair and bootstrap
at the deal/match level; do not count the two legs as independent deals.
Report net levels/round and complete-match win rate separately. Include
checkpoint strength versus cumulative training GPU-hours with uncertainty.

Use development seeds for monitoring. Freeze the final checkpoint, loop depth
and primary comparison before opening the final test set; do not train on
those games or expand sample size according to the observed result. Measure
failure categories through replays, rather than assigning motives from losses.

For history policies, verify public-event delivery on each chosen backend.
Batching can change RNG consumption and numerical ties; distinguish exact
deterministic parity from distributional equivalence. Match-memory policies
must not leak history between paired legs or unrelated matches.

Compare standard and looped policies at controlled total training cost and
comparable inference budgets. A same-checkpoint loop-depth curve answers a
different question from an independently trained architecture comparison;
report both. Auxiliary prediction accuracy and current-vs-current win rate
are not substitutes for independent playing strength.

DanLM remains external evaluation only. Its platform-specific runtime,
mapping failures and rule limitations are documented in
[the original calibration](../reports/stage-c-danlm.md) and
[the later campaign](../reports/kaggle-campaign-results-2026-09-26.en.md). Keep
failures/exclusions visible and do not claim the adapter makes legal sets
identical. Historical training commands/results remain in Git history and
dated reports; they are not the new experiment's launch instructions.

### November 8 main continuation configuration

The user-authorized main run now uses next_coef=0.1 without annealing and
the strength_behavior filtered archive schedule. Its population was rebuilt
from main u155773 using the existing source's schedule-change resume path.
The launcher `~/guanzero/main-filtered-auto-2026-11-08.sbatch` preserves
two-GPU/eight-rank automatic continuation, 12-hour allocations, STOP,
checkpoint and durable-sync checks. See the
[transition receipt](../reports/main-filtered-next-on-2026-11-08.md) for exact
parameters, source identity and the pre-switch checkpoint.
