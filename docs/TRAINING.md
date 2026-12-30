# Training and evaluation: operator guide

Use [STATUS.md](STATUS.md) for dated observations and [DESIGN.md](DESIGN.md)
for the research boundary. Commands run from the repository root using the
[project interpreter](#1-environment-and-local-checks). Run kits and private
receipts under `.work/` are local to each machine.

## 0. Today

| Task | Start here |
|---|---|
| Check Borel 2 | [Formal recipe](#3-the-live-recipe) · [Check a run](#6-check-a-run) · [Handoff and interlocks](#formal-run-handoff) |
| Recover a segment | [Full checkpoint and recovery receipts](#7-resume-and-recover) · [Velocity operations](#borel-2-on-velocity) |
| Evaluate or export | [Checkpoint formats](#8-checkpoints) · [Comparisons](#9-evaluate) · [Formal curve](#borel-2-live-figure) |
| Reproduce a separate experiment | [Standalone Borel 2](#standalone-finite-runs) · [Borel 3](#borel-3-reference-and-gpu-checks) |

Borel 1 is complete. [Sketch](reports/sketch-u33728-2026-12-05.md)
(`full-actions-greedy-fresh-2026-11-30`) finished at u36000 on December 5, 2026.
The [closing comparison](reports/borel1-round-and-match-2026-12-22.md) used
Theorem u68722 and Lemma u68722 from separate runs. The later
[weight averaging study](reports/borel1-weight-averaging-2026-12-28.md)
used Lemma u71052 as its control. Always include the model name and update.
See the [closing records](STATUS.md#borel-1-已收官)
and [launch and recovery records](archive/TRAINING_EVIDENCE.md#borel-1-launch-and-recovery-records).

### Borel 3 reference and GPU checks

The [reference model](../train/README.md#borel-3-reference)
uses its own trainer. Run the focused check with the environment below.

```sh
"$PY" -m pytest -q tests/test_borel3.py tests/test_borel3_fast.py
```

For a small local reproduction, use fresh output directories. The example
reduces actor width and keeps the independent rank critic. Each update
completes one round per table. The default architecture is 64 positions,
384 channels, 64 channels per head and a 128-channel move embedding.

```sh
"$PY" -m train.borel3.ppo --output .work/b3-check --updates 1 --seed 17 \
  --width 32 --head-dim 16 --move-width 16 --depth 0 --epochs 1 \
  --feedback --plan-branches --branch-points 2
"$PY" -m train.borel3.ppo --resume .work/b3-check/latest.pt --output .work/b3-next --updates 1
```

`--depth 0` draws 1, 2 or 4 cycles uniformly per decision. Fixed depths use
the corresponding number directly (default 1). `--slots 59`, `--no-shared`,
`--no-balance`, `--feedback` and `--pooled` select the input, independent
layers, group weighting, one move update after layer four and pooled readout
controls. Set `--branch-points 0` to skip continuations. The default samples
one root per update and plays both branches to settlement with probability
0.1, otherwise to the third new lead or settlement. `--branch-depth` defaults
to 1. The allocation, rank count and future loss coefficients default to
0.05 each. Both layouts use the same targets. Set `--rank-count-coef 0`
to omit the count head and its optimizer state. The `rank_count` metric
is the unweighted cross-entropy averaged over four relative seats and
15 ranks per decision, including the mover. Natural ranks have classes
0–8 and each joker has classes 0–2. A wild heart counts at its printed rank.

The planning experiment combines `--depth 0 --feedback --plan-branches`.
The first two options select mixed depths and one candidate update.
`--plan-branches` changes only training on continuations. Omit it to
reproduce the original branch recipe.

- Reserve half the pair budget for disagreements, flipping a coin for the
  odd slot. Keep the other slots uniform. By default, screen a random pool
  of up to four positions per reserved slot in total. Compare greedy depths
  1 and 4 before continuation. Both lines then use the same `--branch-depth`.
  Neither choice is a teacher.
- Optionally add `--prioritize-close`. Keep up to 32 random positions per
  reserved slot and try the smallest gaps first. The gap is between the
  top two logits at the depth actually used for that decision, before
  sampling. Stop after filling the quota or checking four positions per
  reserved slot in total. Both modes fill any shortfall with ordinary
  pairs from the original random order, skipping already selected roots.
  The larger pool costs host memory. The option is off by default.
- Optionally add `--prioritize-endgame` (requires `--plan-branches`) instead.
  It uses the same larger pool, quota and four-probe cap, leaves the ordinary
  slots uniform and fills shortfalls from the original random order. Probes
  rank endgame follow-opponent play-versus-pass decisions first, then the
  remaining endgame or follow-opponent play-versus-pass cases, then
  follow-opponent cases, with smaller top-two gaps first inside each group.
  Endgame means a minimum hand of at most 9 cards. Following an opponent means
  the top play is not open and the public trick-holder one-hot in
  `obs[959:963]` marks the next or previous seat (works in round 0 as well as
  later rounds, distinguishing opponent-held from partner-held top plays).
  Play-versus-pass means the top two logits pick one pass and one play. Only
  public hand sizes, these public state fields and the logits enter the
  profile. The option is off by default.
- Optionally add `--critic-distill-coef > 0` with `--critic-distill-points > 0`
  (plus `--critic-distill-top-k`, `--critic-distill-beta`, and
  `--critic-distill-deep-only`) for online 1-ply counterfactual supervision
  from the live 16-slot privileged critic. Training-only teacher targets score
  each selected root's top-K candidates after advancing forced single-action
  moves (using exact `team_return` on `RoundEnd`) and form KL-regularized
  targets `softmax(log_pi + beta * V)` to supervise the deepest executed exit.
  Off by default (`--critic-distill-coef 0.0`).
- Keep the three lead and count targets. When nobody has finished and at
  most 40 cards remain at the root, extend either line still unresolved
  after the third lead until someone goes out. Predict that seat relative
  to the mover, including immediate finishes. Preselected full pairs also
  supply this label earlier in the round. Skip roots with a known first
  finisher for this target. Only pairs drawn by `--finish-share` contribute
  a return difference, even when both lines happen to settle early.
- `disagreement_pairs`, `first_pairs` and `margin_pairs` count selected
  depth comparisons, pairs with both first finishers labelled and pairs
  drawn for settlement. They can overlap. The first-finisher classifier
  shares the existing future loss weight and is absent from the player.

`--fast` enables [batched collection and learning](../train/README.md#borel-3-reference)
for the 64-position model. Add `--fast-learner` to share public key/value
projections, batch the auxiliary heads and replay fixed-size critic chunks
on CUDA. It requires `--fast`. With `--fast --depth 0`, add `--early-exit`
to retire each row after its sampled cycle in self-play. It preserves the
learner and the depth distribution. The separate `--tf32` flag enables TF32
matmul on Ampere or newer CUDA GPUs. These flags default to off and are restored
from the training configuration on resume. Batch order and floating-point
reductions can change. The depth, complete legal lists, reward and number
of optimizer steps do not change. For timing only, use the
[paired GPU benchmark](../bench/README.md#borel-3-paired-gpu-check).

Each update writes `metrics.jsonl` and atomically replaces `latest.pt`.
Resume takes the saved configuration, both networks, auxiliary heads,
optimizer, random streams, next deals and public histories. It requires
the same source and engine digests and sampler device type. Only open
trusted training checkpoints. The actor loader uses the saved slot count.
An absent rank count coefficient in early v1 configurations means disabled.
The [64-position T4 check](reports/borel3-gpu-speed-2026-12-23.md) included
the count head, `--depth 0` and two epochs. The larger measured preset uses
`--fast --batch-rows 64 --batch-history 8192`. Use `--fast` with the default
batch limits for a smaller memory footprint. Both keep the 4,096 move budget.
The [32-table learner check](topics/training-speed.md#borel-3-的学习阶段提速) adds
`--fast-learner` to the larger preset. For bounded timing without any
checkpoint output use the following command on a single CUDA device.

```sh
"$PY" -m bench.borel3_speed --output fresh.jsonl --tables 32 --updates 4 --arms fast64 learner --verify
```

The [earlier check](topics/training-speed.md#borel-3-的-t4-短测) covered the 59-position
model without the count head. The [December 26 depth-four runs](reports/gpu-checks-2026-12-26.md)
on one L40S used `--tf32` in all four arms. They did not isolate its effect
or test sustained throughput, GPU checkpoint resume, Botzone timing or
playing strength.

## 1. Environment and local checks

In the primary development checkout, select the local Python 3.12 environment.

```sh
export PY="$PWD/.work/external/danlm-venv/bin/python" PYTHONPATH=python:oracle:.
```

For a new checkout, set `PY` to the absolute path of a virtual environment's
Python instead. Install `torch>=2.9,<3`, then the dependencies in
[requirements-dev.txt](../requirements-dev.txt) and
[requirements-train.txt](../requirements-train.txt). V1T needs `onnxruntime`.
DanLM's compiled engine requires CPython 3.12 on Apple silicon. For Linux
use [the portable evaluator](#against-danlm-on-linux).

```sh
./scripts/check.sh          # routine local check, including the build
./scripts/check.sh --full   # full suite when needed
```

Pass `-DPython_EXECUTABLE="$PY"` on a fresh CMake configure to avoid an
incompatible system Python. `scripts/check.sh` does this automatically. It
uses `$PY` if set, otherwise an active environment, `.venv`, or
`.work/external/danlm-venv`, in that order (a relative `PY` is taken from the caller's directory), then runs the build, C++ tests, oracle,
pytest, two fuzz runs and `scripts/check_docs.py`. The [local selection](../tests/README.md#run)
uses two pytest workers and 2,000 rounds per fuzz driver. The full run includes distributed
tests and 20,000 rounds per driver.

For quick iteration, `./scripts/check.sh --pytest tests/test_engine_digest.py`
builds just the extension and runs the specified tests. A linked Git worktree
also looks for the primary checkout's `.work/external/danlm-venv/bin/python`
after the local choices above. Each worktree keeps its own build and imports.

Sanitizers on macOS: `undefined` only (AddressSanitizer hangs here). Keep the Python extension out, or the instrumented module replaces
the one in `python/gd/`:

```sh
cmake -S . -B build-ubsan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGD_SANITIZE=undefined -DGD_BUILD_FUZZ=ON -DGD_BUILD_PYTHON=OFF
cmake --build build-ubsan -j && ./build-ubsan/cpp/tests/gd_tests
UBSAN_OPTIONS=halt_on_error=1 ./build-ubsan/cpp/fuzz/gd_fuzz --rounds 100000 --threads 6
```

[CI](../.github/workflows/ci.yml) runs a Linux CPU build, C++ tests, the oracle, pytest, fuzzing, documentation checks,
and address and undefined behavior sanitizers. Three jobs split pytest using the same
two filters. The first runs Borel, snapshots, rank and rerun cases, the second
runs the remaining history tests, and the third runs everything else plus the
native, fuzz, documentation and sanitizer checks. Each uses four pytest workers
on runners with at least four CPUs and 12 GiB of available memory, otherwise
two. The `build-and-test` status requires all three jobs. Push and PR checks are independent.
Only newer runs on the same PR supersede earlier PR checks. Use `./scripts/check.sh --full`
to run the complete release suite locally.
**CUDA and Triton require [separate GPU tests](../tests/README.md#skips).**
Local tests and smoke runs of a few updates are fine. Long local training requires explicit
authorization under [the project rules](../AGENTS.md#authorization-and-live-status).

## 2. Entry points

Module maps: [train/README.md](../train/README.md), [eval/README.md](../eval/README.md). Every `python -m` command below accepts
`--help`.

| Command | What it does |
|---|---|
| `python -m train.history_ddp`, `python -m train.history_ppo` | Train with several processes ("ranks", what the cluster runs); in one process |
| `python -m train.checkpoint_average` | Average weights of several checkpoints, evaluation only |
| `scripts/eval_danlm.sh`, `scripts/make_slim.py` | Standard DanLM evaluation of one checkpoint (section 9); evaluation-only copy of a checkpoint (section 8) |
| `python -m eval.danlm.batched_arena duplicate` | DanLM evaluation, batched on the Mac GPU; greedy Transformer only |
| `python -m eval.danlm.arena duplicate` | Same protocol, one decision at a time on CPU; any policy spec |
| `python -m eval.lineage_eval` | One of our checkpoints against another |
| `python -m eval.paired` | Deal-by-deal difference of two result files |
| `python -m eval.ladder` | [Local ladder](../eval/README.md#local-ladder), redeal and reverse seats. Use `--same-hands` for duplicate controls |
| `python -m eval.history_frozen` | Fixed history checkpoints listed in a `--freeze` JSON |
| `python -m eval.search` | Test-time search probes |
| `python -m eval.botzone.export`, `python -m eval.botzone.pack`, `python -m eval.botzone.judge` | Botzone weights, upload package, local referee |
| `python -m play.server`, `play/share.sh` | Play against a checkpoint in the browser |

### Interpreting a resume after the December 26 review

Ordinary training flags do not override the recipe in a checkpoint. A
conflicting explicit value now emits a warning. Use allowed overrides such as
`--resume-set num_envs=64` only for the intended experiment. Verify the
manifest and confirm that `step_decisions` equals the requested tables times
the rollout length on each rank. Check [the formal release](#3-the-live-recipe)
separately before resuming Borel 2.

In the revised trainer a positive-update restart uses separate fields for
update and rank in the deal seed, including rank zero and a single worker.
The same restart remains reproducible but deals differ from the earlier code.
Fresh starts retain their seeds. For old checkpoints the participation totals
begin at `global_snapshot_counts_since_update`. Use the global step counters
for historical opponents, never the sum of per-rank cumulative counts across
restarts. The source transition checks still apply.

## 3. The live recipe

**Borel 2.** Formal self-play began from random weights on December 21,
2026. The Colab rehearsal and precision probes supplied no training state.
See [current status](STATUS.md), the [one-hour comparison](reports/borel2-recipe-2026-12-26.md)
and [model configuration](../train/README.md#borel-2-reference-training).

**Submitted on December 27, job 27917.** The [local receipt](../.work/borel2-formal-20261221/fast25-1227/submit2.log)
records a single continuation from the recovered u16824. The [kit](../.work/borel2-formal-20261221/fast25-1227/kit.json)
pins `d1a71016` (source `f81adbe56e49`). The [preflight](../.work/borel2-formal-20261221/fast25-1227/Fast+Compile.json)
requests `l40s-tf32-fast`, snapshot probability 0.25 and whole-learner compilation.
Rollout and optimizer graphs are enabled. The separate learner graph, BF16 and
FP8 are off. The engine, seed, eight ranks, pass counts and four-match limit
below carry over. Verify the actual settings and any fallbacks on all ranks
once the job starts. Check the [handoff](#formal-run-handoff) before intervening.

With eligible snapshots, one seat always uses the learner. Each other seat,
including its partner, draws a past policy independently with probability
0.25 under this recipe. That gives an expected 18.75% of all newly assigned
seats. Neither the realized seat share nor the fraction of decisions by past
policies is fixed. This frozen release predates the global step counters
described above.

**Verified through u16824.** All eight manifests for job 27769
(u12507–u16824, release `204c8b1a`) recorded the previous recipe.

| Check | Job 27769 |
|---|---|
| Identity | Source digest prefix `b2c3a13e3571`, engine `2dc636ab06cb`, seed `2026122193`. Compare full digests against the frozen kit. |
| Collection | Two L40S GPUs, four MPS processes per GPU, 128 tables per process × 64 decisions. Each update collects 65,536 decisions. Snapshot probability 0.50. |
| Arithmetic | `--preset l40s-tf32` from u14 onward. Confirm `float32_precision.effective` is `tf32` on each rank. |
| Learning | **One actor pass, two critic passes** (`--actor-epochs 1 --critic-epochs 2`). These overrides take precedence over `epochs=2`. |
| Batches | `--resume-four-matches` keeps eight matches per optimizer minibatch per process, at most four per forward/backward pass, a 22,000-candidate target and no cross-minibatch balancing. |
| Checkpoints | Full saves every 124 updates. For the segment ending at u16824 use the [separately verified recovery copy](#7-resume-and-recover). |

The [standalone launcher](../scripts/velocity/borel2_run.py) on this branch
implements the earlier two-pass recipe. The formal controller uses its own
frozen release with separate epoch options.

### Borel 1 reference configurations

Lemma (`scale-bplus-2026-12-07`) and Theorem (`scale-c-2026-12-07`)
shared an optimizer and rollout upgrade on December 12.

#### What differs between the two runs

[Lemma and Theorem settings](archive/TRAINING_EVIDENCE.md#what-differs-between-the-two-runs)
include their dimensions, seeds and cache settings. The
[December 7 launch](archive/TRAINING_EVIDENCE.md#original-lemma-launch-on-december-7)
predates the archive age change and the December 12 release.

#### Continuation settings from December 12

[The archived release](archive/TRAINING_EVIDENCE.md#continuation-settings-from-december-12)
records the original commands, source tag and checksums. For Lemma u21222–21417
and Theorem u26893–28019, exclude the superseded `9c77ebebf72c` build, which
could reuse stale inference weights. The clean reruns used source `3b83aea95caf`
and engine `83392eeff526`. Check the source when update numbers overlap.

### Optional training speed settings

These options default to off. A checkpoint stores the chosen values. On a resume use
`--resume-set` with the underscored key names as described below. Keep `--minibatch-matches`,
`--ddp-global-minibatch`, the world size and the epoch count fixed when comparing them.

* `--microbatch-matches` sets how many matches share one forward/backward pass. A value of 8
  with 8 matches per minibatch normally makes one pass per optimizer step on each rank.
  `--microbatch-candidates N` also splits before adding a whole match that would take the
  chunk above N legal candidates. Zero disables that limit. A single larger match runs
  intact, so the target cannot guarantee a memory ceiling. Check `microbatches` per rank,
  peak memory and allocation retries once the archive fills. Changing chunk boundaries can
  slightly change auxiliary-loss weighting because some heads average over events or cards.
* `--fused-adam` combines the FP32 Adam operations for each network on CUDA. The default is
  off. Use `--resume-set fused_adam=true` to enable it on an existing run, or `false` to
  switch back. Both paths restore the saved moments and step counts. Rounding can differ.
  The fused implementation keeps step counters on the GPU, the default keeps them on CPU.
  Joint inference must explicitly drop the stacked learner weights after collection.
  On a continuous run with learner decisions and joint inference on each worker,
  `snapshot_heads.writes` should increase every update on every worker. A flat counter
  requires investigation. Writes for newly loaded opponents count too, so use the
  merged-versus-separate sampling regression in `tests/test_history_snapshot_greedy.py`
  to check the actual learner outputs.
* `--balance-candidates` requires a positive candidate target and room for a full
  minibatch of matches. After shuffling, it exchanges whole matches between the heaviest
  and lightest full minibatches when that reduces their difference and the receiver fits.
  This can change which samples take an optimizer step together. The order of RNG draws,
  sample coverage, last partial minibatch and step count are unchanged. Inspect
  `candidate_swaps` in each rank's metrics. Disable this option to keep the original shuffle.
* `--rollout-prefill-learner-cache` requires `--rollout-kv-cache`. It rebuilds public
  histories for matches with a learner seat together at collection start. With round
  summaries the cache stops at the last observed event. If the next decision starts
  another round, the normal decision path advances the entry. This also works with the
  joint learner and snapshot encoder.
* `--rollout-joint-learner` batches the learner and historical policies in one inference
  call. It requires `--batch-snapshot-encoder` and matching learner and snapshot decoder
  cache settings. The learner still samples, the snapshot policy still follows its configured
  rule and public caches stay separate by identity. FP32 rounding can change a sampled game.
* `--rollout-grouped-router` scores every legal candidate with the weights of the
  policy that owns the decision. It skips padding across policies and can also
  skip heavily padded work in the rank encoder. With merged encoders and
  `--rollout-triton-paged-attention`, it also groups projections of new public
  events when streams have very different lengths or group sizes. Every live
  position keeps its own history, causal attention and decoder K/V.
  It needs `--batch-snapshot-policies` and `--candidate-router-triton`.
  Grouped projections use IEEE FP32 by default. Enabling `--tf32` requires
  NVIDIA compute capability 8.0 or higher. The resume key is
  `rollout_grouped_router`, independent of `rollout_joint_learner`.
* `--learner-cuda-graphs` captures the forward and backward of the rank encoder, public
  stream and round summarizer on CUDA. This requires the rank encoder, round summaries and
  causal SDPA. The trainer uses the live parameters and falls back to eager execution for
  larger shapes. `learner_graph_counts` records each path. Graph memory stays allocated
  during collection. To reclaim that memory at the next CUDA resume use
  `--resume-set learner_cuda_graphs=false`. A resume must keep the original sampler device type.
  Each distributed worker captures on its assigned GPU. If another GPU already owns
  the process-wide graph capture stream, a second trainer in that process warns
  and uses eager learning.
* Set `GUANZERO_PINNED_UPLOAD=1` before launching the process to stage packed CUDA uploads
  in pinned host memory. This process setting is independent of the checkpoint. Confirm it
  in the manifest under `inference.pinned_upload`.
* With `--ddp-backend ipc`, one process per GPU participates in NCCL when the
  job spans multiple GPUs. `manifest.json` records `distributed.gpu_leaders`,
  `nccl_version` and the requested `nccl_shm_use_cuda_memcpy` setting for such
  jobs. Check the actual route with NCCL's initialization logs. Leave the
  transport at its library default unless a separate whole-update comparison on
  that machine supports a change.

See the [benchmark procedure](../bench/README.md#comparing-training-options) and
[measured results](topics/training-speed.md) before applying the settings to a long run.

### What a resume may change

For the mainline trainer at `571c173`, `--resume CKPT` takes the recipe from the
checkpoint's saved `config`. Only `--updates`
(an absolute target), `--resume-set KEY=VALUE`, and the launch arguments that are not saved (`--output`, `--device`, `--world-size`,
`--spread-gpus`) take effect. Changes are recorded in `config_changes`.
For the separately released Borel 2 epoch overrides, see [the live recipe](#3-the-live-recipe).

- Allowed keys: `RESUME_OVERRIDES` in `train/history_config.py`. They cover batch layout, checkpoint cadence, speed options, population
  settings and auxiliary losses. Architecture fields are refused, with two exceptions: `aux_heads` may gain a head,
  and `negative_slope` may change. Several keys change training dynamics (`snapshot_updates`, `population_*`, `wild_usage`,
  `negative_slope`); treat them as experiments. Only `lead` can be appended to a decoder model; adding an earlier head is refused
  because optimizer state is stored by position.
- Rollout options removed on Dec 7, 2026 (`rollout_triton_cache`, `rollout_private_graphs`, `rollout_decision_graphs` and their
  budgets) are dropped from an older checkpoint's config when off; a checkpoint that had one switched on is refused
  (`RETIRED_SWITCHES` in `train/history_config.py`).
- Options removed on Dec 9, 2026 load the same way: a stored config that holds them at the value every kept checkpoint has
  loads with the key dropped, and any other value is refused with an error naming the key (`RETIRED_OPTIONS` in
  `train/history_config.py`, `RETIRED_POLICY_KEYS` in `train/history_model.py`). They are the window control, the
  planted-habit diagnostic, style input, private Q/K norms and split fusion, shared router rounds and the `loop=K:` evaluation
  depth, the explicit response mode, rollout temperature, epsilon and behaviour-weight cap, the learning-rate decay
  (`--lr-final`, `--lr-decay-*`), `--init-checkpoint`, `--batch-snapshot-policies-schedule`, `--rollout-device` (a stored
  `cuda` means the training device), `--ddp-backend nccl`, the observation-mask warmup and the `private_only` mask, and
  `normalize_advantages`. `--obs-mask-warmup-updates` is still accepted at 0 so existing launch lines parse; a checkpoint
  saved mid-warmup (`obs_mask_prob` below 1) is refused.
- `--allow-source-change` is needed when any hashed source file differs from the checkpoint's ([what is
  hashed](../train/README.md#source-identity)). It is recorded in `source_changes`.
- The **engine digest must match even with that flag**. It hashes the bytes of `cpp/include/gd/*.h` and `cpp/src/*.cpp` except
  `search.h`/`search.cpp`, so a comment edit there also changes it. `--allow-engine-change` (which includes
  `--allow-source-change`) resumes anyway and records `engine_changed: true` in `source_changes`. Use it only when the game
  dynamics are the same (comments, formatting, a refactor the engine tests and oracle cross-checks pass on); a change to the
  rules or to what the actor observes needs a fresh run or the run's own packaged source. The token schema must still match.

### Round summaries (opt-in, fresh lineage only)

`--round-summary-tokens 4 [--round-summary-layers 2]` with `--private-decoder-layers >= 1` makes the actor read the
current round as raw events and every finished round as 4 per-seat summary vectors, instead of the whole match
([design](reports/round-summary-plan-2026-12-06.md), [code map](../train/README.md#round-summaries)). It is an
architecture choice: `--resume-set` refuses it, a resume keeps the checkpoint's value, and the default 0 leaves the model, its
config record and old checkpoints unchanged. It runs with `--rollout-kv-cache`, `--rollout-paged-cache`, `--rollout-page-span`,
`--rollout-decoder-kv-cache`, `--rollout-snapshot-decoder-kv-cache`, `--batch-snapshot-policies`, `--batch-snapshot-encoder`,
`--candidate-router-rounds`, `--aux-heads`, `--rollout-prefill-learner-cache` and `--tf32`. The Botzone NumPy player
implements summaries for decoder actors without search. Matches are limited to 254 rounds. The CUDA variants (including `--rollout-triton-paged-attention`) have tests
that skip on a CPU host; run them on a GPU before a real launch. In the update log, `mean_prefix`/`max_prefix` still count the
public events of the whole match before each learner decision; `mean_effective_prefix`/`max_effective_prefix` count what the
private decoder actually reads (`4 · min(round, max_rounds)` summaries plus the current round's events); the latter two are `null` without
round summaries.

With `--batch-snapshot-policies --batch-snapshot-encoder` on a GPU, frozen snapshots run only from the collector's stacked
copy, so the trainer keeps the population's own snapshot copies on the CPU (checkpoints are unchanged); the stacked copy grows
four slots at a time (24 resident snapshots: 24 slots). A failed resize, shrink or slot write (for example out of memory) drops the whole stacked copy, and
every snapshot is rewritten from its CPU source on its next use.

Resume reads the checkpoint onto the CPU first, memory-mapped when PyTorch allows it, so the ranks of
a multi-process resume share the file's pages instead of each reading a private copy, and nothing is mapped onto a GPU. Only
the learner's actor, critic and optimizer moments move to the GPU; population snapshots are copied straight to where they
live (the CPU when fully merged), and the payload is dropped before the first update.

### 15-rank frontend (opt-in, fresh lineage only)

`--private-rank-layers L [--private-rank-width 192 --private-rank-heads 8]` with `--private-hidden > 0` replaces the private
MLP with 16 x 16 attention over 15 rank drawers (2..A, two jokers) and one global drawer, built losslessly from the same
observation; `--candidate-rank-readout` (with `--candidate-router-rounds`) adds each candidate's rank tokens to its router
input ([plan](reports/rank-field-frontend-plan-2026-12-06.md), `train/history_rank_encoder.py`). Like round summaries, it is an
architecture choice: `--resume-set` refuses it and the defaults leave the model and old checkpoints unchanged. It runs with the
paged cache, round summaries, the router (Triton included) and fully merged snapshots; the Botzone NumPy player implements it; the private attention audit refuses it.

## 4. Where we run

- Velocity, the university Slurm cluster, runs Borel 2 on two L40S GPUs (48 GB each).
  See [Borel 2 on Velocity](#borel-2-on-velocity) for segment boundaries.
  When planning a new allocation, check how many CPU cores, GPUs and how much
  host RAM are free **together**. Compare CPU-hours, GPU-hours and time to finish
  the same work. For a fixed update count, a smaller CPU allocation wins on elapsed
  time only if the earlier start covers its additional runtime. In the
  [December 22 comparison](topics/training-speed.md#borel-2-的-cpu-核数和排队时间), that difference
  was 12–15 minutes per 800 updates. Prefer the faster layout when GPU time
  is scarce. Consider 16 CPUs for a future CPU-constrained window if the queue
  advantage exceeds the measured cost for that workload. Recheck throughput after
  recipe changes. Preserve existing queue positions and approved continuation settings.
- For hardware comparisons, alternate warm runs on one host with the actual
  histories, snapshots and process layout. Confirm precision and fallbacks on
  every run. See [measured results](topics/training-speed.md) and the
  [earlier hardware and kits](archive/TRAINING_EVIDENCE.md#previous-hardware-and-launch-kits).
- `--tf32` (implemented December 6, 2026; default off, resume key `tf32`) sets `torch.backends.cuda.matmul.allow_tf32`,
  `torch.backends.cudnn.allow_tf32` and `torch.set_float32_matmul_precision("high")`; off sets them to IEEE (`"highest"`). The
  Triton attention kernels keep `input_precision="ieee"` either way. With TF32
  enabled, grouped linear projections round both inputs to TF32 and accumulate in FP32.
  The flag and `NVIDIA_TF32_OVERRIDE` must agree. Using `--tf32` with
  `NVIDIA_TF32_OVERRIDE=0`, or the flag off with the variable set to anything but `0`, refuses to start; a job that turns on
  `--tf32` must drop `NVIDIA_TF32_OVERRIDE=0` from its environment. Data-parallel ranks must all report the same precision.
  The effective precision is printed at start, stored as `float32_precision` in `manifest.json` and the checkpoint, and logged per
  update. It passed its gate on a trained `router4` checkpoint on December 6, 2026 (0 non-tie first-choice flips; the
  one-off checker `bench/tf32_check.py` was removed on December 9, 2026, see the [historical measurements](archive/SPEED_HISTORY.md#试过什么结果怎样)).
- `--rollout-snapshot-decoder-kv-cache` (implemented December 6, 2026; default off, resume key) stores the private decoder's
  projected key/value in the snapshot seats' paged pool, as `--rollout-decoder-kv-cache` does for the learner. Requires
  `--rollout-paged-cache` and a private decoder; same function up to FP32 summation order; opponent sampling and population
  rotation are unchanged. Memory: a pool page costs `(2 × (layers + decoder_layers) + 1) × width × 4` bytes per token instead of
  `(2 × layers + 1) × width × 4`; for the router4 recipe (width 128, 4 layers, 3 decoder layers) 7,680 instead of 4,608 bytes,
  +67% on the snapshot pool only. Estimated at about 130,000 resident snapshot tokens per process, that is roughly +0.4 GB per
  process (+1.6 GB per card at 4 processes); read the real figure from the collection cache metrics (`pool_reserved_bytes`)
  before turning it on in a 1-GPU layout.

## 5. Package and launch

Check [authorization and budget](../AGENTS.md#authorization-and-live-status)
before submitting. Keep each launched kit intact under `.work/`. Use a new
directory and a committed source revision for a separate experiment.
For the formal run, check [the existing controller](#formal-run-handoff)
before considering any manual action. The [standalone examples](#standalone-finite-runs)
and [earlier launch kits](archive/TRAINING_EVIDENCE.md#previous-hardware-and-launch-kits)
use different settings.

### Borel 2 on Velocity

The formal run uses four processes per GPU and saves every 124 updates.
After u3200 the controller requests one 24-hour normal allocation at a time
with two L40S GPUs, 32 logical CPUs and 128 GiB RAM. Slurm signals the
batch shell 15 minutes before expiry. The frozen CLI needs an integer, so
each launch supplies the starting update plus one billion as a placeholder.
Only the actual last update determines the next start. There is no cumulative
target or end date.

The four-match limit was introduced at the u3720 recovery after an
out-of-memory failure. It preserves every legal play. Disabling candidate
balancing can change which matches share an optimizer step. Keep the
[release settings](#3-the-live-recipe) on continuation. The timed wrapper
checks the separately staged monitor's digest.

The timed wrapper verifies each numbered checkpoint against shared storage
before releasing older tmpfs copies. It retains the shared checkpoints through
final verification and checks their file identities at exit. Use the paired
checkpoint journal alongside the monitor's list of remaining node files.
An ordinary handoff requires the
scheduled stop receipt, successful trainer and Slurm exits, contiguous
eight-rank logs, verified digests, an empty queue, over 160 GiB free and no
stop request. Low space during a run requests a save and stops the chain.
For failed jobs see [the reviewed recoveries](#7-resume-and-recover).

After the controller has reviewed a job and handed off to its successor, a
separate VPS worker can retire superseded full files from completed jobs.
It protects the latest five distinct reviewed updates, the current resume
input, the full checkpoint nearest each 10,000-update milestone, unfinished
evaluations and the current highest mean net level score in the standard
4,000-deal DanLM evaluation. Milestones use the nearest multiple of 124.
For each 1,000-update milestone, it verifies a slim copy on Velocity under
`retention-v1/slim/` before removing the original. End-of-job SHA-256 lists
remain historical receipts. Check `retention-v1/removed.jsonl` and actual
file presence when recovering. All completed evaluation policies and scores
stay on the VPS. The temporary evaluation full copy is removed only after
the policy, checkpoint digest and merged result have been checked. The worker
leaves training and evaluation logs intact. Any verification error pauses
cleanup independently of the training controller.

#### Formal run handoff

The controller, evaluator and retention worker each have one writer. On the
operator machine check `systemctl --user status borel2-{chain,live,retention}`
before using any older session instructions. Local paths below start at
`.work/borel2-formal-20261221/`. Read the newest entry in
[STATE.md](../.work/borel2-formal-20261221/STATE.md), then reconcile
[controller state](../.work/borel2-formal-20261221/chain/state.json), the
submission receipt and the scheduler. The [old handoff](../.work/borel2-formal-20261221/compile-1227/HANDOFF.md)
documents the recovery. Its proposed uncompiled restart was superseded by
[job 27917](#3-the-live-recipe). Editing this checkout does not deploy a replacement.

| Owner | Inputs and receipts | When to stop |
|---|---|---|
| `chain.py` and `chain_check.py` | `chain/lock`, `state.json` inside `chain/`, scheduler record, `review.json`, `verified.sha256` and `paired.json` for timed runs | A local `chain/STOP`, a current `intent-<job>` or an uncertain submission requires reconciliation with the scheduler and submission receipt. Never retry a missing reply blindly. |
| `continuation.sh` | `kit-tf1/SHA256SUMS`, frozen archive, previous latest file and digest, Slurm receipt in `chain-after-<job>/job.id` on the cluster | Keep the **positive** Lemma interlock `../runs/scale-bplus-2026-12-07/STOP` on the cluster. It must exist. The formal root, previous segment and sibling `../borel2-formal-20261221` must have **no** STOP. |
| `live/driver.py` and `live/actions_eval.py` | `live/lock`, `actions/dispatch.lock`, `actions/revision`, slim receipt, per-request `run.json`, shards, merged result, `point.json` | `live/STOP` stops the loop. `PAUSE_EVAL` suspends evaluation. `LOCAL_ONLY` selects local shards. Check outstanding requests before cleanup. |
| `retention/manage.py` and `remote.py` | `retention/lock`, reviewed handoffs, completed scores, slim receipts, `last-job` and the remote removal journal | Respect `retention/STOP`, `PAUSED` and remote `retention-v1/STOP`. Keep **all** files from recovered job 26769. Check the applicable handoff plan and journal for later jobs. |

For offline inspection run `python -m scripts.velocity.borel2_audit RUN_DIRECTORY`
from the repository root. This reads the local journal, checks eight ranks
through each reviewed checkpoint and replays the protection rules. For each
reviewed continuation after u13 it also requires the two-card TF32 preset,
MPS, 128 tables per rank, consistent manifests, and finite training metrics
with positive gradient norms. See [the recorded flags](reports/data/recheck-2026-12-26/receipt/flags.csv).
This offline check does not monitor a live job or change its stop conditions.

Read `participation` per reviewed segment. Each rank starts with an empty
buffer on resume. At every update, the previous `carried_rows` plus newly
collected `learner_rows` must equal `update_samples` plus the new carry.
Only `update_samples` went into learning. The audit subtracts the counters
in the previous writer's checkpoint from each rank's local totals.
Job 27769 reset non-writers to zero and also logged global counts, so
the audit checks its local deltas against both global steps and totals.
The December 27 kit again inherits the writer's counters on every rank.
Without `snapshots/borel2-26377/train/metrics.jsonl` the first continuation
omits the snapshot and rule breakdown. Divide `snapshot_seat_matches`
by four times `assigned_tables` for the share of seats assigned to snapshots.
Use `snapshot_decisions` over `decisions` for their share of play including
exchanges in the denominator. `rule_decisions` is the residual under the
formal heuristic tribute policy.

For the [December 27 release](#3-the-live-recipe), the audit checks the exact
`l40s-tf32-fast` switches, snapshot probability, pass counts and four-match
limit. For reviewed segments, `fast_runtime` sums each rank's Adam and clipping
steps across updates. Both run eagerly on at least the first step of each
update. Rollout counters are cumulative. Short replays count toward grouped
replays. Read `summary_page_writes` separately from `summary_graph_replays`,
which include checks against eager execution. The frozen trainer logs the
compilation request but omits call counts, so `compiled_calls` is null.

**Offline check for the u16824 handoff.** Job 27769 failed during final sync.
The audit rejects this by default. Supply the SHA-256 of the independently
approved [recovery review](../.work/borel2-formal-20261221/compile-1227/review.json)
for this job. Keep the pin independent of the chain being audited.

```sh
python -m scripts.velocity.borel2_audit .work/borel2-formal-20261221 \
  --sync-review-sha256 342468efda9d44aaad93fafb70dae712547cac031e143542a236e19c2f016c88
```

Each pin must match one reviewed timed stop with Slurm `FAILED 4:0`, a successful
trainer exit, a separate recovery path and the exact file list digest. The
ordinary checks on paired copies, all eight ranks and the next handoff still
apply. The audit reads receipts only. Its `protected_full` list reflects the local
plan. The remote guard also protects every surviving file through job 27769.
The reported source belongs to the last **reviewed** segment. Check the
[source transition](../.work/borel2-formal-20261221/chain/source-after-27769.json)
separately. Keep the failure receipt and verify the [recovery copy](#7-resume-and-recover).

For an approved trainer upgrade, pin both source digests in `chain/source-after-<parent>.json`
under `previous_source_sha256` and `source_sha256`. The next reviewed segment
must record the same change at its starting update. The rules engine and
lineage must stay unchanged. After job 27457 the timed wrapper checks the
separate release archive before submission and again at startup. Only the
first transition uses `--allow-source-change`.

The audit lists unscored directories even if no evaluation is running. It cannot establish
remote file presence or authorize a submission or removal. The private
workers' `preview` commands can write files and contact remote services.

Keep the frozen `main/` evaluator, `live-src/` renderer, `figures/` checkout
and Actions revision with the run. The two Linux workflows have the same
filename. On `main`, `danlm-eval-linux.yml` reads public release files and
merges results in Actions. For the [formal curve](#borel-2-live-figure), the
coordinator pins `eval/borel2-actions` and merges private evaluation results
locally. Never upload a recovery checkpoint.

#### Standalone finite runs

The examples below use different resources and a separate seed.

Use the standalone launcher for a finite segment of the December 20 Borel 2
recipe. Keep it in a new directory, separate from the Lemma runs. Each process
collects 128 environments × 64 decisions per update. Changing the number of
processes changes the amount of data per update. Keep the rank count, seed,
source and checkpoint fixed for implementation comparisons. A shared card
uses a private MPS daemon. Multi-process training uses IPC with a global
minibatch. All additional performance switches default to off.

Append `--preset l40s` to both the preflight and the positional arguments
of `borel2.sh` to select the optimized implementation. Use 1, 2 or 4
processes on one GPU or 2, 4 or 8 on two GPUs. The preset enables the
candidate projection and gradient kernels, long candidate report tiles,
gated updates, small attention and public summary page replay. Multi-process
runs start the candidate gradient reduction during backward. Only processes
sharing a card also use fused local sums and share the Adam state and
historical candidate projection weights. The grouped table reserves
space for 24 versions.
The population, legal plays and sample selection are unchanged.

Check the expanded `runtime` object in the preflight output. The launcher
also writes it to `segment.json`. Omit the preset for a fresh baseline.
On resume, omitted flags retain their saved values. A preset cannot be
combined with `--set` or unrelated saved runtime settings.

Use `--preset l40s-tf32` only for a deliberate change of arithmetic. Use
the same preset for preflight, launch and each TF32 resume. The wrapper
removes the IEEE override after the hardware checks. CUDA matrix products
and grouped projections can use TF32, with FP32 weights and accumulation.
Attention kernels with an explicit IEEE input setting keep it. This preset
disables the IEEE-only fast paths together on resume. It keeps checkpoint
copy and overlap, input prefetch, label reuse, grid and review partials,
shared grid review, adaptive cache trimming, compact contexts and byte
uploads. Ranks sharing a GPU retain the fused local gradient sum.
The world size, optimizer, population and teaching progress are preserved.
Inspect the effective precision on each rank. Do not pool timings across
the precision transition or assume identical training trajectories.

On shared cards the preset checks for 142 visible streaming multiprocessors
per MPS client. A restricted client can change the FP32 matrix kernels
and reduction orders. The wrapper checks the device reported by
CUDA and never changes a resource cap.

Keep the same device layout for a continuation. In particular, a two-process
checkpoint using shared weights retains that setting. Moving to a dedicated
GPU per process requires a separate, explicit reconfiguration. Even with
the same global batch, changing the card count can change the FP32 gradient
reduction order.

From the root of a clean checkout, preflight the recipe on CPU and stage a
unique directory. The example assumes `PY` is the absolute interpreter path.

```sh
export PYTHONPATH=python:oracle:.
"$PY" -m scripts.velocity.borel2_run --check-only --output preview \
  --ranks 4 --gpus 1 --updates 86 --seed 20261220 --preset l40s
"$PY" -m scripts.velocity.borel2_stage .work/borel2-example
rsync -a .work/borel2-example/ velocity:guanzero/borel2-example/
```

After checking availability and the approved resource budget, run the
following on the login node. The three positional arguments are the number of
processes, the absolute update limit and the original seed. This is an
example of a short single-card experiment.

```sh
cd "$HOME/guanzero/borel2-example"
sha256sum -c SHA256SUMS
sbatch -p short --job-name=b2-example --gres=gpu:l40s:1 --cpus-per-task=8 \
  --mem=90G --time=00:32:00 borel2.sh 4 86 20261220 --preset l40s --parallel-verify
```

Every allocation creates `runs/borel2-JOBID/train` and checks each device
before training. A successful segment returns 0, records `segment.json` and
verifies the node-local checkpoint digests against the shared copy. The
launcher stops the periodic writer, makes a final full copy and retries a
failed copy once unless the sync monitor has already reported persistent
failure. It publishes `verified.sha256` atomically only when both checkpoint
trees have identical paths and contents. Verification uses one reader by
default. Add `--parallel-verify` after the positional arguments of `borel2.sh`
for up to four readers within the CPU allocation. Allow six minutes for
the early stop signal, save and sync at the end of the allocation. If interrupted,
inspect the Slurm exit and the sync logs, then verify the previous files
before resubmitting. A segment may have a valid checkpoint even when its
timing window is incomplete. Never submit another writer to the same run.

For a continuation from a completed segment, replace `JOBID` below. The
monitor checks both `manifest.json` and a full training checkpoint. Keep the
same staged directory and original seed. The new allocation writes
a separate directory.

```sh
previous="$PWD/runs/borel2-JOBID"
(cd "$previous" && sha256sum -c verified.sha256) || exit 1
digest=$(awk '$2=="train/latest.pt"{print $1}' "$previous/verified.sha256")
sbatch -p short --job-name=b2-continue --gres=gpu:l40s:1 --cpus-per-task=8 \
  --mem=90G --time=00:20:00 borel2.sh 4 127 20261220 --preset l40s --parallel-verify \
  --resume "$previous/train/latest.pt" --checkpoint-sha256 "$digest"
```

Use a new staged directory for a changed revision and explicitly add
`--allow-source-change` only after reviewing the change. The engine must
still match. Resume inherits previous switches. Use a separate
`--set KEY=true` or `--set KEY=false` for each implementation change.
Only the keys in `bench.borel2_wall.RUNTIME_FLAGS` are accepted. Use
`python -m bench.borel2_wall` on the resulting training directories to
compare equal windows, with diagnostic timing off.

### Node-local staging rules

Run Python from node-local storage to avoid slow or stalled opens on network
home directories. Each job sources [gz_job_env.sh](../scripts/velocity/gz_job_env.sh)
or its compatibility wrapper. Verify the deployed kit's identity before
assuming that its behavior matches this checkout.

- The Python environment is built from the internet into `/dev/shm/$USER` (Python 3.12.14, `requirements-velocity.txt`, torch
  2.11.0+cu128, about 30 s). There is no fallback to a home-directory environment. `/dev/shm/$USER` must be owned by the job's user with
  mode 0700. New kits use `env/<key>` under the shared-memory root. The key covers the
  managed interpreter, requirements, Torch index and import guard. Source stages include the
  environment key. The legacy `gz-env-local` directory belongs to frozen kits.
- Source is unpacked under a name keyed by its hash, checked file by file against `source-identity.json`, and the engine is built there
  unless the archive ships one. A changed archive gets a new stage; a stage in use is never replaced.
- The run directory lives in `/dev/shm/$USER/runs/<run>`. The
  [Borel 2 launcher](../scripts/velocity/borel2.sh) and the frozen wrapper
  for job 27769 disable home-directory thinning (`GZ_HOME_THIN_DECISIONS=0`).
  They copy `rank-*/` logs every third periodic pass and on final sync,
  with a 120-second timeout per rsync step. Three consecutive failures or
  a failed pass beyond the age limit trigger the sync watchdog.
  Check the sync log and final verification separately. A stalled pass can
  delay the watchdog. [Older kits](archive/TRAINING_EVIDENCE.md#sync-settings-for-earlier-kits)
  used different limits and retention rules.

- Only the GPUs SLURM allocated are visible, matched by UUID. An unallocated card may look free; never use it.
- A job exits 2 if Python, torch or native libraries resolve under `/home`. `infra/node_local.py` repeats the check in every rank.

After a submit, the `.out` must show `guard ok` with a `/dev/shm` prefix, the allocated GPU UUIDs, and a sync line every few minutes.
Evidence: [staging report](reports/velocity-nfs-staging-2026-10-25.md); full earlier text:
[archive](archive/TRAINING_EVIDENCE.md#velocity-node-local-staging-october-25-2026).

## 6. Check a run

Compare the controller's job and start update against the scheduler and
submission receipt. Space out read-only checks. Never contact the cluster in
a retry loop. If live status is unavailable, record the last verified time
and evidence. Defer actions that depend on that state, especially submissions.

- Compare the [formal settings](#3-the-live-recipe) with the manifests, check
  contiguous updates on all eight ranks and look for non-finite metrics,
  allocation retries and unexpected fallbacks. Verify the checkpoint before
  treating a segment as complete.
- Check `sync … rc=0` in the job output. The copy of `.gz-sync-status` on
  shared storage reflects only the last successful sync. The failure marker
  `.gz-sync-failed` stays on the node.
- For sustained speed, divide the change in `global_decisions` by the change
  in `elapsed_seconds` between complete rank-zero records in one uninterrupted
  segment. This includes periodic saves. `global_decisions_per_sec` measures
  collection alone. Measure queueing and startup separately.
- Record the update, decision count, job ID, checkpoint SHA-256 and Toronto
  observation time. Follow [the documentation map](README.md#keeping-this-tree-usable)
  for changes to status or findings.

### Borel 1 monitoring examples

The [old poll script, baselines and stop procedure](archive/TRAINING_EVIDENCE.md#borel-1-monitoring-examples)
belong to the completed runs. Keep the Lemma STOP interlock in place.

## 7. Resume and recover

For Borel 2 inspect the [handoff records](#formal-run-handoff) first. A log
line or file digest alone cannot establish the update inside a checkpoint.
Check its saved progress, lineage, full digest and matching logs. Preserve
the failed allocation's files and receipt. Rebuild counters only through the
verified update. A non-periodic final save needs a reviewed handoff.

- **Job 26769.** Training logs extend beyond the recovered numbered save at
  u3720. Keep the later rows out of the resumed trajectory.
- **Job 27769.** The trainer reached u16824 on all ranks, but both final
  syncs timed out and Slurm reported `FAILED 4:0`. The original shared
  `runs/borel2-27769/train/latest.pt` is u16740. The verified full u16824
  is `compile-1227/train/latest.pt` under the cluster run root. In the
  operator's local `compile-1227/` directory, compare
  [the review](../.work/borel2-formal-20261221/compile-1227/review.json) with
  [the file digests](../.work/borel2-formal-20261221/compile-1227/pause/verified.sha256)
  and hash `rescue/train/latest.pt`. On December 29 this local copy matched
  the reviewed u16824 digest (`dd2e6fcb94be` prefix). The previous local path
  `pause/train/latest.pt` no longer contained a checkpoint. The one-time
  handoff already submitted [27917](#3-the-live-recipe) with a recorded
  source transition. Reconcile
  `chain/intent-27769` with the remote `chain-after-27769/job.id` before
  any recovery action. Do not repeat the submission.

### Borel 1 recovery reference

The [first-generation recovery notes](archive/TRAINING_EVIDENCE.md#borel-1-recovery-reference)
include the failed-sync cases and the older launchers' behavior if a file is missing.

### Theorem credit and recovery

The [retired rental supervisor](archive/TRAINING_EVIDENCE.md#theorem-credit-and-recovery)
used a credit deadline and separate upload receipts. A stopped process does
not establish that a rental was released. Verify the provider's record.

## 8. Checkpoints

- In a Borel 2 training segment, `train/latest.pt` is replaced atomically and
  `train/update-NNNNNN.pt` is periodic. Check the [recovery exceptions](#7-resume-and-recover)
  and the [retention journal](#borel-2-on-velocity) before selecting a file.
- Keys: `stage` (`history_ppo`), `lineage`, `init`, `teacher`, `token_schema`, `seed`, `model_config`, `model`, `critic`, `optimizer`,
  `config`, `progress`, `rng`, `population`, `run_identity`, `resume_count`, `source_changes`, `config_changes`, `schema_version`; only
  when used: `averaged_from` (older checkpoints may also carry `init_checkpoint`, `habit`, `habit_init`).
  Load a Borel checkpoint for greedy play with `eval.policies.load_policy(path)`.
- **Slim copy** for evaluation and critic diagnostics. Run `"$PY" scripts/make_slim.py FULL.pt SLIM.pt`.
  The exporter deserializes the source checkpoint once, checks the acting weights on readback and
  publishes the copy and then the receipt with hard links. Both paths must be free. Reserve
  `.actor.pt` for inference files. The `.slim.json` record lists omitted keys (`population`) under `dropped`
  and required keys with empty dictionaries (`optimizer`, `rng`) under `cleared`. Older slim copies
  remain readable for evaluation. Legacy copies that kept both states can
  still resume runs without snapshots if the usual compatibility checks pass.
  Keep the full file for resuming.
- **Inference file** for Borel evaluation and the web table. From a trusted full or slim file, run
  `"$PY" -m eval.export_actor CKPT.pt OUT.actor.pt`. Keep the suffix. The exporter reads the result back,
  checks the policy ID and refuses to replace an existing file. This keeps prediction heads and the trained
  tribute choice. It omits the critic, optimizer, population and RNG. Keep a slim copy for diagnostics that
  use the critic. A training resume requires the full file. Botzone still has its own NumPy export.
- **Averaging** creates an evaluation-only file. The trainer refuses to resume it.
  For compatible checkpoints from one lineage, run
  `"$PY" -m train.checkpoint_average --output AVG.pt A.pt B.pt`.
  Choose a new output path. Both averaging tools refuse to overwrite a file,
  use the reserved `.actor.pt` suffix or publish non-finite averaged weights.
  See [automatic selection and weighting](../eval/README.md#model-soup).

The [historical inventory](archive/TRAINING_EVIDENCE.md#earlier-checkpoint-inventory)
records old local paths and their original rules. Check file presence before
use. The protected `.work/lineage/main/` belongs to the old main line only.

## 9. Evaluate

Use [separate, approved compute](../AGENTS.md#authorization-and-live-status) for full panels.
Check existing curve results before launching a duplicate job. For Lemma and Theorem,
use [the Linux evaluator](#against-danlm-on-linux) for the DanLM curve and
[the ladder evaluator](../eval/README.md#local-ladder) for release comparisons.

**Standard curve.** Play DanLM v1 twice per deal with teams swapped. Use greedy play, the checkpoint's
tribute setting, seed `2026111001` and tribute fraction 0.5. A curve point uses the first 4,000 deals
of the 20,000-deal comparison.

### Apple silicon reference

Short compatibility check on a supported checkpoint with DanLM's compiled engine and Python 3.12.
The batched evaluator cannot run models with round summaries.

```sh
scripts/eval_danlm.sh SKETCH.pt .work/quick-check.json --deals 4
```

The script refuses to overwrite a result, runs on the Mac GPU, and resolves relative paths (`PY` and `DANLM_ROOT` included) from where you
call it. It prints a warning when the checkpoint's recorded engine differs from the engine evaluating it; every checkpoint from before
the November 29 rule change triggers it (last part of this section). The raw command it runs, and the CPU reference that past curves
used (both run here on 4 deals with identical results):

```sh
export DANLM_ROOT="$PWD/.work/external/DanLM"
"$PY" -m eval.danlm.batched_arena duplicate --checkpoint SKETCH.pt --deals 4 \
  --seed 2026111001 --tribute-fraction 0.5 --output OUT.json
"$PY" -m eval.danlm.arena duplicate --checkpoint SKETCH.pt --deals 4 \
  --seed 2026111001 --tribute-fraction 0.5 --workers 1 --output REFERENCE.json
```

`--output` is required, and an existing file is overwritten by these raw commands. Always pass `--seed`: the arenas' default seed is a
different deal set. Neither raw command prints the engine warning. Runtimes: CPU with 12 workers, 4–6 minutes for 4,000 deals of the new
recipe; for 20,000, 25 minutes (large) and 18 (old main). Batched was faster on the same 1,024 deals (92 s against 109 s large; 54 against
91 old main; `--workers 4 --slots 128`), and gave the same score on every one of 20,000 deals of u234993. Use an actor or slim file
because every worker loads it. Use immutable input files. The evaluator rejects changes to their file metadata during a run.

### The same evaluation on GitHub

Start additional manual workflows only when authorized. The existing automatic curve runs independently.

The `danlm-eval` workflow (`.github/workflows/danlm-eval.yml`) runs the batched evaluator on a GitHub-hosted Apple-silicon Mac, so the
owner's machine is not needed. It is started by hand, downloads DanLM at its pinned commit and the model from the public `models`
release, and uploads the result JSON as the run's artifact:

```sh
gh release upload models CKPT.slim.pt                                   # once per model; the file becomes public
gh workflow run danlm-eval -f model=CKPT.slim.pt -f deals=4000 [-f sha256=...]
gh run download RUN_ID --dir .work/<kit>/                               # the result JSON
```

The runner is an "Apple M1 (Virtual)" with 3 cores and 7 GB (December 3, 2026). Keep `device=cpu`: the virtual GPU is reported as
available, but 200 deals had not finished after 9 minutes there against 67 seconds on CPU. On CPU the runner gave the same reward and
decision count as the Mac GPU on every leg of the first 200 deals of u16740; the whole job took 3 minutes. The full 4,000 deals took 24 minutes (25 for the job)
and gave the Mac's score and interval exactly, −0.055875 [−0.091, −0.018]; one leg of one deal (818) took a different path to the same
reward, the kind of near-tie difference the tie tolerance exists for.
Check a model file for paths and account names before uploading it; a slim copy of the November 30 run had none.

The `style-probe` workflow does the same for `eval.danlm.style_arena` (steered copies of a checkpoint, every move logged): it splits
the arms over up to five such machines. A Linux job summarizes the saved move logs without downloading either player.

```sh
gh workflow run style-probe -f arms='base s03:0.5 s04:0.5' -f deals=200 -f machines=3
```

### Against DanLM on Linux

`eval.danlm.pure` runs DanLM v1's weight file with our own code (network, token stream, legal plays, tribute decisions), so the
opponent needs no DanLM binaries. `eval.danlm.pure_arena` plays the standard deals against it with **our engine as referee** and writes
the standard report. It needs only `gd`, numpy, torch and the weight file (`DANLM_V1_WEIGHTS`, or a DanLM checkout at `DANLM_ROOT`):

```sh
"$PY" -m eval.danlm.pure_arena duplicate --checkpoint CKPT.pt --deals 4000 --workers 4 --output OUT.json
"$PY" -m eval.danlm.pure_arena merge shard-*.json --expected-deals 4000 --output OUT.json
"$PY" -m eval.danlm.pure_arena compare LOCKSTEP.json OUT.json           # legs that differ between two reports
gh workflow run danlm-eval-linux -f model=CKPT.slim.pt -f deals=4000 -f machines=4
```

The merge checks each shard against its slice of the seed's ordered deals, including both legs and the
reported score. Pass the planned total with `--expected-deals` to catch a missing final shard. All shards
must agree on their inputs, engine, referee and source. Use `compare` to diagnose referee differences.

On `main`, the two manual Linux workflows build the rules extension once per evaluation.
The play and merge jobs load the plan job's `eval-engine-linux` artifact for Python 3.12.
The dedicated Borel 2 dispatch branch also shares a single build across its 20 play jobs.
The merge job needs NumPy and the extension to regenerate and check deals. Only play jobs install PyTorch and load players.

The `danlm-eval-linux` workflow splits the deals over GitHub-hosted Linux runners (4 cores each) and merges the shards. Every play job
first replays recorded decisions of the compiled agent (`tests/test_danlm_pure.py`). Measured December 3, 2026
([report](reports/danlm-on-linux-2026-12-03.md)): on a Mac the rebuilt player chose the compiled agent's play at 50,579 of 50,579
decisions over 600 rounds; on u16740's 4,000 standard deals the Linux run gave −0.055875 [−0.091, −0.018], and no leg of the 8,000
differed in reward from the lockstep evaluation or from the same arena on the Mac. Four runners took 19.5 minutes from start to
result (8–10.5 minutes of play each; about 1.1 s per round per runner core against 0.26 s on the Mac).
Both workflows take up to 20 runners, GitHub's concurrent-job limit for this account (other workflows queue meanwhile).
The historical `danlm-eval-bplus-auto` workflow is manual only in this tree.
Use the model's prefix and update for a Borel 1 replay. The push publisher and
rental watchdog are retired. The [final results](reports/borel1-round-and-match-2026-12-22.md)
and revision `62ea0a3` preserve the old procedure. For Borel 2 use the
[formal handoff](#formal-run-handoff). Models with round summaries need
`pure_arena` for these Linux runs.
The Mac lockstep evaluation above stays the reference when the two disagree.
Check the actual rules used for historical evaluations. House and Botzone now
allow a lone wild card to declare another ordinary rank. The OGD profile
restricts it to the level rank. `pure_verify.py` (the decision-for-decision
check) runs only on a Mac.

### Head to head, and pairing

```sh
"$PY" -m eval.lineage_eval --candidate NEW.pt --baseline OLD.pt --deals 2000 --device cpu --output OUT.json
"$PY" -m eval.paired A.json B.json --output A-minus-B.json
```

`lineage_eval` plays two checkpoints in one engine (default seed 2026100301). For a Botzone
candidate, use the [local ladder](../eval/README.md#local-ladder) to hold the other three seats
fixed. `eval.paired` compares two reports of the same kind. It reports net levels per round
and, for ladder reports, the difference in points per two-round pair.
Pass `--also A2.json B2.json` for each additional fixed lineup. It scores each lineup
separately, then averages at the same pair index. The fresh-deal and same-hand protocols
cannot be paired.

Match the deal count, seed, ordered deal hash, rules and opposing policies. For DanLM reports
using the house referee, two missing engine digests require identical evaluator source digests.
Rerun incompatible reports under the same protocol.

For a full-match check, add `--match-pairs N` to `lineage_eval` (default 0). This adds two matches per
seed from `seed` to `seed + N - 1`. Each starts at level 2 and carries public history through round
boundaries. The teams exchange seats on the second play of each seed. `full_matches` stores raw results
and a win-rate interval resampling whole pairs, omitted for one pair. `eval.paired` still compares only
the independent-round results. Full matches alone do not isolate the contribution of history.

### Search

Pass a policy spec to the scalar arena: `--checkpoint search@time_ms=200:CKPT.pt` (keys are `eval.search.SearchConfig` fields: numbers,
`true`/`false`, or strings such as `sampler=belief`; a decimal point means float, otherwise int, and float fields also take `1e2`). The
batched arena refuses it. `eval.search` compares a checkpoint with and without search against itself. Both started here on one deal.
Wall-clock budgets make results depend on machine load. Past gain against DanLM, old main line: about +0.3 levels on the early
checkpoints, shrinking to +0.083 [−0.006, +0.173] at m7 (4.8B decisions, October 12), which cannot be told from zero
([summary](reports/strength-summary-2026-10-04.md)); not measured on newer lines.

### Statistics rules

- The deal is the unit: its score averages both legs, and intervals resample whole deals.
- Call a difference only from a paired interval on the same deals that excludes zero. Otherwise say "cannot distinguish", and compare
  the expected change with the error before calling a curve flat or rising.
- Report excluded deals with reasons and the worst-case bound. Net levels and win rate are separate numbers. Loss, entropy and
  prediction accuracy are not strength.
- A final claim needs fresh deals and a checkpoint chosen beforehand. Old MLPs and DanLM never train or teach a model.

### The November 29 rule change

Commit `20d516c` made wild cards declarable low when played alone or as a pair, made the default action set full, and made anti-tribute
red jokers visible. Checkpoints trained before it were measured under the earlier legal-play rules. Evaluating them today gives them
plays they never trained on, so new numbers do not compare with old ones. **No evaluator flag restores the earlier rules.** The arenas
have only `--wild-usage all|minimal`, which restores one of three old action reductions (`suit_dedup` and `prune_dominated_readings`
have no flag) and not the rule `pure_wild_declarations`; `lineage_eval` has neither. Those fields can be set from Python, but no command
does so; the red-joker observation has no switch at all. Reproducing an old number means building and running the older commit in a
separate directory, as `.work/game-reading-2026-11-29/src-0fe5b3d` did. The launch record's 300M plan (each model under its own rules)
therefore still needs that setup or new code. Background: [play-support review](reports/play-support-review-2026-11-29.md).

## 10. Other

- **Botzone.** `eval.botzone.export` and the NumPy player both call `validate_architecture` (`eval/botzone/numpy_actor.py`). Since Dec 4, 2026
  the NumPy player implements the Sketch decoder actor (private trunk and decoder, masked observation, leaky units, hidden
  norms, afterstate and context inputs) as well as the old single-reader one; checked against torch on u25792 (120 decisions, all argmaxes
  equal, largest logit difference 4.6e-5). Since Dec 8, 2026 it also implements the Lemma/Theorem additions (router with
  independent rounds, rank frontend and candidate rank readout, round summaries; search is refused for summary actors); checked
  against torch on Lemma u7688 and Theorem u5828 (1,000 decisions each, all argmaxes equal). Export with
  `python -m eval.botzone.export CHECKPOINT OUT.npz` and package with
  `python -m eval.botzone.pack --single-file`. The earlier Theorem u36456 played with full FP32
  precision. The NumPy player also runs the Borel 2 grid and seat reviews.
  Build the weights and player together. Before any submission, compare locally
  with `python -m eval.botzone.judge --weights OUT.npz --reference CHECKPOINT --games 60`.
  Check the agreement counts, illegal responses and fallback notes. See
  [action-set-and-botzone](topics/action-set-and-botzone.md).
- **Play server.** [play/README.md](../play/README.md). Normal play defaults to `0.0.0.0` and a local Sketch u36000 file.
  Pass `--host 127.0.0.1` for local play and `--checkpoint` to select a downloaded model.
- **Profiling.** `--profile-collection` and `--profile-learn` (also settable with `--resume-set`) log phase times;
  `GUANZERO_CPROFILE_DIR=DIR` writes one Python profile per rank. Never quote throughput from a profiled run. `bench.history_arms`
  compares resume-settable options inside one run. All `bench/` tools and their commands: [bench/README.md](../bench/README.md).
- **Changing the model.** Follow the [checklist in
  train/README.md](../train/README.md#checklist-adding-a-model-input-or-changing-the-actor): no private information in public inputs or
  caches, and every legal play stays selectable.
- **Older checkpoints.** For pre-Borel MLP evaluators see [historical evaluations](../eval/README.md#historical-evaluations).

### Borel 2 live figure

The Borel 2 publisher reads only the formal trajectory. Sum the global
learning samples once per completed update, including the verified prefix
before a restart. The decision count is 65,536 per update. Checkpoints
must come from that lineage. Exclude performance probes and validation
forks. The timestamp is the Toronto observation time of the displayed data.

Use the Linux curve protocol above on separate CPUs. Start at the latest
available checkpoint at or above update 1,400. When idle, take the newest
checkpoint at least 10% beyond the last scored update. Use one evaluation
at a time. Verify the slim copy with scripts/make_slim.py. Merge all
4,000 deals with pure_arena merge --expected-deals 4000 before accepting
a point with scripts.borel2_live.point. Incomplete panels stay private.

The Borel 2 coordinator dispatches `danlm-eval-linux` on the dedicated
`eval/borel2-actions` branch at a verified revision. Each of 20 Linux
runners plays 200 deals. Only the encrypted slim copy goes to an unpublished
draft. A temporary Actions secret supplies the download link and key.
After collection, or on failure, the coordinator removes the secret and
draft. Check the request receipt for cleanup before recovering a failed
transfer. Never publish the draft or upload a training checkpoint.
The play jobs return only JSON shards as two-day artifacts. The separate build job publishes
the rules extension without accessing the model. The coordinator
verifies model identity, offsets, and the fixed deal set before updating
the curve. If dispatch or validation fails, it runs the existing six-worker
CPU evaluation in eight local shards. Never mix local and hosted shards.

Run scripts/borel2_live.py with the public JSON and an existing output
directory. The JSON contains time (Unix seconds), update, samples, saved
(latest checkpoint update), optional evaluating (update being scored),
and evals (ordered arrays of update, score, low and high). Only the four
training SVGs go to the live branch via fast-forward commits. The old
Borel 1 publisher targets the same files and should remain stopped.
