# Training and evaluation: operator guide

How to set up, launch, watch, resume and evaluate the history-Transformer self-play trainer. Rules of the
research are in [DESIGN.md](DESIGN.md); older sections of this guide are kept in
[TRAINING_EVIDENCE.md](archive/TRAINING_EVIDENCE.md#moved-from-trainingmd-on-2026-11-29).

Commands run from the repository root. `.work/` (kits, checkpoints, Python environment) is ignored by git and exists only on the
development machine. "(cluster only, not run here)" marks a command this rewrite did not run.

## 0. Today

- **Borel 2** began formal self-play from random weights on December 21, 2026.
  Start with [the live recipe](#3-the-live-recipe), [Velocity operations](#borel-2-on-velocity),
  [handoff checks](#formal-run-handoff) and [the evaluation schedule](#borel-2-live-figure). The earlier Colab rehearsal and
  the two precision probes supplied no training state.
- **Borel 1 Lemma** (43.3M parameters, `scale-bplus-2026-12-07`) finished at `u68722` on
  December 19 on two L40S GPUs. Its [launch record](reports/bplus-run-2026-12-07.md)
  describes the starting configuration on Velocity.
- **Borel 1 Theorem** (92.2M parameters, `scale-c-2026-12-07`) finished at `u68722` on
  December 17 on two RTX PRO 6000 Blackwell GPUs. That final checkpoint plays on [Botzone](topics/action-set-and-botzone.md) as confirmed on December 22. See section 7 for the backup procedure.
  Sections 3 and 6–7 document the first generation's settings and operations.
- Both runs resumed on December 12, 2026 with the same optimizer and rollout changes, engine `83392eeff526` and source
  `3b83aea95caf`. See section 3 for the effective settings and [the speed topic](topics/speed.md) for measurements.
  The release was built on each run's compatible engine. A current working-tree archive can have a different digest.
- The completed **Borel 1 Sketch** (6.9M) reached `u36000` in `full-actions-greedy-fresh-2026-11-30`
  ([launch](reports/greedy-fresh-run-2026-11-30.md), [evaluation](reports/greedy-fresh-u33728-2026-12-05.md)).
- Use [STATUS.md](STATUS.md) for the latest dated observations. Check the scheduler and logs before intervening.

### Borel 3 reference and GPU checks

December 25, 2026. The [reference model](../train/README.md#borel-3-reference)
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
  odd slot. Keep the other slots uniform. Screen a random pool of up to four
  positions per reserved slot in total, comparing greedy depths 1 and 4
  before continuation. Fill missing pairs with ordinary policy draws.
  Both lines then use the same `--branch-depth`. Neither choice is a teacher.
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
The [32-table learner check](topics/speed.md#borel-3-的学习阶段提速) adds
`--fast-learner` to the larger preset. For bounded timing without any
checkpoint output use the following command on a single CUDA device.

```sh
"$PY" -m bench.borel3_speed --output fresh.jsonl --tables 32 --updates 4 --arms fast64 learner --verify
```

The [earlier check](topics/speed.md#borel-3-的-t4-短测) covered the 59-position
model without the count head. TF32, sustained throughput, GPU checkpoint
resume, Botzone timing and playing strength remain untested for Borel 3.

## 1. Environment and local checks

The Python that exists on this machine is `.work/external/danlm-venv` (Python 3.12.12, torch 2.14.0). There is no `.venv`, and `python`
is not on `PATH`. Use:

```sh
export PY="$PWD/.work/external/danlm-venv/bin/python" PYTHONPATH=python:oracle:.
```

It lives in ignored `.work/`, so it can be lost. To recreate it (not run here): make a Python 3.12 virtual environment (DanLM's engine
ships only as CPython 3.12 macOS ARM64 binaries), install `torch>=2.9,<3`, then `requirements-dev.txt` and `requirements-train.txt`.
`onnxruntime` and `pillow` are also installed there; `eval/v1t` needs `onnxruntime`.

```sh
./scripts/check.sh          # routine local check, including the build
./scripts/check.sh --full   # full suite when needed
```

Without `-DPython_EXECUTABLE`, a fresh configure picks the system's newest Python (Homebrew 3.14 here) and builds an extension the 3.12
environment cannot import. `scripts/check.sh` passes the flag. It uses `$PY` if set, otherwise an active environment, `.venv`, or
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
**CUDA and Triton require separate GPU tests** (section 5).
Local tests and
smoke runs of a few updates are fine. Long local training requires explicit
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
the rollout length. The formal recipe below has not changed.

In the revised trainer a positive-update restart uses separate fields for
update and rank in the deal seed, including rank zero and a single worker.
The same restart remains reproducible but deals differ from the earlier code.
Fresh starts retain their seeds. For old checkpoints the participation totals
begin at `global_snapshot_counts_since_update`. Use the global step counters
for historical opponents, never the sum of per-rank cumulative counts across
restarts. The source transition checks still apply.

## 3. The live recipe

Borel 2 uses the [grid and teaching configuration](../train/README.md#borel-2-reference-training)
with four rounds of candidate comparison at width 384, two PPO epochs and
65,536 decisions per update (8 processes × 128 environments × 64 decisions).
The formal run uses seed `2026122193`. It resumed from the full u13 checkpoint
with `--preset l40s-tf32`. Keep that preset for continuations. See the
[precision comparison](topics/speed.md) and [launcher instructions](#borel-2-on-velocity).

### Borel 1 reference configurations

The rest of this section records the completed runs and shared trainer options.

### What differs between the two runs

Read the saved `config` with `HistoryPPOConfig.from_payload` before reproducing a run.
On December 13, Lemma u33232 and Theorem u36456 round-tripped all 96 fields.
Of these, 86 had the same value. The 10 differences are below.

| Setting | Lemma | Theorem |
|---|---|---|
| Public history width × layers | 128 × 4 | 256 × 6 |
| Private rank encoder width × layers | 192 × 4 | 256 × 6 |
| Candidate router width × rounds | 384 × 4 | 512 × 6 |
| Action width / critic width | 256 / 1536 | 384 / 2048 |
| Seed | 2026120701 | 2026120702 |
| Trim unused CUDA allocations between phases | auto (on with merged snapshots) | on since u31744 |

Both use round summaries, the full legal action set and fixed tribute rules.
The seed differs too. A difference in play cannot be attributed to size alone.

- **Active.** The [module map](../train/README.md#files) marks the production paths.
  The December 7 command below is the original launch. Read the continuation settings before using it.
- **Optional.** Learned tribute, explicit candidate context, factored scorer input, learner CUDA graphs
  and profiling are off in both checkpoints.
- **Retired.** [`history_config.py`](../train/history_config.py) names 27 obsolete keys in
  `RETIRED_SWITCHES`, `RETIRED_SETTINGS` and `RETIRED_OPTIONS`. The reader ignores inactive settings
  and rejects unsupported behavior. The old launch flag `--obs-mask-warmup-updates` accepts only zero.

Check `RESUME_OVERRIDES` in that same module for the 48 supported override keys. That list
describes what the loader accepts. Use only the approved settings for an actual continuation.

### Original Lemma launch on December 7

This command records the first slice of Lemma (job 23881). The launch kit is
`.work/velocity-bplus-2026-12-07/`. Use the continuation settings below to read the December 12 configuration.
`$SEG` denotes the segment directory `<run dir>/segments/lr-main`.

```sh
"$PY" -m train.history_ddp --world-size 8 --spread-gpus --ddp-global-minibatch --device cuda \
  --output "$SEG" --updates 100000000 --seed 2026120701 --width 128 --layers 4 --heads 8 --max-rounds 16 \
  --response-mode auxiliary --response-coef 0.1 --aux-heads next,belief,outcome,lead --aux-coef 0.1 --aux-warmup-updates 0 \
  --private-decoder-layers 3 --private-query-slots 4 --round-summary-tokens 4 --round-summary-layers 2 \
  --private-obs-mode full --obs-mask-warmup-updates 0 \
  --private-hidden 1024 --private-layers 3 --trunk-hidden 2048 \
  --private-rank-layers 4 --private-rank-width 192 --private-rank-heads 8 --candidate-rank-readout \
  --action-width 256 --fusion-width 1024 --critic-width 1536 --critic-layers 4 --negative-slope 0.01 --hidden-norm \
  --candidate-afterstate --critic-seat-identity \
  --candidate-router-rounds 4 --candidate-router-width 384 --candidate-router-heads 8 --candidate-router-slots 8 \
  --candidate-router-triton --learner-chosen-response \
  --num-envs 128 --steps-per-update 64 --minibatch-matches 8 --microbatch-matches 4 --num-threads 2 --torch-threads 1 \
  --lr 0.00015 --critic-lr 0.0003 --entropy 0.03 --clip 0.2 --value-coef 1.0 --epochs 2 \
  --gamma 1.0 --gae-lambda 0.95 --grad-clip 10.0 --checkpoint-updates 124 \
  --snapshot-updates 2 --population-recent 4 --snapshot-probability 0.5 --snapshot-greedy \
  --population-archive-every 32 --population-archive-size 16 --population-archive-share 0.5 \
  --population-archive-filter nearest_pair --population-archive-min-tv 0.05 --population-archive-max-age-updates 40000 \
  --population-behavior-probe-rows 128 --population-behavior-probe-seed 20261120 \
  --causal-sdpa --rollout-kv-cache --rollout-paged-cache --rollout-page-span \
  --rollout-batched-attention --rollout-wide-projection \
  --batch-snapshot-policies --batch-snapshot-encoder --learner-batched-attention --learner-length-groups 2 \
  --rollout-triton-paged-attention --rollout-decoder-kv-cache --rollout-compact-snapshot-kv \
  --rollout-snapshot-decoder-kv-cache --tf32 --ddp-backend ipc
```

The launcher fixes the layout at two GPUs and eight processes. The original `--microbatch-matches 4`
split eight matches into two passes. On December 9 the owner changed the archive age limit to
`--resume-set population_archive_max_age_updates=4000` on Lemma after job 23919 and on Theorem
from u7692. The previous limit of 40,000 had left 15 snapshots from the first 2,700 updates
in the archive ([measurement](topics/history-use.md)). The job unsets `NVIDIA_TF32_OVERRIDE` and exports
`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Relative to job 23860, the December 7 launch made these changes. the 15-rank frontend and candidate rank readout are on; private hidden 1024 instead of
512, trunk 2048 instead of 1024, action width 256 instead of 128, router width 384 instead of 256, critic `1536 × 4` instead of
`1024 × 3`; `--microbatch-matches 4`; seed 2026120701 instead of 2026120601. Compared with the November 30 run that produced u36000:
`--private-obs-mode full` instead of `card_counter_tribute`; the candidate router replaces `--candidate-context` and
`--factor-scorer-input`. Round summaries, the rank frontend, the snapshot decoder cache, TF32 and `ipc` are new.
The December 7 launch omitted learner prefill and used an open-ended update budget.

| Group | In plain words | Evidence |
|---|---|---|
| `--world-size` … `--ddp-global-minibatch` | 8 processes over 2 GPUs. `--num-envs`, `--num-threads`, `--minibatch-matches` are **per process**. One update is 8 × 128 × 64 = 65,536 decisions | [actor ranks](reports/history-actor-ranks-2026-09-28.md) |
| `--width` … `--max-rounds` | The public-history reader: full match history, no window | [DESIGN](DESIGN.md) |
| `--response-*` | Training-only prediction of the next opponent's response | [results](reports/history-response-results-2026-09-27.md) |
| `--aux-*` | Training-only predictions: next event, hidden cards, round result; `lead` (who leads the next trick) on resume. `lead` has no separate strength evidence | [aux heads](reports/aux-heads-2026-10-02.md), [lead](reports/from-scratch-run-2026-11-27.md) |
| `--private-decoder-*`, `--private-query-slots` | Three attention layers with four queries read the history for the acting seat | [decoder](reports/sequence-decoder-nearest-pair-2026-11-17.md) |
| `--round-summary-*` | The current round as raw events, every finished round as 4 per-seat summaries (section below) | [plan](reports/route-a-round-summary-plan-2026-12-06.md), [launch](reports/routea-run-2026-12-06.md) |
| `--private-rank-*`, `--candidate-rank-readout` | The 15-rank frontend that reads the hand by rank, and each candidate's rank tokens fed to the router (section below) | [plan](reports/rank-field-frontend-plan-2026-12-06.md), [launch](reports/bplus-run-2026-12-07.md) |
| `--private-obs-mode` | `full`: the actor sees the precomputed play summaries too (the November 30 run hid most of them with `card_counter_tribute`). The critic always sees everything | [unmasked comparison](reports/greedy-fresh-u33728-2026-12-05.md), [masking](reports/sequence-decoder-nearest-pair-2026-11-17.md) |
| `--private-hidden` … `--critic-layers` | Wider decision network and critic | [plan and gate](reports/large-decision-trunk-plan-2026-11-18.md) |
| `--negative-slope` … `--critic-seat-identity` | Dead-unit fix; the scorer sees the hand each play leaves; the critic knows which seats are old snapshots |
| `--candidate-router-*`, `--learner-chosen-response` | In Lemma the candidates exchange information with 8 shared slots for 4 rounds (separate weights per round, width 384). The two attentions use Triton. The response head runs on the chosen play only | [plan](reports/loop-transformer-plan-2026-12-04.md), [speed](topics/speed.md), [run](reports/bplus-run-2026-12-07.md) |
| `--num-envs` … `--checkpoint-updates` | PPO settings and save interval | [run](reports/from-scratch-run-2026-11-27.md) |
| `--snapshot-*`, `--population-*` | Other seats are often past versions of this same run: 4 recent ones plus an archive of 16 chosen to differ | [archive](reports/sequence-decoder-nearest-pair-2026-11-17.md) |
| `--snapshot-greedy` | Past-version seats play their highest-scored candidate, as in evaluation, instead of sampling (sampling measured 0.33 to 0.37 levels weaker). Seats held by the current model still sample: their plays are the training data. On average 1.5 of a table's 4 seats are past versions | [launch record](reports/greedy-fresh-run-2026-11-30.md), [gap checks](reports/gap-diagnostics-2026-11-27.md) |
| `--causal-sdpa` … `--ddp-backend ipc` | Speed only; the same function up to FP32 summation order, except `--tf32` (TF32 matrix products, checked on a trained checkpoint, section 4) | [topics/speed.md](topics/speed.md) |

The Lemma configuration above has **33,068,451** actor parameters and **10,195,969** critic parameters.
The action set contains every distinguishable legal play (`full_face_multisets_v2`,
[details](topics/action-set-and-botzone.md)). The November 30 run's actor had 6,879,339 and its critic 1,562,113.

### Continuation settings from December 12

The launchers resume the existing full `latest.pt` with `--allow-source-change`. Both retain FP32 storage,
the existing TF32 policy, two learning epochs, the same eight matches per optimizer step per worker, all legal
actions and a save every 124 updates. Both keep the original eight-worker IPC backend with two NCCL leaders.
Leave NCCL transport selection at its default. The following are arguments to the existing launchers.

```bash
export GUANZERO_PINNED_UPLOAD=1
resume_speed=(
  --resume-set population_archive_max_age_updates=4000
  --resume-set microbatch_matches=8
  --resume-set microbatch_candidates=22000
  --resume-set balance_candidates=true
  --resume-set rollout_joint_learner=true
  --resume-set rollout_grouped_router=true
  --resume-set rollout_prefill_learner_cache=true
  --resume-set learner_cuda_graphs=false
  --resume-set fused_adam=true
)
# Theorem u31744 onward, matching the u36456 checkpoint.
theorem_speed=("${resume_speed[@]}" --resume-set rollout_trim_cuda_cache=true)
```

The original December 12 Theorem release set `rollout_trim_cuda_cache=false` on a 96 GB host.
Its u36456 checkpoint records a change back to `true` at u31744 in `config_changes`.
Keep the full checkpoint's value on resume. Verify free memory and allocation retries
under load before changing memory settings on another host.

The exact releases on the operator machine are in
`.work/speed-2026-12-11/deploy/fresh/lemma/` and
`.work/speed-2026-12-11/deploy/fresh/theorem/`. The remote release
directory is `rollout-3b83aea95caf` under the existing run root. It retains the prior launcher in
`backup/`. The original December 7 kit on the operator machine remains a historical copy.
The December 12 Velocity script selected `gz-speed-3b83aea95caf.tar.gz` on each slice. The CloudRift supervisor
loads `speed-3b83aea95caf/` and checks the source and engine before starting the trainer.
On December 12, the earlier fused build `9c77ebebf72c` did not always refresh the learner's inference
weights. Its Lemma updates 21222–21417 and Theorem updates 26893–28019 are excluded. The clean restarts
used u21221 and u26892. In the overlapping ranges check the source in the checkpoint's run identity
against `3b83aea95caf` before evaluation or recovery. Update numbers and file names alone can coincide.
The first runs and their logs remain separate under `backup/affected` in the new release directory.
Use the W&B runs with the `-refresh` suffix for the valid continuation.

Git tag `training/2026-12-12-3b83aea95caf` preserves the 131 files shared by both
deployments and the original `source-identity.json`. It has its own history and
excludes checkpoints, launchers and machine settings. Extract it into an empty
directory and verify it from the repository root before using it for recovery.

```sh
src=$(mktemp -d)
git archive training/2026-12-12-3b83aea95caf | tar -xf - -C "$src"
python3 - "$src" <<'VERIFY'
from pathlib import Path
import sys
from infra.history_artifacts import engine_digest, source_identity

root = Path(sys.argv[1])
assert source_identity(root)["source_sha256"] == "3b83aea95caf9355069a0bffeda86b8bfb4f8ed46d200315e763f13a4a37db71"
assert engine_digest(root) == "83392eeff52695c113d32e1633f4219d12e49473b43c5d6a6401e90f4b6ae7a6"
VERIFY
```

Git archives use different packaging. For a launcher that verifies the compressed
file, keep the original tarball (SHA-256
`26010ff53c563fd87125f09d458e5b5f092bc7d9833f954653f075967eb5a361`).

For an emergency smaller pass, the two launchers accept `GZ_MICROBATCH_OVERRIDE=4` and disable match
exchanges with that setting. Theorem also restores the per-phase cache trim. Check the cause of any out-of-memory error first. Never discard legal plays
to meet the candidate target.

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
  It needs `--batch-snapshot-policies`,
  `--candidate-router-triton`, `--tf32` and an NVIDIA GPU with compute capability
  8.0 or higher. The resume key is `rollout_grouped_router`. This setting is
  independent of `rollout_joint_learner`.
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
[measured results](topics/speed.md) before applying the settings to a long run.

### What a resume may change

`--resume CKPT` **ignores the recipe flags on its command line**: settings come from the checkpoint's saved `config`. Only `--updates`
(an absolute target), `--resume-set KEY=VALUE`, and the launch arguments that are not saved (`--output`, `--device`, `--world-size`,
`--spread-gpus`) take effect. Changes are recorded in `config_changes`.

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
([design](reports/route-a-round-summary-plan-2026-12-06.md), [code map](../train/README.md#round-summaries)). It is an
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
  [December 22 comparison](topics/speed.md#borel-2-的-cpu-核数和排队时间), that difference
  was 12–15 minutes per 800 updates. Prefer the faster layout when GPU time
  is scarce. Consider 16 CPUs for a future CPU-constrained window if the queue
  advantage exceeds the measured cost for that workload. Recheck throughput after
  recipe changes. Preserve existing queue positions and approved continuation settings.
- **Earlier Lemma configuration.**
  The Lemma launcher requests 32 CPUs, 160 GB of host RAM and a 24-hour slice. It checks
  both GPUs and the MPS service, then starts eight processes. MPS lets several processes use
  one card concurrently. After a normal deadline it queues another two-GPU slice.
  Older runs used the 1/2/3-GPU layouts in `scripts/velocity/dynamic_gpu.py`. Those layouts
  and their [queue limits](reports/from-scratch-run-2026-11-27.md) are historical context.
  The December 12 launcher keeps the tested layout fixed.
- Theorem used a prepaid two-GPU CloudRift instance. The December 11–12 temporary
  speed rentals were released. Further rentals require [explicit authorization](../AGENTS.md#authorization-and-live-status).
  Keep recovery within the approved resources, budget and end time.

- Choosing hardware: measure the real workload with long histories, snapshots and the intended process count; parameter counts and GPU
  model names predict little. CPU speed decides collection speed (the same GPU with a faster CPU was 1.61 times faster overall). Compare
  alternating warm runs on one host. Precision policy (updated December 5, 2026): **TF32 is permitted** once implemented as an explicit
  checkpoint-recorded flag and verified on a trained `router4` checkpoint (jobs 23810 and 23854 ran pure FP32; jobs 23860 and 23881 run `--tf32`); BF16/FP8 remain off.
  Measurements and settled decisions are in [topics/speed.md](topics/speed.md) and
  [speed-diag-router4-2026-12-05](reports/speed-diag-router4-2026-12-05.md).
- `--tf32` (implemented December 6, 2026; default off, resume key `tf32`) sets `torch.backends.cuda.matmul.allow_tf32`,
  `torch.backends.cudnn.allow_tf32` and `torch.set_float32_matmul_precision("high")`; off sets them to IEEE (`"highest"`). The
  Triton attention kernels keep `input_precision="ieee"` either way. The opt-in grouped
  linear projections round both inputs to TF32 and accumulate in FP32.
  The flag and `NVIDIA_TF32_OVERRIDE` must agree. Using `--tf32` with
  `NVIDIA_TF32_OVERRIDE=0`, or the flag off with the variable set to anything but `0`, refuses to start; a job that turns on
  `--tf32` must drop `NVIDIA_TF32_OVERRIDE=0` from its environment. Data-parallel ranks must all report the same precision.
  The effective precision is printed at start, stored as `float32_precision` in `manifest.json` and the checkpoint, and logged per
  update. It passed its gate on a trained `router4` checkpoint on December 6, 2026 (0 non-tie first-choice flips; the
  one-off checker `bench/tf32_check.py` was removed on December 9, 2026, see [speed](topics/speed.md)).
- `--rollout-snapshot-decoder-kv-cache` (implemented December 6, 2026; default off, resume key) stores the private decoder's
  projected key/value in the snapshot seats' paged pool, as `--rollout-decoder-kv-cache` does for the learner. Requires
  `--rollout-paged-cache` and a private decoder; same function up to FP32 summation order; opponent sampling and population
  rotation are unchanged. Memory: a pool page costs `(2 × (layers + decoder_layers) + 1) × width × 4` bytes per token instead of
  `(2 × layers + 1) × width × 4`; for the router4 recipe (width 128, 4 layers, 3 decoder layers) 7,680 instead of 4,608 bytes,
  +67% on the snapshot pool only. Estimated at about 130,000 resident snapshot tokens per process, that is roughly +0.4 GB per
  process (+1.6 GB per card at 4 processes); read the real figure from the collection cache metrics (`pool_reserved_bytes`)
  before turning it on in a 1-GPU layout.

## 5. Package and launch

Use one kit directory per run under `.work/`. Leave the launched kit intact and
make a named copy for changes. Submit or recover an authorized run within
[its approved scope](../AGENTS.md#authorization-and-live-status). Reach the
cluster through the kit's `vssh.sh` wrapper (`ssh 'command'`, `put FILES REMOTE_DIR`,
`get REMOTE LOCAL`), which reuses one connection.

| Kit file | Role |
|---|---|
| `train-auto.sbatch` | The job: staging, GPU health check, gate tests, launch, resume, resubmission |
| `smoke.sbatch` | One GPU, four processes, 60 updates. Not in the December 7 Lemma kit, which was checked on Modal instead. Its tail is the production tail: on a deadline stop it would submit `train-auto.sbatch` with target 60. Remove that block before reuse |
| `mps-step.sh` | Starts and probes the job-private MPS daemon; any failure trains without MPS |
| `poll.sh`, `vssh.sh`; `source.txt`, `SHA256SUMS`, `submit.txt` | Read-only look at the run, ssh wrapper; hashes and the scheduler's reply |

1. **Commit.** Package committed code only.
2. **Source archive with its receipt.** The trainer refuses a tree that has neither `.git` nor `source-identity.json`. No script in the
   repository does this (`infra.history_artifacts.pack_source` leaves out docs and test fixtures). These steps reproduce a clean revision's
   `source_sha256`. For the December 12 runs use the matching compatibility archive in section 3.

   ```sh
   NAME=gz-my-run REV=$(git rev-parse HEAD) STAGE=$(mktemp -d)
   export REV; git archive "$REV" | tar -x -C "$STAGE"
   "$PY" - "$STAGE" <<'PYEOF'
   import hashlib, json, os, sys; from pathlib import Path
   from infra.history_artifacts import sha256, source_files
   root = Path(sys.argv[1])
   files = {str(p.relative_to(root)): sha256(p) for p in source_files(root)}
   digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
   (root / "source-identity.json").write_text(json.dumps(dict(
       revision=os.environ["REV"], dirty=False, source_sha256=digest,
       dirty_source_sha256=None, files=files), indent=2) + "\n")
   print("source_sha256", digest)
   PYEOF
   COPYFILE_DISABLE=1 tar -czf "$NAME.tar.gz" -C "$STAGE" . && shasum -a 256 "$NAME.tar.gz"
   ```

3. **Kit.** Copy the newest kit, then change the run name, job name, kit directory, source archive name and arguments everywhere they
   appear (guard, `squeue` check, successor `sbatch`, `poll.sh`). `diff` against the old script, `bash -n`, write `source.txt` and
   `SHA256SUMS`.
4. **Upload** the archive and kit with `vssh.sh put`; compare checksums there (cluster only, not run here).
5. **Gate tests.** Slice 1 runs them on the allocated GPUs before training: the cases selected by
   `-k "(match_the_plain_rollout or refreshes_when_snapshots_change or card_counter) and cuda"` in `tests/test_history_paged_cache.py`
   and `tests/test_history_snapshot_batch.py`, and `-k cuda` in `tests/test_history_negative_slope.py` and
   `tests/test_history_candidate_features.py`. The first slice also runs `tests/test_history_lead_head.py` (in the November 27 run: the first resume). New GPU code needs its own gate
   here.
6. **Submit** (cluster only, not run here). Resources are in the `#SBATCH` lines; the output path is not, so it must be passed. The
   exact command used for job 23390 was not recorded; this is the one used for its replacement 23393:

   ```sh
   ./vssh.sh ssh 'mkdir -p ~/guanzero/runs/<run> && sbatch --parsable \
     --output="$HOME/guanzero/runs/<run>/slurm-%j.out" ~/guanzero/<kit>/train-auto.sbatch'
   ```

7. Stay for several polls (section 6), then write the launch report and update STATUS.

### Borel 2 on Velocity

The formal run uses four processes per GPU and saves every 124 updates.
After u3200 the controller requests one 24-hour normal allocation at a time
with two L40S GPUs, 32 logical CPUs and 128 GiB RAM. Slurm signals the
batch shell 15 minutes before expiry. The frozen CLI needs an integer, so
each launch supplies the starting update plus one billion as a placeholder.
Only the actual last update determines the next start. There is no cumulative
target or end date.

After the December 23 out-of-memory failure, the prepared continuation uses
`--resume-four-matches` for the first recovery and every later handoff.
This resume-only monitor option keeps eight matches per optimizer minibatch,
accumulates gradients across passes of at most four whole matches, keeps the
22,000-candidate target and turns off cross-minibatch candidate balancing.
Disabling balancing can change which matches share a step. The trainer keeps
all legal plays, the same two epochs, precision, process count and seed.
The monitor accepts the original layout or its own four-match output. It
records the two overrides in the segment arguments. The timed wrapper stages
the monitor outside the frozen trainer source and checks its digest. The
u3720 CPU preflight does not establish GPU memory headroom or throughput.

For failed jobs, a final log update and a file digest do not establish the
update inside `latest.pt`. Use the verified numbered recovery point and its
matching checkpoint progress. Rebuild counters through that point only.
Only a successful reviewed handoff can register a non-periodic final save.
Preserve the failed allocation's files and keep its failure receipt.

The timed wrapper verifies each numbered checkpoint against shared storage
before releasing older tmpfs copies. It retains the shared checkpoints through
final verification and checks their file identities at exit. Use the paired
checkpoint journal alongside the monitor's list of remaining node files. The controller requires the
scheduled stop receipt, successful trainer and Slurm exits, contiguous
eight-rank logs, verified digests, an empty queue, over 160 GiB free and no
stop request. Low space during a run requests a save and stops the chain.
Inspect the controller and scheduler before manual recovery.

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

The controller, evaluator and retention worker each have one writer. Paths
below are relative to the private formal run directory. The running jobs use
frozen copies. Editing this checkout does not deploy a replacement.

| Owner | Inputs and receipts | When to stop |
|---|---|---|
| `chain.py` and `chain_check.py` | `chain/lock`, `state.json` inside `chain/`, scheduler record, `review.json`, `verified.sha256` and `paired.json` for timed runs | A local `chain/STOP`, a current `intent-<job>` or an uncertain submission requires reconciliation with the scheduler and submission receipt. Never retry a missing reply blindly. |
| `continuation.sh` | `kit-tf1/SHA256SUMS`, frozen archive, previous latest file and digest, Slurm receipt in `chain-after-<job>/job.id` on the cluster | Keep the **positive** Lemma interlock `../runs/scale-bplus-2026-12-07/STOP` on the cluster. It must exist. The formal root, previous segment and sibling `../borel2-formal-20261221` must have **no** STOP. |
| `live/driver.py` and `live/actions_eval.py` | `live/lock`, `actions/dispatch.lock`, `actions/revision`, slim receipt, per-request `run.json`, shards, merged result, `point.json` | `live/STOP` stops the loop. `PAUSE_EVAL` suspends evaluation. `LOCAL_ONLY` selects local shards. Check outstanding requests before cleanup. |
| `retention/manage.py` and `remote.py` | `retention/lock`, reviewed handoffs, completed scores, slim receipts, `last-job` and the remote removal journal | Respect `retention/STOP`, `PAUSED` and remote `retention-v1/STOP`. Keep **all** files from recovered job 26769. Its last logged step exceeded the recovered u3720. |

For offline inspection run `python -m scripts.velocity.borel2_audit RUN_DIRECTORY`
from the repository root. This reads the local journal, checks eight ranks
through each reviewed checkpoint and replays the protection rules. For each
reviewed continuation after u13 it also requires the two-card TF32 preset,
MPS, 128 tables per rank, consistent manifests, and finite training metrics
with positive gradient norms. See [the recorded flags](reports/data/recheck-2026-12-26/receipt/flags.csv).
This offline check does not monitor a live job or change its stop conditions.

For a planned
trainer upgrade, pin both source digests in `chain/source-after-<parent>.json`
under `previous_source_sha256` and `source_sha256`. The next reviewed segment
must record the same change at its starting update. The rules engine and
lineage must stay unchanged. After job 27457 the timed wrapper checks the
separate release archive before submission and again at startup. Only the
first transition uses `--allow-source-change`.

The audit lists
unscored directories even if no evaluation is running. It cannot establish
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

Home directories are network storage with fast bulk reads but about 0.1 s per file open, so Python must never run from there. The
scripts in `scripts/velocity/` (deployed on the cluster as `~/guanzero/bench-kit/`; whether the deployed copy equals today's files is
not established) handle it, and every job must source `gz_job_env.sh` or its wrapper `shm_stage.sh`:

- The Python environment is built from the internet into `/dev/shm/$USER` (Python 3.12.14, `requirements-velocity.txt`, torch
  2.11.0+cu128, about 30 s). There is no fallback to a home-directory environment. `/dev/shm/$USER` must be owned by the job's user with
  mode 0700. New kits use `env/<key>` under the shared-memory root. The key covers the
  managed interpreter, requirements, Torch index and import guard. Source stages include the
  environment key. The legacy `gz-env-local` directory belongs to frozen kits.
- Source is unpacked under a name keyed by its hash, checked file by file against `source-identity.json`, and the engine is built there
  unless the archive ships one. A changed archive gets a new stage; a stage in use is never replaced.
- The run directory lives in `/dev/shm/$USER/runs/<run>`. It is seeded from `~/guanzero/runs/<run>` (without `update-*.pt`; a newer
  local file is not rolled back) and copied home at least every 300 s and on exit. Logs append; other files are renamed into place. Node
  copies of old `update-*.pt` are pruned once home has them. Since December 6, 2026 each good sync also thins the home copies: an
  `update-*.pt` survives only if it is the first save past a multiple of 100M decisions or one of the two newest (`GZ_HOME_THIN_DECISIONS`,
  `0` turns it off; `archive/` and `latest.pt` are untouched). Runs that finished before that were thinned by hand to the save nearest each
  100M (the November 30 cleanup and its script are in [the reorganization record](reports/repo-reorg-2026-11-29.md), section 11; the
  December 6 one, for the November 30 and router4 runs, used `.work/cluster-thin-2026-12-06/`).
- Sync trouble stops the job: each rsync step is limited to 600 s (a stalled pass therefore lasts 1,200 s), and after
  `GZ_SHM_SYNC_MAX_FAILS` failures in a row (default 3) or `GZ_SHM_SYNC_MAX_AGE` seconds without success (default 5,400) the loop
  writes `.gz-sync-failed` and sends TERM. Both limits are checked only when a failed pass ends, so the stop can come up to one stalled
  pass (300 s wait plus two timeouts, about 26 minutes) after the age limit. The job makes one last attempt and exits 4. The node copy stays in memory. Until November 30,
  2026 the age default was 1,200 s, so one stalled pass stopped the job; that happened on November 29 and 30.
- Why a pass stalls (measured November 30): while other users' jobs on the node open and close many files, every `open()` of a file on
  `/home` from that node takes about 0.44 s instead of a few milliseconds, and at times does not return for an hour or more. Writing is
  not slow. The Borel 1 kit therefore sets `GZ_SHM_SYNC_MAX_AGE=14400`, `GZ_SHM_SYNC_MAX_FAILS=12` and
  `GZ_SHM_SYNC_RANK_LOGS_EVERY=6` (per-rank logs on every 6th pass, so a pass opens 3 log files instead of 17). To test a node, time
  `open()` on home against `/dev/shm`; scripts and numbers are in `.work/velocity-full-actions-2026-11-29/nfs-probe-2026-11-30/` and
  the [run record](reports/full-actions-run-2026-11-29.md).
- Only the GPUs SLURM allocated are visible, matched by UUID. An unallocated card may look free; never use it.
- A job exits 2 if Python, torch or native libraries resolve under `/home`. `infra/node_local.py` repeats the check in every rank.

After a submit, the `.out` must show `guard ok` with a `/dev/shm` prefix, the allocated GPU UUIDs, and a sync line every few minutes.
Evidence: [staging report](reports/velocity-nfs-staging-2026-10-25.md); full earlier text:
[archive](archive/TRAINING_EVIDENCE.md#velocity-node-local-staging-october-25-2026).

## 6. Check a run

For Borel 2, compare the scheduler state with the controller’s recorded job,
start and target updates. Check the segment log and verified checkpoint before
treating a segment as complete. A pending successor can follow a successful save.

### Borel 1 monitoring examples

```sh
bash .work/velocity-bplus-2026-12-07/poll.sh   # one read-only SSH connection
```

It prints the queue, log tail, first and last four metric rows, medians over the last 50 updates, memory and non-finite updates.
For monitoring, space out read-only checks and never contact the cluster in a retry
loop. If live status is unavailable, record the last verified time and
evidence and continue work that can be done independently. Confirm the job's
state before taking actions that depend on it, including manual resubmission.

| Metric | Healthy for this recipe (November 27 run) |
|---|---|
| `collect_seconds`, `learn_seconds` | Slice 1 (no `lead` head): 2.5 + 5.4 in the first 31 updates, 2.8 + 4.7 (7.5 s per update) once settled. Slice 2 (with `lead`): 2.9 + 5.7 (8.6 s) around u7300. The full action set has more candidates, so expect slower; how much is not established |
| `entropy` | 1.56 → 1.07 in 31 updates, 0.54 at u600 and u4588, 0.49 near u7300. A collapse or a jump is a warning |
| `explained_variance` | 0.5–0.6 within minutes, 0.63 near u1400, 0.70–0.71 from u4588 on |
| `approx_kl`; `lead_accuracy` vs `lead_baseline` | 0.006–0.011 early, 0.004 near u7300; 0.65 vs 0.29 near u7300 (from slice 2) |
| `critic_seat_lookup_misses`, `cuda_allocation_retries` | 0, 0 |
| non-finite rows | None. The trainer raises `FloatingPointError` before stepping on a non-finite gradient |
| allocated memory | About 1.6 GiB per process early, 2.4 GiB later |

Values: [run record](reports/from-scratch-run-2026-11-27.md), sections 7, 8 and 11, and the [launch
record](reports/full-actions-run-2026-11-29.md). For the December 6 recipe, the first reading (u1965, December 6) was 5.0 + 5.8 s
per update, entropy 0.69, explained variance 0.65 and 3.7 GiB allocated per process ([launch record](reports/routea-run-2026-12-06.md)). For the original Lemma
recipe, the median of u22–u71 (December 7) was 4.7 + 10.6 s per update (14.8 s), entropy 1.13, explained variance 0.62 and 3.1 GiB
allocated per process, 0 retries ([launch record](reports/bplus-run-2026-12-07.md)). For sustained speed, take the difference in `global_decisions` divided by the difference in
`elapsed_seconds` between two rank-zero records from the same uninterrupted segment. Keep the last complete
record per update. This includes periodic saves. The `global_decisions_per_sec` field times collection alone,
and the slowest collection and learning times can come from different workers. Use a separate wall clock
to include queuing and startup delays.

- Sync: the `sync … rc=0` lines in the `.out` file are authoritative. `.gz-sync-status` is written on the node and reaches home only
  with a successful sync, so from the login node its **age** is the signal. `.gz-sync-failed` never leaves the node.
- Slice chain: a slice stops itself 1,500 s before its time limit and saves. Since job 23440 (November 30) it then checks the node
  checkpoint and queues the next slice at once (`afterany`, submitted from a node-local copy of the script), and only afterwards syncs,
  compares with home and copies to `archive/u<N>.pt`; before, it queued last and with `afterok`, so a stalled end-of-slice sync broke
  the chain. The next slice is queued only if this one stopped for the deadline and is below the target. A crash, a STOP, a TERM
  (which is also how the sync watchdog stops a job) or a failed checkpoint check queues nothing. The Lemma two-GPU launcher
  stops on an error and does not retry without MPS.
- Stop: create an empty file `STOP` in `~/guanzero/runs/<run>/`. It is checked every 15 s, the trainer saves and exits, and later jobs
  exit at once while it exists. Remove it to resume.
- Afterwards: record update, decisions, medians, job ids, checkpoint SHA-256 and Toronto times in the run's report, and the state in
  [STATUS.md](STATUS.md).

## 7. Resume and recover

For Borel 2, follow [the segment procedure](#borel-2-on-velocity) with the
verified full checkpoint and its matching digest. Preserve the formal seed,
eight processes and TF32 preset. Keep diagnostic branches separate.

### Borel 1 recovery reference

- **Automatic:** nothing to do; the successor seeds from home and resumes `latest.pt`.
- **Manual** (cluster only, not run here): check that no job with that name is active and `STOP` is absent, then submit
  `train-auto.sbatch` as in section 5 with `--export=ALL,GZ_SEQ_MIN_UPDATE=<update you expect>`. The job refuses an older, non-finite or
  missing-metrics checkpoint. The December 12 launchers require a full `latest.pt` and refuse a fresh initialization. Older launchers can start from random weights if the file is missing.
- **Different source:** add `--allow-source-change` to `RESUME_ARGS`; if an engine file differs but the game dynamics do not,
  `--allow-engine-change` instead (section 3).
- **After a sync failure with the Borel 1 kit** (job 23440 on): the normal script can be submitted. At resume it first checks the node
  copy (update not below `GZ_SEQ_MIN_UPDATE`, finite), then waits up to 2 h for the sync loop to publish it until home and node hold the
  same `latest.pt`, and only then trains. On November 30 the leftover of job 23393 was instead published by hand with the job's two
  rsync commands from a short CPU job on the node.
- **After a sync failure with an older kit**, node memory may hold a newer checkpoint. Worked example, November 29: job 23275 lost its home sync, stopped
  with exit 4, and home held u7316 while metrics reached u7401. Do not submit the normal script: its first check fails if the two copies
  differ, and its exit sync then publishes the unchecked node copy. Use a one-off copy like `train-recover-23275.sbatch` in
  `.work/velocity-large-fix-2026-11-27/`: it disables sync, validates both copies, accepts the node copy only if strictly newer, syncs,
  compares byte for byte, then trains, and refuses a random start. It was prepared but its job was cancelled, so it has not been run.
  [Record](reports/from-scratch-run-2026-11-27.md), section 11.
- **Loss bound:** 124 updates (about 18 minutes) plus a sync interval while sync works. During a stall nothing reaches home, so if
  the node is also lost the loss is the length of the stall, at most `GZ_SHM_SYNC_MAX_AGE` plus one stalled pass (4 h plus about
  26 minutes in the Borel 1 kit).
- **Teardown:** before anything is deleted, check that the selected checkpoints, metrics, logs and population records are local and
  their SHA-256 match. Cluster home directories are wiped each term. Rented hosts additionally need provider confirmation that the
  resource is gone: stopping Python does not stop billing.

### Theorem credit and recovery

The December 2026 CloudRift supervisor at `~/gz/kit/run-c.sh` reads the run's `deadline-epoch` on every check.
The independent `credit.py watch` process refreshes it from the account balance after outstanding charges
and the greater of the account rate and the current machine rate. It refreshes every five minutes and
more often in the last hour. An unavailable reading leaves the previous stop time in force. A later
top-up cannot extend the original allocation. Check `.credit-clock.json` and `logs/credit.log` in the run
directory. The heartbeat's machine binding and armed state must match the existing rental.

The guard normally requests a clean stop 25 minutes before projected depletion. It also respects
the pre-existing external emergency stop. The supervisor saves, runs the final off-machine checkpoint
upload and checks the slim and full upload receipts against the final update number. A missing receipt
can trigger up to two more attempts within the reserve. The uploader exit code alone cannot establish
success. The heartbeat releases the machine after its grace period. The credit guard also requests
release three minutes before depletion if still armed. Check the final upload record and the provider's
instance status when confirming shutdown. No top-up is part of this procedure.

For a restart, inspect `HALT`, `STOP`, `EXITED`, the last complete update in every rank log and
the latest full backup. Check the release time and available credit before a restart. The initial
`--restore` procedure is one-time only. The installed supervisor resumes with no arguments under an
exclusive lock. The original engine, optimizer state, population, source-change record and decision
count must stay intact. A slim checkpoint cannot replace the full state.

## 8. Checkpoints

- Files in a segment: `latest.pt` (atomically replaced), `update-NNNNNN.pt` (every 124 updates), and `archive/u<N>.pt` in the run
  directory (slice ends). A full file in the earlier Sketch run is about 0.8–0.9 GB, mostly stored opponents, so 36,000 updates would leave
  roughly 240 GB of `update-*.pt` at home.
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
- **Averaging** is evaluation-only; the trainer refuses to resume the result. Inputs must share lineage and architecture:
  `"$PY" -m train.checkpoint_average --output AVG.pt A.pt B.pt`.

Key checkpoints on this machine (checked with `ls`; local and unversioned, so a lost disk loses them). **Update numbers repeat across
lines**: u35588 exists in two, so always name the line.

| What | Path | DanLM score (levels per round, legal-play rules before Nov 29) |
|---|---|---|
| Old main u195450 (12.8B decisions), strongest | `.work/danlm-u195450-2026-11-12/u195450.pt` | −0.131, 20,000 deals |
| Old main u234993 (15.4B), last | `.work/danlm-u234993-2026-11-17/u234993.pt` | −0.154, 20,000 |
| Wider ("large") u35588 (2.33B) | `.work/large-vs-old-1300M-2026-11-23/ckpt/large-u35588.pt` (slim copy beside it) | −0.476, 20,000 |
| New recipe u7316 (0.479B), Nov 27 run | `.work/from-scratch-2026-11-27/curve/new-u7316.pt` (slim copy beside it) | −0.276, 4,000 |
| Old MLPs B11 and M1 | `.work/runpod-b11/results/runs/main/run/latest.pt` and `.work/runpod/artifacts/pilot/final.pt` | [historical reader](../eval/README.md#historical-evaluations) |
| DanLM v1 | checkout `.work/external/DanLM`, weights `ckpts/DanLM_v1/dansformer_v1_best_eval.pt` | the opponent |

The large line's final u36000 was archived on the cluster (not checked); no local copy was found. `.work/lineage/main/` holds the **old
main line only**, 75 files up to u99200 (October 17); its `archive.py` is hard-coded to that line. Cleanup must not touch it. Scores:
[strength summary](reports/strength-summary-2026-11-29.md).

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
rental watchdog are retired. The [final results](reports/borel1-finals-2026-12-22.md)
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
  precision. The NumPy player rejects Borel 2 grid models. See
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
