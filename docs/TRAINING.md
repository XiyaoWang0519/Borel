# Training and evaluation: operator guide

Rewritten November 29, 2026. How to set up, launch, watch, resume and evaluate the history-Transformer self-play trainer. Rules of the
research are in [DESIGN.md](DESIGN.md); older sections of this guide are kept in
[TRAINING_EVIDENCE.md](archive/TRAINING_EVIDENCE.md#moved-from-trainingmd-on-2026-11-29).

Commands run from the repository root. `.work/` (kits, checkpoints, Python environment) is ignored by git and exists only on the
development machine. "(cluster only, not run here)" marks a command this rewrite did not run.

## 0. Today

- Model family: **Borel** (`Borel 1 Sketch` = 6.9M Nov 30 `u36000`; `Borel 1 Lemma` = 43.3M `B+`; `Borel 1 Theorem` = 92.2M `C`).
- Current cluster run (December 7, 2026): **Borel 1 Lemma** (`scale-bplus-2026-12-07`, codename "B+"), job 23881, started December 7 at 03:13 Toronto time from random
  initialization: the Route A + 4-round router + unmasked + `--tf32` base, scaled to 43,264,420 parameters (actor 33,068,451, critic
  10,195,969) with the 15-rank frontend and candidate rank readout. Fixed 2-GPU layout, `--microbatch-matches 4`. No update target;
  it runs 24-hour slices until a `STOP` file. Source `cf3b254`, archive `gz-bplus-2649e4a5c2b1.tar.gz`; metrics also stream to W&B.
- Kit: `.work/velocity-bplus-2026-12-07/`; launch record: [bplus-run](reports/bplus-run-2026-12-07.md), which also closes the
  Route A run `routea-router4-2026-12-06` (job 23860, stopped at u2994). That run's kit is `.work/velocity-routea-2026-12-06/` and its
  launch record [routea-run](reports/routea-run-2026-12-06.md), which closes the `router4-fresh-2026-12-05` run (stopped at u7123).
- Strongest finished model: **Borel 1 Sketch** (`u36000` of `full-actions-greedy-fresh-2026-11-30`, [launch record](reports/greedy-fresh-run-2026-11-30.md),
  [evaluation](reports/greedy-fresh-u33728-2026-12-05.md)).
- Live state: [STATUS.md](STATUS.md) and section 6, not this page.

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
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$PY" && cmake --build build -j
./build/cpp/tests/gd_tests && "$PY" oracle/test_gd_reference.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -m pytest -q tests -n 4 --dist=worksteal
./scripts/check.sh
```

Without `-DPython_EXECUTABLE`, a fresh configure picks the system's newest Python (Homebrew 3.14 here) and builds an extension the 3.12
environment cannot import. `scripts/check.sh` passes the flag. It uses `$PY` if set, otherwise an active environment, `.venv`, or
`.work/external/danlm-venv`, in that order (a relative `PY` is taken from the caller's directory), then runs the build, C++ tests, oracle,
pytest, two fuzz runs and `scripts/check_docs.py`.

Sanitizers on macOS: `undefined` only (AddressSanitizer hangs here). Keep the Python extension out, or the instrumented module replaces
the one in `python/gd/`:

```sh
cmake -S . -B build-ubsan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGD_SANITIZE=undefined -DGD_BUILD_FUZZ=ON -DGD_BUILD_PYTHON=OFF
cmake --build build-ubsan -j && ./build-ubsan/cpp/tests/gd_tests
UBSAN_OPTIONS=halt_on_error=1 ./build-ubsan/cpp/fuzz/gd_fuzz --rounds 100000 --threads 6
```

What CI covers (`.github/workflows/ci.yml`): a Linux CPU build, C++ tests, oracle, pytest, fuzzing, documentation checks, the legacy DMC
smoke, address and undefined sanitizers. **CUDA and Triton paths are never exercised by CI or on the Mac** (about 400 tests skip for that
reason); they run only in the gate tests on the cluster node (section 5). **Never run long training on the Mac**; tests and runs of a few
updates are fine.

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
| `python -m eval.history_frozen` | A checkpoint against frozen old MLPs listed in a `--freeze` JSON |
| `python -m eval.search`, `python -m eval.search_sweep` | Test-time search probes |
| `python -m eval.botzone.export`, `python -m eval.botzone.pack`, `python -m eval.botzone.judge` | Botzone weights, upload package, local referee |
| `python -m play.server`, `play/share.sh` | Play against a checkpoint in the browser |

## 3. The live recipe

No config file defines a run; its command line does. This is the first slice of the current run (job 23881), argument for argument
as in the kit's `train-auto.sbatch` with its fixed 2-GPU layout filled in (cluster only, not run here). `$SEG` is the segment
directory, `<run dir>/segments/lr-main`:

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

Unlike the earlier kits, this job does not call `scripts/velocity/dynamic_gpu.py`: the layout is fixed at 2 GPUs and 8 processes
(`--microbatch-matches 4` keeps the peak near 32 GiB per card). Every later slice adds `--resume "$SEG/latest.pt" --allow-source-change`
and `--resume-set` for `snapshot_greedy`, `rollout_snapshot_decoder_kv_cache`, `tf32`, `aux_heads` and the layout values; all of
them repeat the first slice's settings. One setting differs from the first slice since December 9, 2026 (the owner's decision):
`--resume-set population_archive_max_age_updates=4000` instead of 40000, on Lemma from the slice that follows job 23919 and on
Theorem from u7692. With 40000 the archive had frozen on 15 snapshots from the first 2,700 updates
([measurement](topics/history-use.md)). The job unsets `NVIDIA_TF32_OVERRIDE` (required by `--tf32`) and exports
`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Compared with the Route A run (job 23860): the 15-rank frontend and candidate rank readout are on; private hidden 1024 instead of
512, trunk 2048 instead of 1024, action width 256 instead of 128, router width 384 instead of 256, critic `1536 × 4` instead of
`1024 × 3`; `--microbatch-matches 4`; seed 2026120701 instead of 2026120601. Compared with the November 30 run that produced u36000:
`--private-obs-mode full` instead of `card_counter_tribute`; the candidate router replaces `--candidate-context` and
`--factor-scorer-input`; round summaries, the rank frontend, the snapshot decoder cache, TF32 and `ipc` are new;
`--rollout-prefill-learner-cache` is gone (Route A refuses it); no update target instead of 36,000.

| Group | In plain words | Evidence |
|---|---|---|
| `--world-size` … `--ddp-global-minibatch` | 8 processes over 2 GPUs. `--num-envs`, `--num-threads`, `--minibatch-matches` are **per process**. One update is 8 × 128 × 64 = 65,536 decisions | [actor ranks](reports/history-actor-ranks-2026-09-28.md) |
| `--width` … `--max-rounds` | The public-history reader: full match history, no window | [DESIGN](DESIGN.md) |
| `--response-*` | Training-only prediction of the next opponent's response | [results](reports/history-response-results-2026-09-27.md) |
| `--aux-*` | Training-only predictions: next event, hidden cards, round result; `lead` (who leads the next trick) on resume. `lead` has no separate strength evidence | [aux heads](reports/aux-heads-2026-10-02.md), [lead](reports/from-scratch-run-2026-11-27.md) |
| `--private-decoder-*`, `--private-query-slots` | Three attention layers with four queries read the history for the acting seat | [decoder](reports/sequence-decoder-nearest-pair-2026-11-17.md) |
| `--round-summary-*` | Route A: the current round as raw events, every finished round as 4 per-seat summaries (section below) | [plan](reports/route-a-round-summary-plan-2026-12-06.md), [launch](reports/routea-run-2026-12-06.md) |
| `--private-rank-*`, `--candidate-rank-readout` | The 15-rank frontend that reads the hand by rank, and each candidate's rank tokens fed to the router (section below) | [plan](reports/rank-field-frontend-plan-2026-12-06.md), [launch](reports/bplus-run-2026-12-07.md) |
| `--private-obs-mode` | `full`: the actor sees the precomputed play summaries too (the November 30 run hid most of them with `card_counter_tribute`). The critic always sees everything | [unmasked comparison](reports/greedy-fresh-u33728-2026-12-05.md), [masking](reports/sequence-decoder-nearest-pair-2026-11-17.md) |
| `--private-hidden` … `--critic-layers` | Wider decision network and critic | [plan and gate](reports/large-decision-trunk-plan-2026-11-18.md) |
| `--negative-slope` … `--critic-seat-identity` | Dead-unit fix; the scorer sees the hand each play leaves; the critic knows which seats are old snapshots |
| `--candidate-router-*`, `--learner-chosen-response` | The candidates exchange information with 8 shared "adviser" slots for 4 rounds (own weights per round, width 256) before scoring; Triton kernels for two attentions; the response head runs on the chosen play only | [plan](reports/loop-transformer-plan-2026-12-04.md), [speed](topics/speed.md) | [diagnosis](reports/plateau-diagnostics-2026-11-27.md), [run](reports/from-scratch-run-2026-11-27.md) |
| `--num-envs` … `--checkpoint-updates` | PPO settings and save interval | [run](reports/from-scratch-run-2026-11-27.md) |
| `--snapshot-*`, `--population-*` | Other seats are often past versions of this same run: 4 recent ones plus an archive of 16 chosen to differ | [archive](reports/sequence-decoder-nearest-pair-2026-11-17.md) |
| `--snapshot-greedy` | Past-version seats play their highest-scored candidate, as in evaluation, instead of sampling (sampling measured 0.33 to 0.37 levels weaker). Seats held by the current model still sample: their plays are the training data. On average 1.5 of a table's 4 seats are past versions | [launch record](reports/greedy-fresh-run-2026-11-30.md), [gap checks](reports/gap-diagnostics-2026-11-27.md) |
| `--causal-sdpa` … `--ddp-backend ipc` | Speed only; the same function up to FP32 summation order, except `--tf32` (TF32 matrix products, checked on a trained checkpoint, section 4) | [topics/speed.md](topics/speed.md) |

Parameters, from building the model with these flags: actor **14,092,131** (candidate router 8,662,017, round summarizer 532,704),
critic **4,172,801**. Action set: every distinguishable legal play (`full_face_multisets_v2`,
[details](topics/action-set-and-botzone.md)). The November 30 run's actor had 6,879,339 and its critic 1,562,113.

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

### Route A: round summaries (opt-in, fresh lineage only)

`--round-summary-tokens 4 [--round-summary-layers 2]` with `--private-decoder-layers >= 1` makes the actor read the
current round as raw events and every finished round as 4 per-seat summary vectors, instead of the whole match
([design](reports/route-a-round-summary-plan-2026-12-06.md), [code map](../train/README.md#route-a-round-summaries)). It is an
architecture choice: `--resume-set` refuses it, a resume keeps the checkpoint's value, and the default 0 leaves the model, its
config record and old checkpoints unchanged. It runs with `--rollout-kv-cache`, `--rollout-paged-cache`, `--rollout-page-span`,
`--rollout-decoder-kv-cache`, `--rollout-snapshot-decoder-kv-cache`, `--batch-snapshot-policies`, `--batch-snapshot-encoder`,
`--candidate-router-rounds`, `--aux-heads` and `--tf32`; it is refused with `--rollout-prefill-learner-cache`, and the Botzone NumPy player
implements summaries (without search). Matches are limited to 254 rounds. The CUDA variants (including `--rollout-triton-paged-attention`) have tests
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
input ([plan](reports/rank-field-frontend-plan-2026-12-06.md), `train/history_rank_encoder.py`). Like Route A it is an
architecture choice: `--resume-set` refuses it and the defaults leave the model and old checkpoints unchanged. It runs with the
paged cache, Route A, the router (Triton included) and fully merged snapshots; the Botzone NumPy player implements it; the private attention audit refuses it.

## 4. Where we run

- A university SLURM cluster ("Velocity") with one usable node of NVIDIA L40S cards (48 GB). Four cards exist; the scheduler gives out
  **three**, and another user often holds one, so jobs normally use 2 GPUs but can dynamically adapt between **1, 2, or 3 GPUs** across
  slices ([topics/speed.md](topics/speed.md)). A job may run at most 24 hours and a user's GPUs × remaining minutes is capped at 2,880, so
  3 GPUs get at most **16 hours**, while 2 GPUs and 1 GPU get **24 hours** ([run record](reports/from-scratch-run-2026-11-27.md), section
  7). `scripts/velocity/dynamic_gpu.py` picks 1/2/3-GPU layouts (`world_size=4/8/9`, keeping ~65,536 decisions/update and 63–64 global
  minibatch matches, using `--microbatch-matches 8` on 1 GPU to stay safely under 48 GB), checks whether a running 1-GPU slice can safely
  upgrade when idle GPUs/CPUs exist with no competing queued jobs, and can run from login-node cron (`adjust-queue`) to downgrade a stuck
  pending job to currently free GPUs/CPUs. The job resubmits itself after each slice. CUDA MPS lets the processes on a card compute at the
  same time instead of taking turns. Queue waits of a day have happened.
- **Paid GPU rental is paused.** Renting anything (RunPod, Vast, Colab) needs the owner's explicit approval for that rental, whatever an
  old report says.
- Choosing hardware: measure the real workload with long histories, snapshots and the intended process count; parameter counts and GPU
  model names predict little. CPU speed decides collection speed (the same GPU with a faster CPU was 1.61 times faster overall). Compare
  alternating warm runs on one host. Precision policy (updated December 5, 2026): **TF32 is permitted** once implemented as an explicit
  checkpoint-recorded flag and verified on a trained `router4` checkpoint (jobs 23810 and 23854 ran pure FP32; jobs 23860 and 23881 run `--tf32`); BF16/FP8 remain off.
  Measurements and settled decisions are in [topics/speed.md](topics/speed.md) and
  [speed-diag-router4-2026-12-05](reports/speed-diag-router4-2026-12-05.md).
- `--tf32` (implemented December 6, 2026; default off, resume key `tf32`) sets `torch.backends.cuda.matmul.allow_tf32`,
  `torch.backends.cudnn.allow_tf32` and `torch.set_float32_matmul_precision("high")`; off sets them to IEEE (`"highest"`). The
  Triton kernels keep `input_precision="ieee"` either way. The flag and `NVIDIA_TF32_OVERRIDE` must agree: `--tf32` with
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

Rules: one kit directory per run under `.work/`; a kit is never edited after launch except by adding a named copy; **never ssh in a
retry loop** (the cluster bans IP addresses); get the owner's go-ahead before submitting. All steps reach the cluster through the kit's
ssh wrapper `vssh.sh` (`ssh 'command'`, `put FILES REMOTE_DIR`, `get REMOTE LOCAL`), which reuses one connection.

| Kit file | Role |
|---|---|
| `train-auto.sbatch` | The job: staging, GPU health check, gate tests, launch, resume, resubmission |
| `smoke.sbatch` | One GPU, four processes, 60 updates. Not in the current (B+) kit, which was checked on Modal instead. Its tail is the production tail: on a deadline stop it would submit `train-auto.sbatch` with target 60. Remove that block before reuse |
| `mps-step.sh` | Starts and probes the job-private MPS daemon; any failure trains without MPS |
| `poll.sh`, `vssh.sh`; `source.txt`, `SHA256SUMS`, `submit.txt` | Read-only look at the run, ssh wrapper; hashes and the scheduler's reply |

1. **Commit.** Package committed code only.
2. **Source archive with its receipt.** The trainer refuses a tree that has neither `.git` nor `source-identity.json`. No script in the
   repository does this (`infra.history_artifacts.pack_source` leaves out docs and test fixtures). This was run here and reproduces the
   current kit's `source_sha256` from its commit:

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

### Node-local staging rules

Home directories are network storage with fast bulk reads but about 0.1 s per file open, so Python must never run from there. The
scripts in `scripts/velocity/` (deployed on the cluster as `~/guanzero/bench-kit/`; whether the deployed copy equals today's files is
not established) handle it, and every job must source `gz_job_env.sh` or its wrapper `shm_stage.sh`:

- The Python environment is built from the internet into `/dev/shm/$USER` (Python 3.12.14, `requirements-velocity.txt`, torch
  2.11.0+cu128, about 30 s). There is no fallback to a home-directory environment. `/dev/shm/$USER` must be owned by the job's user with
  mode 0700.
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
  not slow. The current kit therefore sets `GZ_SHM_SYNC_MAX_AGE=14400`, `GZ_SHM_SYNC_MAX_FAILS=12` and
  `GZ_SHM_SYNC_RANK_LOGS_EVERY=6` (per-rank logs on every 6th pass, so a pass opens 3 log files instead of 17). To test a node, time
  `open()` on home against `/dev/shm`; scripts and numbers are in `.work/velocity-full-actions-2026-11-29/nfs-probe-2026-11-30/` and
  the [run record](reports/full-actions-run-2026-11-29.md).
- Only the GPUs SLURM allocated are visible, matched by UUID. An unallocated card may look free; never use it.
- A job exits 2 if Python, torch or native libraries resolve under `/home`. `infra/node_local.py` repeats the check in every rank.

After a submit, the `.out` must show `guard ok` with a `/dev/shm` prefix, the allocated GPU UUIDs, and a sync line every few minutes.
Evidence: [staging report](reports/velocity-nfs-staging-2026-10-25.md); full earlier text:
[archive](archive/TRAINING_EVIDENCE.md#velocity-node-local-staging-october-25-2026).

## 6. Check a run

```sh
bash .work/velocity-bplus-2026-12-07/poll.sh   # one ssh, read-only; never in a retry loop
```

It prints the queue, log tail, first and last four metric rows, medians over the last 50 updates, memory and non-finite updates.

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
record](reports/full-actions-run-2026-11-29.md). For the Route A recipe, the first reading (u1965, December 6) was 5.0 + 5.8 s
per update, entropy 0.69, explained variance 0.65 and 3.7 GiB allocated per process ([launch record](reports/routea-run-2026-12-06.md)). For the current B+
recipe, the median of u22–u71 (December 7) was 4.7 + 10.6 s per update (14.8 s), entropy 1.13, explained variance 0.62 and 3.1 GiB
allocated per process, 0 retries ([launch record](reports/bplus-run-2026-12-07.md)). Traps: `global_decisions_per_sec` counts collection time only (about 21,900), while
whole-update speed is 65,536 / (`global_collect_seconds` + `global_learn_seconds`), about 7,600 near u7300 in slice 2; the `seconds`
median in `poll.sh` is always `None` because no such metric exists; after a recovery `metrics.jsonl` can hold an update twice, so keep the
last row.

- Sync: the `sync … rc=0` lines in the `.out` file are authoritative. `.gz-sync-status` is written on the node and reaches home only
  with a successful sync, so from the login node its **age** is the signal. `.gz-sync-failed` never leaves the node.
- Slice chain: a slice stops itself 1,500 s before its time limit and saves. Since job 23440 (November 30) it then checks the node
  checkpoint and queues the next slice at once (`afterany`, submitted from a node-local copy of the script), and only afterwards syncs,
  compares with home and copies to `archive/u<N>.pt`; before, it queued last and with `afterok`, so a stalled end-of-slice sync broke
  the chain. The next slice is queued only if this one stopped for the deadline and is below the target. A crash, a STOP, a TERM
  (which is also how the sync watchdog stops a job) or a failed checkpoint check queues nothing. One exception inside a slice: if the trainer dies with MPS on, without a stop request or a non-finite error, the
  job resumes once without MPS. In slice 1 that retry would also add the `lead` head, because it uses the resume arguments.
- Stop: create an empty file `STOP` in `~/guanzero/runs/<run>/`. It is checked every 15 s, the trainer saves and exits, and later jobs
  exit at once while it exists. Remove it to resume.
- Afterwards: record update, decisions, medians, job ids, checkpoint SHA-256 and Toronto times in the run's report, and the state in
  [STATUS.md](STATUS.md).

## 7. Resume and recover

- **Automatic:** nothing to do; the successor seeds from home and resumes `latest.pt`.
- **Manual** (cluster only, not run here): check that no job with that name is active and `STOP` is absent, then submit
  `train-auto.sbatch` as in section 5 with `--export=ALL,GZ_SEQ_MIN_UPDATE=<update you expect>`. The job refuses an older, non-finite or
  missing-metrics checkpoint. **If `latest.pt` is missing it starts from random weights**, so confirm it exists at home first.
- **Different source:** add `--allow-source-change` to `RESUME_ARGS`; if an engine file differs but the game dynamics do not,
  `--allow-engine-change` instead (section 3).
- **After a sync failure with the current kit** (job 23440 on): the normal script can be submitted. At resume it first checks the node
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
  26 minutes in the current kit).
- **Teardown:** before anything is deleted, check that the selected checkpoints, metrics, logs and population records are local and
  their SHA-256 match. Cluster home directories are wiped each term. Rented hosts additionally need provider confirmation that the
  resource is gone: stopping Python does not stop billing.

## 8. Checkpoints

- Files in a segment: `latest.pt` (atomically replaced), `update-NNNNNN.pt` (every 124 updates), and `archive/u<N>.pt` in the run
  directory (slice ends). A full file of the current recipe is about 0.8–0.9 GB, mostly stored opponents, so 36,000 updates would leave
  roughly 240 GB of `update-*.pt` at home.
- Keys: `stage` (`history_ppo`), `lineage`, `init`, `teacher`, `token_schema`, `seed`, `model_config`, `model`, `critic`, `optimizer`,
  `config`, `progress`, `rng`, `population`, `run_identity`, `resume_count`, `source_changes`, `config_changes`, `schema_version`; only
  when used: `averaged_from` (older checkpoints may also carry `init_checkpoint`, `habit`, `habit_init`). Load for play with `eval.policies.load_policy(path)` (greedy);
  it also loads the old MLPs.
- **Slim copy** (about 0.1 GB): the same file without `population`, for evaluation. Run `"$PY" scripts/make_slim.py FULL.pt SLIM.pt`.
  It refuses to replace an existing file, checks that the policy identity is unchanged and writes a `.slim.json` record beside the
  copy. Keep the full file for resuming.
- **Inference file** for Borel evaluation and the web table. From a trusted full or slim file, run
  `"$PY" -m eval.export_actor CKPT.pt OUT.actor.pt`. Keep the suffix. The exporter reads the result back,
  checks the policy ID and refuses to replace an existing file. This keeps prediction heads and the trained
  tribute choice. It omits the critic, optimizer, population and RNG. Keep a slim copy for diagnostics that
  use training state. A training resume requires the full file. Botzone still has its own NumPy export.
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
| Old MLPs: B11 (strongest); M1 | `.work/runpod-b11/results/runs/main/run/latest.pt`; `.work/runpod/artifacts/pilot/final.pt` | evaluation-only baselines |
| DanLM v1 | checkout `.work/external/DanLM`, weights `ckpts/DanLM_v1/dansformer_v1_best_eval.pt` | the opponent |

The large line's final u36000 was archived on the cluster (not checked); no local copy was found. `.work/lineage/main/` holds the **old
main line only**, 75 files up to u99200 (October 17); its `archive.py` is hard-coded to that line. Cleanup must not touch it. Scores:
[strength summary](reports/strength-summary-2026-11-29.md).

## 9. Evaluate

**Standard measuring stick.** DanLM v1, duplicate deals (each deal twice with teams swapped), greedy play, our tribute as the checkpoint's
own marker says (the fixed rule for every model trained so far), seed `2026111001`, tribute fraction 0.5. Use 4,000 deals for a curve
point and 20,000 for a full comparison; the 4,000 are the first of the 20,000. Needs the DanLM checkout and Python 3.12 on an Apple
Silicon Mac.

```sh
scripts/eval_danlm.sh CKPT.pt .work/<kit>/danlm-NAME.json                # 4,000 deals
scripts/eval_danlm.sh CKPT.pt .work/<kit>/danlm-NAME.json --deals 20000
```

The script refuses to overwrite a result, runs on the Mac GPU, and resolves relative paths (`PY` and `DANLM_ROOT` included) from where you
call it. It prints a warning when the checkpoint's recorded engine differs from the engine evaluating it; every checkpoint from before
the November 29 rule change triggers it (last part of this section). The raw command it runs, and the CPU reference that past curves
used (both run here on 4 deals with identical results):

```sh
export DANLM_ROOT="$PWD/.work/external/DanLM"
"$PY" -m eval.danlm.batched_arena duplicate --checkpoint CKPT.pt --deals 4000 \
  --seed 2026111001 --tribute-fraction 0.5 --output OUT.json
"$PY" -m eval.danlm.arena duplicate --checkpoint CKPT.pt --deals 4000 \
  --seed 2026111001 --tribute-fraction 0.5 --workers 12 --output OUT.json
```

`--output` is required, and an existing file is overwritten by these raw commands. Always pass `--seed`: the arenas' default seed is a
different deal set. Neither raw command prints the engine warning. Runtimes: CPU with 12 workers, 4–6 minutes for 4,000 deals of the new
recipe; for 20,000, 25 minutes (large) and 18 (old main). Batched was faster on the same 1,024 deals (92 s against 109 s large; 54 against
91 old main; `--workers 4 --slots 128`), and gave the same score on every one of 20,000 deals of u234993. Use an actor or slim file
because every worker loads it. Use immutable input files. The evaluator rejects changes to their file metadata during a run.

### The same evaluation on GitHub

The owner's Mac is the default place for this evaluation (owner's decision, December 3, 2026: it is several times faster). Use the
workflows below only when the owner asks for them.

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
the arms over up to five such machines and a last job prints strength and style per arm.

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

The `danlm-eval-linux` workflow splits the deals over GitHub-hosted Linux runners (4 cores each) and merges the shards; every runner
first replays recorded decisions of the compiled agent (`tests/test_danlm_pure.py`). Measured December 3, 2026
([report](reports/danlm-on-linux-2026-12-03.md)): on a Mac the rebuilt player chose the compiled agent's play at 50,579 of 50,579
decisions over 600 rounds; on u16740's 4,000 standard deals the Linux run gave −0.055875 [−0.091, −0.018], and no leg of the 8,000
differed in reward from the lockstep evaluation or from the same arena on the Mac. Four runners took 19.5 minutes from start to
result (8–10.5 minutes of play each; about 1.1 s per round per runner core against 0.26 s on the Mac).
Both workflows take up to 20 runners, GitHub's concurrent-job limit for this account (other workflows queue meanwhile).
`danlm-eval-bplus-auto` checks Hugging Face and, once training has grown by at least 10% since the last evaluated
checkpoint (u3844, then u4229 or later, ...; equal steps on a log axis; a quarter until December 9), plays 4,000 deals on 20 runners. Its first run
(u1984, 10 runners, December 7) took 15 minutes from start to result: about 1 minute of setup, 6–9 minutes of play
(2.4 s per round per runner core for the 43M-parameter model), and 4.5 minutes in the merge job.
Its hourly schedule fires only a few times a day in this repository (twice in 13 hours on December 8–9), so the check is
started by pushes to the branch `eval-request` instead, each one commit with main's tree. Since December 9 the live-figure
loop (`scripts/live_push.sh`, every five minutes) runs `live_figures.py due` and, for each run with a checkpoint due,
pushes a commit whose message names `prefix=<run folder>/`; the workflow then applies the usual rule to that folder.
A push without `prefix=` (the Theorem machine's `milestone_publish.py`, which first publishes a chosen checkpoint's slim
copy) evaluates the newest file under `scale-c-2026-12-07-milestones/`, forced. No laptop needs to be on. CI ignores
the branch. Models with round summaries (Lemma, Theorem) need `pure_arena`; `scripts/eval_danlm.sh` (`batched_arena`)
refuses them after the first round.
The Mac lockstep evaluation above stays the reference when the two disagree: DanLM's engine lets a lone wild card be declared at
another rank, ours plays it at the level rank. `pure_verify.py` (the decision-for-decision check) runs only on a Mac.

### Head to head, and pairing

```sh
"$PY" -m eval.lineage_eval --candidate NEW.pt --baseline OLD.pt --deals 2000 --device mps --output OUT.json
"$PY" -m eval.paired A.json B.json --output A-minus-B.json
```

`lineage_eval` plays two of our checkpoints in one engine (default seed 2026100301; identical files score 0). `eval.paired` subtracts
two DanLM results, or two `lineage_eval` results against the same baseline, deal by deal. Deal count, seed and opponent must match: it
refuses a 4,000-deal file against a 20,000-deal one (`compare-u7316.py` in `.work/from-scratch-2026-11-27/curve/` shows a checked prefix
comparison). Both reports need the same ordered deal hash. Paired comparisons check the referee, engine,
wild usage and opponent identity where recorded. Two legacy reports may both lack metadata, so verify
those fields and evaluation source separately. Rerun incompatible reports under the same protocol.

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
  the NumPy player implements the decoder actor of the current run (private trunk and decoder, masked observation, leaky units, hidden
  norms, afterstate and context inputs) as well as the old single-reader one; checked against torch on u25792 (120 decisions, all argmaxes
  equal, largest logit difference 4.6e-5). Since Dec 8, 2026 it also implements the Lemma/Theorem additions (router with
  independent rounds, rank frontend and candidate rank readout, round summaries; search is refused for summary actors); checked
  against torch on Lemma u7688 and Theorem u5828 (1,000 decisions each, all argmaxes equal). Export with
  `python -m eval.botzone.export CHECKPOINT OUT.npz` (`--dtype float16` halves the file; Theorem fits Botzone's 256 MB only
  that way), package with `python -m eval.botzone.pack --single-file`. See
  [action-set-and-botzone](topics/action-set-and-botzone.md).
- **Play server.** [play/README.md](../play/README.md). It binds `0.0.0.0` unless `--host` is given, and its default checkpoint is an
  October one; pass `--checkpoint`.
- **Profiling.** `--profile-collection` and `--profile-learn` (also settable with `--resume-set`) log phase times;
  `GUANZERO_CPROFILE_DIR=DIR` writes one Python profile per rank. Never quote throughput from a profiled run. `bench.history_arms`
  compares resume-settable options inside one run. All `bench/` tools and their commands: [bench/README.md](../bench/README.md).
- **Changing the model.** Follow the [checklist in
  train/README.md](../train/README.md#checklist-adding-a-model-input-or-changing-the-actor): no private information in public inputs or
  caches, and every legal play stays selectable.
- **Legacy.** The MLP model code (`train/model.py`) stays so old MLP checkpoints load as evaluation opponents; the MLP trainer
  `train.dmc` and its configs were removed on December 7, 2026.
