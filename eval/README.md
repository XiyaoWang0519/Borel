# eval/: module map

Evaluation, shared playing code, the Botzone player and adapters to outside opponents.
Run modules from the repo root with `PYTHONPATH=python:oracle:.`; modules are called by
path from local kits, so do not rename them. `danlm.arena`, `danlm.batched_arena`
and `ogd_adapter.probe_rules` refuse to start without `--output`, so none of them can
write over a tracked file by default. Naming an existing file does overwrite it, except
through `scripts/eval_danlm.sh`, which refuses.

## Own-belief endgames

Run `python -m eval.endgame_belief_search PARENT.pt --deals 32 --device cuda --output search.json`.
Both seats of one team search against the greedy parent, swapping teams on
each deal. The interval resamples deals. Latency and override rate are per
trigger, excluding the repeat used to check hidden-hand invariance.

At 28 cards or fewer, search triggers on top probability below 0.95 or a
probability gap below 0.15, with at least two legal plays. The parent needs
a belief head (Borel 2) or the saved auxiliary allocation head (Borel 3,
`--depth 4` by default). After reserving public holdings, iterative scaling
matches expected remaining seat sizes. The engine deals shuffled copies
with those weights among seats with space. Exact counts are guaranteed,
but sampling need not reproduce the fitted marginals exactly. All top six
moves share 16 worlds. Every seat plays the same greedy model until
settlement. A change requires a mean gain over 0.1 net levels. Paired
standard errors describe variation across worlds, not model error.

For two Borel 3 checkpoints, add `--borel3-depth 4` to `eval.lineage_eval`
for scalar duplicate rounds at a common depth. Full-match comparison there
is currently limited to history checkpoints.

## Primary evaluation commands

For [Borel 3](borel3.py), `python -m eval.borel3 CHECKPOINT --deals N --seed SEED --output OUT.json`
compares 1 and 4 cycles by default. Set `--shallow` and `--deep` to change
the comparison. Only one seat changes depth. Its partner and both opponents
keep the shallow setting. Both assignments play the same deals and the
interval resamples complete deals. The separate `review` helper locks both
choices before replaying disagreements with a common continuation depth.

| Command | Use it to |
|---|---|
| `python -m eval.danlm.batched_arena duplicate` | Score a greedy Transformer checkpoint against DanLM, batched on `--device` (e.g. `mps`) |
| `python -m eval.danlm.arena duplicate` | The same protocol one decision at a time (CPU reference); accepts any policy spec |
| `python -m eval.danlm.pure_arena duplicate` / `merge` / `compare` | The same deals against DanLM v1 on any platform: DanLM's weights run by our own code (`danlm/pure.py`), our engine as referee. `--deal-offset` and `merge` split the deals over machines; `compare` counts the legs that differ between two reports |
| `python -m eval.danlm.style_arena run` / `stats` | The batched DanLM evaluation for steered copies of one checkpoint (`steering.py`: a fixed direction added to the decision state, no weight change), with every move logged; `stats` prints strength, the paired difference from the unsteered arm and style counts |
| `python -m eval.lineage_eval` (`lineage_eval.py`) | Two greedy Borel policies on duplicate rounds. Add `--match-pairs N` for two full matches per seed, swapping teams |
| `python -m eval.export_actor TRAIN.pt OUT.actor.pt` | Export the Borel policy and its prediction heads from a trusted full or slim checkpoint |
| `python -m eval.ladder` | Level 2, no tribute, paired Botzone rules with a fixed partner or two copies. Local only |
| `python -m eval.paired A.json B.json` (`paired.py`) | Deal-by-deal difference of two DanLM, lineage or ladder reports with the same deal set and fixed seats |
| `python -m eval.history_frozen` (`history_frozen.py`) | A checkpoint against fixed history checkpoints listed in a `--freeze` JSON |

"Duplicate" means each deal is played twice with the teams swapping seats, so card luck
largely cancels. Duplicate reports, style comparisons and exploration audits draw bootstrap
samples in blocks of up to one million indices (at least one complete draw). This bounds
temporary arrays while preserving deal grouping, draw order and each statistic's weighting.

For the DanLM curve, use [the Linux evaluator](../docs/TRAINING.md#against-danlm-on-linux).
[The operator guide](../docs/TRAINING.md#9-evaluate) defines the shared deals and the Mac reference check.

## Local ladder

Run full panels on [approved evaluation hardware](../AGENTS.md#authorization-and-live-status)
from the project root. Use a checkpoint path, `greedy`, `random`, `danlm`
(DanLM v1 weights below) or `guandan-rl`. Omitting `--partner` gives the
candidate both team seats. To isolate one seat, keep the other three fixed.
A lineup using only `random` and `greedy` runs without PyTorch.
Each unit of `--deals` is a pair of rounds. The second round gets fresh
cards and the four players in reverse order starting at the opener, as in
[20 public replays](../docs/reports/botzone-pairs-2026-12-14.md). Seat 0
opens both rounds. Candidate seat `s = (seed + pair_index) % 4` becomes
`3 - s` in the second round. Only the finished scores use normalized
seats, with the candidate at 0 then 1 and partner at 2 then 3.
Both rounds start without prior memory. A positive,
zero or negative sum of net levels earns 1, 0.5 or 0 points. This estimates
pair performance against the specified seats. It cannot predict Elo.

Hold the seed and the other three seats fixed across candidates. Use
`--same-hands` for a separate control that repeats the hands and leader
while swapping teams. The comparison rejects mixed protocols. A failed
round stops the run.

```sh
for model in lemma theorem; do
    "$PY" -m eval.ladder --deals 2048 --seed 2026121801 --workers 3 \
        --candidate "$model.pt" --partner sketch.pt --opponents danlm guandan-rl \
        --output ".work/$model-pairs.json"
done
"$PY" -m eval.paired .work/theorem-pairs.json .work/lemma-pairs.json
```

To compare existing JSON reports, run `python -m eval.paired A.json B.json`
from the repository root with NumPy installed. To generate new ladder reports,
build the `gd` extension and set up the evaluation environment first.
The shared scoring functions live in [pair_stats.py](pair_stats.py).

For a release decision repeat with `--partner danlm --opponents guandan-rl sketch.pt`
and `--partner guandan-rl --opponents danlm sketch.pt`. Use the same seeds and
save each lineup separately. Combine them in the same order on both sides.

```sh
"$PY" -m eval.paired .work/theorem-pairs.json .work/lemma-pairs.json \
    --also .work/theorem-with-danlm.json .work/lemma-with-danlm.json \
    --also .work/theorem-with-rl.json .work/lemma-with-rl.json --seed 20261214 --samples 10000
```

Score each pair in each lineup first. Average the points over lineups at the
same index and resample the indices together. Three lineups of 2,048 pairs
still give 2,048 observations. On fresh deals the bootstrap preserves opening
seat counts when every seat has at least two pairs. Normal intervals and
standard errors are unstratified. Keep the single-lineup results to check
whether one partner accounts for most of the difference.

For [guandan-rl](https://github.com/wlx7/guandan-rl/tree/e1a27d889a5adc38bffab8321336998d18b9bdcd)
only, build a separate copy with Rust, maturin 1.x and the current Python
interpreter. Keep the dependency outside the training environment.

```sh
ext="$PWD/.work/external/guandan-rl-1.16.1"
git clone https://github.com/wlx7/guandan-rl "$ext"
git -C "$ext" checkout --detach e1a27d889a5adc38bffab8321336998d18b9bdcd
git -C "$ext" apply "$PWD/eval/guandan_rl.patch"
(cd "$ext" && maturin build --release --locked -i "$PY" -o wheels)
uv pip install --no-deps --target "$ext/isolated" "$ext"/wheels/*.whl
export PYTHONPATH="$ext/isolated:python:oracle:."
"$PY" -m pytest -q tests/test_ladder.py
```

The patch lets the upstream referee replay a low declaration of one or
two wilds. Upstream move generation and network weights stay unchanged.
`guandan_rl.py` reconstructs each input from public events and that seat's
own cards. The bundled file is named `guandan-medium.pt`, but its saved
configuration is `large` (768 hidden units, 384 LSTM units, four head
layers). This evaluation runs the network without search. If it requests
a natural straight flush as a plain straight, the adapter takes its next
highest legal score and records the deal index and count under
`masked_straights`. Every other unrecognized choice is an error. Run the
native replay tests with the patched package before comparing checkpoints.

## Inference and result files

`export_actor.py` verifies the exported policy before publishing without overwriting.
Keep the `.actor.pt` suffix. A relative symlink from an old evaluation path
also works with `load_policy`. Code needing the critic or optimizer must
use the original checkpoint. `history_policy.py` uses the weights-only reader for
actor files. For trusted training files the adapter maps the checkpoint on CPU
and builds only the actor. `checkpoint_id` identifies tensors for calibration.
`policy_id` also binds the model config, token schema, tribute and sampling mode.
For Borel 2, the policy loader removes the training-only critic prediction
head before computing the inference digest and exporting. NumPy Botzone
export rejects the grid.
Track the file digest separately. A matching ID does not authenticate a file.

`rerun` reads both training checkpoints and verified `.actor.pt` files. New exports
preserve `wild_usage` (older actor files default to `all`). New points store the model
digest, policy ID and wild-card setting for every seat. Continuations check those fields
and the ordered legal candidates before playing. Both `rerun` and `q_offline` require
zero-based choices within the legal list. Invalid indices leave the replay unchanged.
Older points can only verify the fields
they recorded and the candidate list.

The gd-refereed DanLM and V1T arenas pass their full legal list directly
to the opponent for scoring. Standalone callers can still use `decide(state)`.
Workers return the identity of the policy they played with each chunk.
The coordinator rejects inconsistent identities and needs no extra policy copy.
`inputs.py` checks for replacement of model files during evaluation.
`danlm/results.py` owns two-leg scores and validates the local deal indices.
For a split run, pass `merge --expected-deals N` with the planned total so a
missing last shard fails too. `pure_arena compare` may compare referees on the
same deals. Use `eval.paired` for strength differences with one referee, opponent,
engine, wild usage and deal hash. Its intervals cover duplicate rounds only.
`duplicate.summarize_match_pairs` resamples whole match seeds, preserving
both assignments. With just one seed it reports no interval.

## Policy specs (`eval.policies.load_policy`)

| Spec | Result |
|---|---|
| `random`, `greedy` | Scripted bots (the `styled:<name>` heuristic bots were removed on December 9, 2026) |
| `path/to/latest.pt` | A history Transformer, greedy. Includes Sketch, Lemma and Theorem |
| `sample:path.pt` | Sample from the trained distribution. Custom sampling temperatures are rejected |
| `tribute=learned:path.pt`, `tribute=heuristic:path.pt` | Who chooses tribute and back-tribute, overriding the checkpoint's `tribute_policy` (also the `tribute_policy=` argument of `load_policy` / `load_history_policy`); scripted bots refuse `learned` |
| `search:path.pt`, `search@unseen_threshold=30,trigger=hand:path.pt` | Search wrapper around that policy; keys are `eval.search.SearchConfig` fields. Values are read by the field's type: strings (`sampler=belief`, `selection`, `trigger`), `true`/`false` for booleans, otherwise numbers (a decimal point means float, else int; float fields also take `1e2`) |

## Shared libraries

| File | What it is |
|---|---|
| `__init__.py` | Package marker |
| `policies.py` | `Policy` interface, spec parsing, re-exports `model_digest` from `infra.model_identity` |
| `history_policy.py` | The Transformer adapter: keeps the public stream of a match, builds model inputs |
| `history_events.py` | Delivers every public engine action to history policies; resets streams. A double tribute or back-tribute is simultaneous: the first choice is held until the phase settles, as in `VecEnv` |
| `arena.py` | Duplicate rounds and full matches between two policies. The CLI runs greedy and random policies without PyTorch |
| `batched.py` | `VecEnv`-based batched evaluator (`arena.py` is the scalar reference) |
| `duplicate.py` | Fixed deals, duplicate scoring and paired bootstrap intervals. DanLM and offline Q runs share the tribute draw. Ordinary duplicates skip that draw |

## Search (experimental)

| File | What it is |
|---|---|
| `search.py` | `SearchPolicy`: samples hidden hands and rolls out candidate moves; CLI |
| `search_rollout.py` | Batched rollouts for greedy history policies |

## Historical evaluations

Use commit `95e8bd1` to reproduce the old MLP experiments (DMC, Stage A2 and Stage B),
including `train.policy`, `eval.arena --margin`, sampling temperatures,
`eval.tribute --agent/--opponent`, the old `history_frozen` kits and search audits
(`eval.search_sweep`, `eval.search_danlm_transfer`). It also contains the first national
competition adapters (`eval.ogd_ladder`) and `eval.ogd_adapter.trace_logger` /
`replay_diff`. Those require the original external sources, bots or saved traces.
Run the historical trace logger there with `OGD_ROOT` pointing to the OpenGuanDan
clone with its Java jar and `python -m eval.ogd_adapter.trace_logger --matches 1 --out PATH`.
It writes `match_00000.jsonl` in `PATH`, in the format of the
[recorded sample](../tests/fixtures/ogd_trace_sample.jsonl).
Keep the running checkout intact. For example, extract the historical source into an
empty directory and follow its build instructions with a matching Python environment.

```sh
old=$(mktemp -d)
git archive 95e8bd1 | tar -x -C "$old"
```

## Deployment (not evaluation): `botzone/`

A player for the Botzone platform, which has NumPy but cannot load the native engine or
a usable PyTorch. `pyengine.py` is therefore an **intentional duplicate** of parts of
the C++ rules, move generator and encoders, checked against `gd` by tests.
`numpy_actor.py` implements three architectures: the earlier single-reader actor, the
decoder actor of the Nov 30, 2026 run (Sketch: private trunk, multi-slot private decoder,
leaky units, hidden norms, masked observation, candidate afterstate and context), and,
since Dec 8, 2026, the Lemma/Theorem structure on top of it (candidate router, rank
frontend with the candidate rank readout, round summaries). `validate_architecture`
rejects anything else (a decoder without the private trunk or the reverse, a router or
rank frontend without the private trunk) both at export and at load; `tests/test_botzone.py` checks all three against the torch
actor, across several rounds for summary actors. `export.py --dtype float16` stores the
weights at half size; the actor widens each one to float32 when it is used. Search and
`IncrementalStream` refuse round-summary actors. A Botzone game is one deal, so a summary
actor sees an empty past (and, on a deal that opens with tribute, one empty summarized
round, as the torch reference does). See [action set and Botzone](../docs/topics/action-set-and-botzone.md).

Exports record the checkpoint filename and identity digest, omitting the local
directory. For a traditional single turn, keep the `.npz` file in `data/` and pass its
filename to `pack.py --weights-name`. The greedy player reads each tensor from
the open archive on demand. This saves process memory without changing the
export or the math. The file still counts against storage in full. Embedded
weights, `--keep-running` and `--search` load all tensors into memory. Direct
callers of `NumpyHistoryActor.load` own the lifetime of an open archive.

For Theorem, use `python -m eval.botzone.export CHECKPOINT OUT.npz --compact`
and build the bot from the same checkout. The export groups the four bytes of
each FP32 matrix element by position before ZIP compression. The player
restores the original bits one tensor at a time. Older players cannot read
these archives. The default FP32 and `--dtype float16` exports stay unchanged.
Check both the free space in Botzone user storage and the cold response
time on the platform before changing the ranked bot.

For unreliable uploads, `python -m eval.botzone.pack t36456.npz RELEASE/bot.py --split`
writes the greedy bot and eight balanced files in `RELEASE/data/`. Use a fresh
release directory. Upload those files individually under their original names
to Botzone user storage, then submit `bot.py` in traditional JSON mode. Keep the
same checkout and checkpoint for the whole set. The bot reads the files as one
archive without joining them in memory. This path supports greedy play only.

On Linux with Python 3.6 only, the single-file entry point selects the
OpenBLAS Haswell or SkylakeX kernel when every CPU advertises the required
instructions. Old wheels can otherwise select Prescott. Missing CPU flags
leave autodetection in place. An existing `OPENBLAS_CORETYPE` takes priority.
All products remain FP32. Different kernels may round differently, so check
the chosen actions across runtimes and the exact scores within each one.

| File | What it is |
|---|---|
| `botzone/__init__.py` | Package marker |
| `botzone/bot.py` | The bot: Botzone JSON protocol in and out; weights from `--weights` or `GZ_BOTZONE_WEIGHTS` |
| `botzone/protocol.py` | Card IDs, claims and request log. Empty opening padding gives no evidence for positional history. |
| `botzone/mirror.py` | Rebuilds the round from what one seat was told |
| `botzone/platform_state.py` | Physical card IDs for answers and replay |
| `botzone/pyengine.py` | Pure-Python rules and encoders |
| `botzone/numpy_actor.py` | NumPy forward pass of the actor |
| `botzone/search.py` | Deadline-bounded root search (NumPy only) |
| `botzone/export.py` | Checkpoint to `.npz` weights |
| `botzone/pack.py` | Builds the upload zip |
| `botzone/judge.py` | Local referee for testing bots with our engine |

## External opponents

Nothing from these projects is vendored. When comparing checkpoints against
V1T, keep the CPU, ONNX Runtime version and model file fixed.
See the [V1T reference checks](../tests/README.md#v1t-reference-checks).

| Files | What they are | Needs |
|---|---|---|
| `danlm/arena.py`, `danlm/batched_arena.py` | Lockstep arena with DanLM's engine as referee, and its batched version. `DANLM_SLOW_OBS=1` turns off the fast observation patch | DanLM checkout at `DANLM_ROOT` (default `.work/external/DanLM`) on macOS ARM64 with CPython 3.12: its engine ships only as such binaries |
| `danlm/__init__.py`, `danlm/bridge.py`, `danlm/fast_obs.py`, `danlm/platform.py` | Package notes; card and action conversion; faster replacement of one DanLM method; "can this host import DanLM" probe | the bridge and probe run without DanLM |
| `danlm/plays.py`, `danlm/player.py`, `danlm/rounds.py` | Shared play rows, full-mode candidate order and public round history. The deal generator serves all DanLM and V1T arenas. The round runner serves the two gd-refereed arenas | `gd` and NumPy for the players and round runner |
| `v1t/__init__.py`, `v1t/player.py`, `v1t/encoder.py`, `v1t/arena.py` | DanZero-V1T (DanLM's MLP reproduction of DanZero) without DanLM's binaries, our engine as referee; runs on Linux | The V1T player uses `gd`, NumPy, `onnxruntime` and the ONNX file (`--model`, `V1T_ONNX`, or the DanLM checkout). PyTorch is needed to run the Borel checkpoint in the arena |
| `danlm/verification.py` | Common action recording and discrepancy counts. Both verifiers omit incomplete rounds from replay fixtures when a decision has zero or multiple model calls | macOS DanLM |
| `v1t/verify.py` | Decision-for-decision check against the compiled agent | macOS DanLM |
| `danlm/pure.py`, `danlm/pure_arena.py` | DanLM v1 without DanLM's binaries (network, tokens and legal plays rebuilt; torch and numpy only), and its duplicate arena with our engine as referee; runs on Linux | DanLM v1's weight file (`DANLM_V1_WEIGHTS`, or a DanLM checkout at `DANLM_ROOT`) |
| `danlm/pure_verify.py` | Decision-for-decision check of `pure.py` against the compiled agent; `--fixture` records the rounds `tests/test_danlm_pure.py` replays | macOS DanLM |
| `ogd_adapter/__init__.py`, `ogd_adapter/bridge.py`, `ogd_adapter/normalize.py` | OpenGuanDan simulator adapter: locate the clone, map its actions to ours | clone at `OGD_ROOT` (required, no default); `normalize.py` is pure Python |
| `ogd_adapter/probe_rules.py` | Regenerate the [rule probes](../docs/ogd_parity_probes.md) with the required `--output` | clone and Java jar |

## Frozen Q variance audit

Run from the repository root with the training interpreter. Use the full
Borel 2 checkpoint or a slim checkpoint retaining its structured V critic.
The audit fits a fresh residual head with terminal round returns. It uses
all four sampling seats and the same candidate order as `q_offline`.
Each evaluation deal supplies one random decision and independent pairs
of continuations. The actor gradient is taken through every participating
parameter. Within a pair the expectation term of the current-action control
is constant and cancels. The result estimates conditional variance, averaged
over sampled states. It excludes between-state variance and PPO transforms.

```sh
export PYTHONPATH=python:oracle:. OMP_NUM_THREADS=1
python -m eval.q_cv_audit --tiny --fit-rounds 2 --calibration 2 --test 3 \
  --pairs 2 --reruns 2 --cost 0.05
python -m eval.q_cv_audit --checkpoint "$CKPT" --device cuda --fit-rounds 512 \
  --fit-epochs 25 --lr 3e-3 --fit-val-rounds 64 --rollout-batch 32 \
  --calibration 128 --test 256 --pairs 4 --reruns 8 --cost "$COST" --output audit.json
```

The default fits the training head for one epoch with shuffled AdamW batches
of 512 decisions and weight decay 1e-4. With validation deals (default 0),
the audit records MSE and residual standard deviation after each epoch and
restores the lowest-MSE epoch before calibration. Training end metrics use
the restored weights. For a capacity comparison repeat with
`--audit-deep-q --lr 1e-3`. Optionally add `--fit-unfreeze-last-block` to
adapt the last rank layer for Q while retaining the original V for targets
and gradient measurements. Neither option changes training checkpoints.

Set `COST` to the fractional change in wall time per learner sample from
matched runs. The default 0 assumes free controls, and 0.05 above is a
hypothetical smoke input. `cost_ratio` is (1 + cost) times the held-out
variance ratio. Values below 1 favor the controls under that assumption.
The 95% percentile interval resamples test deals with the fitted head and
coefficients held fixed. `d` uses the calibration optimum with future weight
in [0,1]. `bounded_d` also clips the fitted current coefficient to [0,1].
`unit_future_only_d` sets future weight 1 and current weight 0.
`future_only_d` and its interval use the future-only calibration coefficient
clipped to [0,1]. The unclamped joint coefficients are diagnostics only.
Gap means use absolute differences, the scale ratio divides the rerun mean
by the predicted mean, and sign accuracy excludes rerun gaps at or below
0.2 levels in magnitude. Rerun estimates include sampling noise.
The two rank correlations compare estimated advantages and within-state
action differences with independent multi-rollout estimates. Ties or
constant rankings can make these undefined (`null`).

## Diagnostics and one-off studies

`q_offline compare` with `--train` requires `--val` for early stopping. Use disjoint
deal seeds for train, validation and test. With only `--test` it evaluates the checkpoint
without fitting. For Borel 2 teaching checkpoints, both fresh critics train with
representation teaching disabled. The saved critic keeps its original configuration.
For VRPO checkpoints both `q_offline` and `exploration_audit critic`
compute state values from the full Q head and the probabilities the moving seat follows.
Use `q_offline check --no-critic-sign` for VRPO replay checks. The cross-seat sign check
requires values for seats that have no candidate distribution on that turn.

| File | What it is |
|---|---|
| `tribute.py` | `--checkpoint` compares learned and heuristic exchanges for the same history checkpoint on matched deals. Reports the partner single-tribute subgroup separately |
| `probes.py` | Small scripted legal-play scenarios used by `arena.py` |
| `q_cv_audit.py` | Frozen Q audit on a structured V checkpoint. Separate deals for fitting, calibration and test. Measures conditional full-actor gradient variance at sampled decisions and ranks legal actions against independent reruns. |
| `q_offline.py` | Offline check of Q-boosting and critic architectures against GAE on one checkpoint: `check` (reruns from a stored state change only the later draws; both teams' returns and the critic have the right sign), `collect` (rounds plus rerun truth points), `fit` (Q critic, flat MLP or structured), `evaluate` (estimators against the truth), `compare` (old vs fresh MLP vs 16-slot structured Critic and multiple GAE lambdas on the same data, reporting within-state variance, regression slope on rerun means, and Spearman/Pearson correlations with deal-level bootstrap intervals). Port of the October scripts removed in `53f0030`; see [the critic topic](../docs/topics/critic-and-advantage.md) |
| `rerun.py` | Checkpoint loading and CLI for the [in-memory runner](../train/rerun.py). Borel 2 reruns with a model and a move rule (`sample` or `greedy`) per seat. Each checkpoint is loaded once and decisions are batched per model. `record` plays matches and stores start points (full state, public stream, seat identities and rules, candidates, probabilities, original choice and later draws); `check` replays each point with its original draws; `expand` forces each candidate once and plays all seats greedily to the round end (`greedy_*` fields: the mover's team net levels and the difference to the highest-scored candidate); `resample` forces one candidate and follows the recorded seat rules K times (`resample_*` fields). With one model in all seats it makes `q_offline.Rerunner`'s choices. `SeatRerunner(prepare=False)` uses the given actors as they are (no device move or mode switch); the trainer's branch learning (`train/history_branch.py`) runs its branches this way. Plan: [brief, section 4](../docs/reports/borel2-components-brief-2026-12-16.md) |
| `exploration_audit.py` | Borel 2 exploration audit on top of `rerun.py`, four subcommands writing JSON with checkpoint identities, seed, arguments and source identity. `distribution`: top probability, mass outside the top three and the rank of sampled draws, by lead/follow, candidate count, own cards left and a seat near finishing, raw and with suit variants merged. `cost`: drawn candidate against the highest-scored one, both continued greedily, for hesitant, confident and random sampling points. `symmetry`: seat rotations and permutations of spades, clubs and diamonds, with self-checks (legal positions, one-to-one candidates, the inverse restores the round; exits 1 on a failed check). `critic`: critic value against the team round return by cards left (bias, MSE, calibration slope). Intervals resample whole deals. Plan: [brief, section 5](../docs/reports/borel2-components-brief-2026-12-16.md) |

`elo.py`, `history_entropy.py`, `private_attention_audit.py`, `tribute_review.py`, the
`danlm.arena diff` mode and the `arena.py --belief-logs` probe were removed on December 9,
2026; commit `d18381a` has them.
