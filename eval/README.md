# eval/: module map

Evaluation, shared playing code, the Botzone player and adapters to outside opponents.
Run modules from the repo root with `PYTHONPATH=python:oracle:.`; modules are called by
path from local kits, so do not rename them. `danlm.arena`, `danlm.batched_arena`
and `ogd_adapter.probe_rules` refuse to start without `--output`, so none of them can
write over a tracked file by default. Naming an existing file does overwrite it, except
through `scripts/eval_danlm.sh`, which refuses.

## Primary evaluation commands

For [Borel 3](borel3.py), `python -m eval.borel3 CHECKPOINT --deals N --seed SEED --output OUT.json`
compares 1 and 4 cycles by default. Set `--shallow` and `--deep` to change
the comparison. Only one seat changes depth. Its partner and both opponents
keep the shallow setting. Both assignments play the same deals and the
interval resamples complete deals. The separate `review` helper compares
play decisions only. It checks both exits for finite policy scores and
locks both choices before replaying disagreements with a common continuation
depth. Finish any simultaneous tribute or return before copying the table.

The scalar CPU path is the default. For a 64-slot actor, add `--batch-size N`
to process up to N independent deals at a time. Each uses three rounds. One
control round supplies both assignments because every seat runs the same
greedy shallow policy. The other two rounds change seat 0 and seat 1,
respectively. The evaluator keeps public history separate by round and
observer, and stops each decision at its own depth. Use `--device cuda` for
one CUDA device. Reduce N if a large opening move list exceeds memory.

The report's `evaluator` field records the device, precision, batch size and
number of scalar rechecks (`rescored_decisions`). For close scores the evaluator
reconstructs only the mover's public history at that seat's earlier query
boundaries, then scores the current hand at scalar shape. The margin is the
same as for [batched continuations](../train/README.md#borel-3-reference).
The guard reduces sensitivity to rounding. For equivalence checks compare
every leg's order, return and decision count, including the partial batch.

| Command | Use it to |
|---|---|
| `python -m eval.danlm.batched_arena duplicate` | Score a greedy Transformer checkpoint against DanLM, batched on `--device` (e.g. `mps`) |
| `python -m eval.danlm.arena duplicate` | The same protocol one decision at a time (CPU reference); accepts any policy spec |
| `python -m eval.danlm.pure_arena duplicate` / `merge` / `compare` | The same deals against DanLM v1 on any platform: DanLM's weights run by our own code (`danlm/pure.py`), our engine as referee. `--deal-offset` and `merge` split the deals over machines; `compare` counts the legs that differ between two reports |
| `python -m eval.danlm.style_arena run` / `stats` | The batched DanLM evaluation for steered copies of one checkpoint (`steering.py`: a fixed direction added to the decision state, no weight change), with every move logged; `stats` prints strength, the paired difference from the unsteered arm and style counts |
| `python -m eval.lineage_eval` (`lineage_eval.py`) | Two greedy Borel policies on duplicate rounds. Add `--match-pairs N` for two full matches per seed, swapping teams |
| `python -m eval.export_actor TRAIN.pt OUT.actor.pt` | Export the Borel policy and its prediction heads from a trusted full or slim checkpoint |
| `python -m eval.ladder` | Level 2, no tribute, paired Botzone rules with a fixed partner or two copies. Local only |
| `python -m eval.paired A.json B.json` (`paired.py`) | Compare two DanLM, lineage or ladder reports on the same deals. Add `--matches` for full matches in lineage reports |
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
The reader also accepts individual `.json.gz` reports. The shared scoring
functions live in [pair_stats.py](pair_stats.py).

For two `eval.lineage_eval` reports run with `--match-pairs N` against the
same baseline and engine, compare wins from 2 through A separately.

```sh
python -m eval.paired A.json B.json --matches --output match-diff.json
```

The reader checks the two team assignments and winners for each engine seed,
then resamples whole seeds. All four outcomes for a seed stay together. The
reported difference is A's win rate minus B's. It requires the same seed range
and at least two seeds. The single-round deals can differ. Older reports
without an explicit pair count cannot reveal a tail missing from both runs.

For greedy Borel checkpoints and the scripted `greedy` player, add
`--batch-size 64 --device cuda` to `eval.ladder` to play up to 64 pairs
per wave in one process. The device defaults to CPU. Each leg has a separate
public history and each model its own incremental cache. Actual seats rotate
before play. Scores rotate back only after settlement. Batched and scalar
floating point can differ on close choices. Use the default scalar backend
for `random`, DanLM or guandan-rl. Both backends support `--same-hands`.

The batched evaluator limits wide greedy CPU forwards (`private_hidden`)
to 8,192 candidates at a time. An individual decision with more legal moves
runs alone and keeps every move. A wave still contains the requested deals
and the same public streams. The runner copies selected VecEnv rows into
the actor's input one block at a time. The engine's original encoded moves
and the history cache still grow with the batch size. Sampling and
accelerator forwards keep their original grouping.

The paired reader checks both legs against finishing order for lineage,
ladder and current pure DanLM reports. Older DanLM and lockstep reports
retain only the winner and reward, so it checks that their signs agree.
Keep the full report, including the deal hash,
opponent identifiers and engine digest. Older lineage reports that predate
engine and policy identifiers need matching evaluator source hashes and
baseline file hashes. Pure DanLM reports need the opponent weight digest.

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
head before computing the inference digest and exporting. The Botzone
export includes the grid and omits all training heads.
Track the file digest separately. A matching ID does not authenticate a file.

`rerun` reads both training checkpoints and verified `.actor.pt` files. New exports
preserve `wild_usage` (older actor files default to `all`). New points store the model
digest, policy ID and wild-card setting for every seat. Continuations check those fields
and the ordered legal candidates before playing. Both `rerun` and `q_offline` require
zero-based choices within the legal list. Invalid indices leave the replay unchanged.
Older points can only verify the fields
they recorded and the candidate list.

The Linux DanLM arena (`eval.danlm.pure_arena duplicate`) runs one leg at a
time by default. For greedy CPU Borel checkpoints, `--batch-size 8` groups up
to eight duplicate deals (sixteen legs) **per worker**. Each leg has a
separate public history, incremental cache and DanLM player state. Only
Borel play decisions are batched. Exchanges and DanLM still run one at a
time. Memory grows with the group size and worker count. The report records
the batch size and cache setting under `evaluator`. Use the same settings
on every shard. As with the ladder, near ties can change with batch shape.

The worker records its CPU architecture, Python, NumPy, PyTorch and
floating-point settings in `evaluator.cpu_runtime`. `MKL_CBWR` is the
requested environment setting. The report cannot identify the kernel
used for a given operation. When merging, only settings shared across all
shards appear in `evaluator`. Inspect `shards[i].evaluator` for differences.
Older reports may lack these fields.

`--danlm-cache` works independently of `--batch-size` and defaults to off.
During play it encodes only the new public tokens when a seat sees the
same prefix. Each seat has a different relative numbering and its own
attention cache. New rounds reset it. Tribute, hands and legal plays
always use fresh inputs. A small gap between the two highest scores
triggers full recomputation of that decision. This reduces sensitivity to
rounding without guaranteeing identical choices. Keep this flag fixed
across shards and strength comparisons. Use `pure_arena compare` to check
the cached and uncached versions on the same deals.

The gd-refereed DanLM and V1T arenas pass their full legal list directly
to the opponent for scoring. Standalone callers can still use `decide(state)`.
Workers return the identity of the policy they played with each chunk.
The coordinator rejects inconsistent identities and needs no extra policy copy.
`inputs.py` checks for replacement of model files during evaluation.
`danlm/results.py` owns two-leg scores and validates the local deal indices.
A pure wild single or pair declared below the level rank keeps its declared
power. New DanLM reports count those choices per leg under `danlm_declared_wild`
separately from rule disagreements. Old aggregate zeroes could miss such plays.
New pure DanLM reports also retain all four seats in each leg's `finish_order`.
Use a consistent format for both fields across shards.

For an auditable run add `--record-actions` to `duplicate` on every shard.
Each leg then includes `action_indices` in play order, including exchanges
and forced passes. Each index belongs to the mover's engine list at that
turn (canonical for Borel, full for DanLM). The default omits the list.
Keep the engine digest and seed with it. With the same engine build, you
can check a whole report or inspect both legs of a single deal without
loading any model weights.

```sh
"$PY" -m eval.danlm.pure_arena replay run.json
"$PY" -m eval.danlm.pure_arena replay run.json --deal 0
"$PY" -m eval.danlm.pure_arena compare run.json other.json
```

Deal, leg and step numbers start at zero. Within a shard, deal numbers
start at its own first deal. `compare` reports the first differing step
of up to 20 legs under `action_indices`, even if the rewards agree.
Check `legs_compared` there before interpreting a zero difference. The
indices are comparable only when both reports recorded them with the
same engine. Replay checks the chosen actions and settlement. It cannot
recover scores for unchosen moves or certify which model made a choice.

For a split run, pass `merge --expected-deals N` with the planned total so a
missing last shard fails too. `pure_arena compare` may compare referees on the
same deals. Use `eval.paired` for strength differences with one referee, opponent,
engine, wild usage and deal hash. Its default intervals cover duplicate rounds.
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

Search defaults to uniform redeals. With a belief head, `sampler=belief`
draws one card at a time. `sampler=conditional` weights each complete deal
by the product of its per-card probabilities, accounting for seat sizes
and public transfers. Both accept `belief_floor` (uniform mixture, default
zero). The latter takes more time per world. Check completed worlds and
fallbacks at the intended time budget. See [the sampler API](../docs/PY_API.md#object-api-used-by-training).
For example, `python -m eval.search --checkpoint actor.pt --sampler conditional`
runs a small duplicate evaluation. This setting does not affect Botzone or training.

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

On greedy history policies, `--rollout-batch-size N` batches continuations
to the end of the current round. Add `--rollout-kv-cache` to encode only new
public events in each branch. For actors with [round summaries](../train/README.md#round-summaries)
the branches share the root's completed-round summaries. As with other batched
evaluations, FP32 rounding can change close choices. Both flags default off.

For history policies, `--top-actions 3` keeps the policy's move and up to two
alternatives with the highest probabilities. The default (`0`) uses
`--max-actions` to cap the list, sampling alternatives at random. The policy
choice, ranking and optional belief share a single forward pass. The search
timer starts after that pass. Only deals where every candidate finished count
toward `--min-worlds`. If too few finish, the policy's move stands.

To compare up to three moves on four shared redeals with a belief head:

```sh
python -m eval.search --checkpoint actor.pt --unseen-threshold 8 \
    --top-actions 3 --sampler conditional --min-worlds 4 --max-worlds 4 \
    --rollout-batch-size 12 --rollout-kv-cache --max-rollout-steps 0 \
    --selection mean --value-margin 0 --output search.json
```

This probe searches every eligible turn for the wrapped policy. A benchmark
that changes only one move per round answers a different question.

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
`numpy_actor.py` supports the earlier single-reader actor, Sketch's private trunk and
decoder, the Lemma/Theorem router, rank frontend and round summaries, and the Borel 2
belief grid. The grid reads the same public memory as the decoder. Its 60 seat/rank
cells and eight readers belong to one decision. Pass the context returned by
`decision` directly to `candidate_logits` as `rank_tokens`. The four router rounds
read the grid, review seat histories as configured and write back between rounds.
Use the matching player and weights together. Older players reject grid exports.

`validate_architecture` checks dependencies at export and load. Borel 3 is unsupported.
`tests/test_botzone.py` checks the NumPy and torch scores, including multiple rounds
for summary actors and repeated use of one grid context. `export.py --dtype float16` stores the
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

Theorem needs a smaller archive than plain FP32 for a 256 MiB account.
Choose one lossless format and rebuild the bot from the same checkout.

- `python -m eval.botzone.export CHECKPOINT OUT.npz --compact` groups the
  four bytes of each FP32 matrix element by position before ZIP compression.
  This uses the least storage of the two formats on u68722.
- `--packed` trades some space for faster cold reads. For large matrices it
  stores the three lower bytes and a four-bit index into the 16 most common
  high bytes. Rare bytes are stored with their positions. Small tensors and
  matrices that would grow stay in plain FP32.

Both formats restore the original bits one tensor at a time. Players built
before the corresponding reader was added cannot read these archives.
The default FP32 and `--dtype float16` exports stay unchanged.
Check both the free space in Botzone user storage and the cold response
time on the platform before changing the ranked bot.

For unreliable uploads, `python -m eval.botzone.pack t36456.npz RELEASE/bot.py --split`
writes the greedy bot and eight balanced files in `RELEASE/data/`. Use a fresh
release directory. Upload those files individually under their original names
to Botzone user storage, then submit `bot.py` in traditional JSON mode. Keep the
same checkout and checkpoint for the whole set. The bot reads the files as one
archive without joining them in memory. The parts preserve the compression of
the export. Plain FP32 avoids decompression at the cost of larger uploads.
Use `--compact` at export to save storage. The split reader reuses identical
NPY 1.0 headers and checks the ZIP checksum on every tensor read. Other NPY
versions use the ordinary NumPy loader. Repeated candidate blocks reuse the
action tower and one-dimensional router weights. Large router matrices are
still loaded on demand. This path supports greedy play only.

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
| `botzone/judge.py` | Local referee for testing bots with our engine. Each six-game block covers all three openings on both sides. Double anti-tribute hides the holder split as on the platform |

## External opponents

Nothing from these projects is vendored. When comparing checkpoints against
V1T, keep the CPU, ONNX Runtime version and model file fixed.
See the [V1T reference checks](../tests/README.md#v1t-reference-checks).
Arena outputs include `v1t_runtime` (ONNX Runtime version, system, CPU architecture,
provider and numerical settings). In the [December 26 replay](../docs/reports/recheck-2026-12-26.md#跨平台评测)
even the same model and runtime gave different native choices on two CPUs.
The optional `python -m eval.v1t.arena --portable` mode enabled the x86-64
quantization precision rewrite or disabled arm64 graph fusion. These settings
agreed on the four recorded rounds with ONNX Runtime 1.30.0. Run the portable
score test on each new machine before comparing results. Keep this control
separate from native evaluations, including historical Mac scores.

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
| `ogd_adapter/probe_rules.py` | Regenerate the [rule probes](../docs/OGD_PARITY_PROBES.md) with the required `--output` | clone and Java jar |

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
| `q_offline.py` | Offline check of Q-boosting and critic architectures against GAE on one checkpoint: `check` (reruns from a stored state change only the later draws; both teams' returns and the critic have the right sign), `collect` (rounds plus rerun truth points), `fit` (Q critic, flat MLP or structured), `evaluate` (estimators against the truth), `compare` (old vs fresh MLP vs 16-slot structured Critic and multiple GAE lambdas on the same data, reporting within-state variance, regression slope on rerun means, and Spearman/Pearson correlations with deal-level bootstrap intervals). Port of the October scripts removed in `53f0030`; see [the critic topic](../docs/topics/critic-and-advantage.md) |
| `rerun.py` | Checkpoint loading and CLI for the [in-memory runner](../train/rerun.py). Borel 2 reruns with a model and a move rule (`sample` or `greedy`) per seat. Each checkpoint is loaded once and decisions are batched per model. `record` plays matches and stores start points (full state, public stream, seat identities and rules, candidates, probabilities, original choice and later draws); `check` replays each point with its original draws; `expand` forces each candidate once and plays all seats greedily to the round end (`greedy_*` fields: the mover's team net levels and the difference to the highest-scored candidate); `resample` forces one candidate and follows the recorded seat rules K times (`resample_*` fields). With one model in all seats it makes `q_offline.Rerunner`'s choices. `SeatRerunner(prepare=False)` uses the given actors as they are (no device move or mode switch); the trainer's branch learning (`train/history_branch.py`) runs its branches this way. Plan: [brief, section 4](../docs/reports/borel2-components-brief-2026-12-16.md) |
| `exploration_audit.py` | Borel 2 exploration audit on top of `rerun.py`, four subcommands writing JSON with checkpoint identities, seed, arguments and source identity. `distribution`: top probability, mass outside the top three and the rank of sampled draws, by lead/follow, candidate count, own cards left and a seat near finishing, raw and with suit variants merged. `cost`: drawn candidate against the highest-scored one, both continued greedily, for hesitant, confident and random sampling points. `symmetry`: seat rotations and permutations of spades, clubs and diamonds, with self-checks (legal positions, one-to-one candidates, the inverse restores the round; exits 1 on a failed check). `critic`: critic value against the team round return by cards left (bias, MSE, calibration slope). Intervals resample whole deals. Plan: [brief, section 5](../docs/reports/borel2-components-brief-2026-12-16.md) |

`elo.py`, `history_entropy.py`, `private_attention_audit.py`, `tribute_review.py`, the
`danlm.arena diff` mode and the `arena.py --belief-logs` probe were removed on December 9,
2026; commit `d18381a` has them.

## Model soup

From the repository root, choose a fresh output name and run:

```sh
python scripts/average_checkpoints.py --auto-recent 2 --live-dir "$LIVE" \
    --output soup.pt --print-eval-commands
```

Set `LIVE` to the directory containing `u<update>/policy.pt`. The script sorts by
numeric update, checks the selected files against their saved progress and
averages them uniformly. Use `--weight-scheme linear` to give later inputs
more weight, or pass explicit paths in order with `--weights 1 3` instead of
automatic selection. The last input supplies config and progress.

For Borel 2, the printed commands compare the soup with the newest single
policy on duplicate deals and run the standard DanLM evaluation. Run them
separately on approved hardware with the usual evaluator environment.
Keep `soup.soup.json` with `soup.pt` for source updates, normalized weights and
SHA-256 hashes. The checkpoint works with the ladder and Botzone exporter
and cannot resume training. Exporting it leaves the live policies unchanged.
