# eval/: module map

Evaluation, shared playing code, the Botzone player and adapters to outside opponents.
Run modules from the repo root with `PYTHONPATH=python:oracle:.`; modules are called by
path from local kits, so do not rename them. `danlm.arena`, `danlm.batched_arena`
and `ogd_adapter.probe_rules` refuse to start without `--output`, so none of them can
write over a tracked file by default. Naming an existing file does overwrite it, except
through `scripts/eval_danlm.sh`, which refuses.

## Primary evaluation commands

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
| `python -m eval.history_frozen` (`history_frozen.py`) | A checkpoint against the frozen old MLPs listed in a `--freeze` JSON |

"Duplicate" means each deal is played twice with the teams swapping seats, so card luck
largely cancels.

**Standard measuring stick** (as used by the newest local kits): DanLM v1, duplicate
deals, `--seed 2026111001 --tribute-fraction 0.5`, greedy play; 20,000 deals for a full
comparison, the first 4,000 for a quick curve point.
[docs/TRAINING.md](../docs/TRAINING.md#9-evaluate) owns the exact command;
`scripts/eval_danlm.sh` ([scripts/](../scripts/README.md)) runs it for one checkpoint.

## Local ladder

Run from the project root. Use a checkpoint path, `greedy`, `random`, `danlm`
(DanLM v1 weights below) or `guandan-rl`. Omitting `--partner` gives the
candidate both team seats. To isolate one seat, keep the other three fixed.
The candidate sits at 0 then 1, partner at 2 then 3. Each leg starts fresh.
The sign of the two legs' total levels determines one win (1), draw (0.5)
or loss (0). Pair scores are not Elo ratings. A failed deal stops the run.

```sh
for model in lemma theorem; do
    "$PY" -m eval.ladder --deals 2048 --seed 2026121401 --workers 3 \
        --candidate "$model.pt" --partner sketch.pt --opponents danlm guandan-rl \
        --output ".work/$model-pairs.json"
done
"$PY" -m eval.paired .work/theorem-pairs.json .work/lemma-pairs.json
```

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
own cards. It runs the bundled medium network without search. If it requests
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
Track the file digest separately. A matching ID does not authenticate a file.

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
| `path/to/latest.pt` | The checkpoint, greedy; the saved stage picks the loader (MLP or history Transformer) |
| `sample:path.pt` | Sample from the policy. `sample=0.5:path.pt` sets a temperature for MLP checkpoints only; a Transformer checkpoint rejects it |
| `tribute=learned:path.pt`, `tribute=heuristic:path.pt` | Who chooses tribute and back-tribute, overriding the checkpoint's `tribute_policy` (also the `tribute_policy=` argument of `load_policy` / `load_history_policy`); scripted bots refuse `learned` |
| `search:path.pt`, `search@unseen_threshold=30,trigger=hand:path.pt` | Search wrapper around that policy; keys are `eval.search.SearchConfig` fields. Values are read by the field's type: strings (`sampler=belief`, `selection`, `trigger`), `true`/`false` for booleans, otherwise numbers (a decimal point means float, else int; float fields also take `1e2`) |

## Shared libraries

| File | What it is |
|---|---|
| `__init__.py` | Package marker |
| `policies.py` | `Policy` interface, spec parsing, loader dispatch, re-exports `model_digest` from `infra.model_identity` |
| `history_policy.py` | The Transformer adapter: keeps the public stream of a match, builds model inputs |
| `history_events.py` | Delivers every public engine action to history policies; resets streams. A double tribute or back-tribute is simultaneous: the first choice is held until the phase settles, as in `VecEnv` |
| `arena.py` | Duplicate rounds and full matches between two policies; also a CLI |
| `batched.py` | `VecEnv`-based batched evaluator (`arena.py` is the scalar reference) |
| `duplicate.py` | Fixed deals, duplicate scoring, paired bootstrap intervals |

## Search (experimental)

| File | What it is |
|---|---|
| `search.py` | `SearchPolicy`: samples hidden hands and rolls out candidate moves; CLI |
| `search_rollout.py` | Batched rollouts for greedy history policies |
| `search_sweep.py` | Compares search configurations on matched deals |
| `search_danlm_transfer.py` | One-off audit: an old MLP (B11) with and without search against DanLM |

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

| File | What it is |
|---|---|
| `botzone/__init__.py` | Package marker |
| `botzone/bot.py` | The bot: Botzone JSON protocol in and out; weights from `--weights` or `GZ_BOTZONE_WEIGHTS` |
| `botzone/protocol.py` | Card IDs, claims, request log |
| `botzone/mirror.py` | Rebuilds the round from what one seat was told |
| `botzone/platform_state.py` | Physical card IDs for answers and replay |
| `botzone/pyengine.py` | Pure-Python rules and encoders |
| `botzone/numpy_actor.py` | NumPy forward pass of the actor |
| `botzone/search.py` | Deadline-bounded root search (NumPy only) |
| `botzone/export.py` | Checkpoint to `.npz` weights |
| `botzone/pack.py` | Builds the upload zip |
| `botzone/judge.py` | Local referee for testing bots with our engine |

## External opponents

Nothing from these projects is vendored.

| Files | What they are | Needs |
|---|---|---|
| `danlm/arena.py`, `danlm/batched_arena.py` | Lockstep arena with DanLM's engine as referee, and its batched version. `DANLM_SLOW_OBS=1` turns off the fast observation patch | DanLM checkout at `DANLM_ROOT` (default `.work/external/DanLM`) on macOS ARM64 with CPython 3.12: its engine ships only as such binaries |
| `danlm/__init__.py`, `danlm/bridge.py`, `danlm/fast_obs.py`, `danlm/platform.py` | Package notes; card and action conversion; faster replacement of one DanLM method; "can this host import DanLM" probe | the bridge and probe run without DanLM |
| `v1t/__init__.py`, `v1t/player.py`, `v1t/encoder.py`, `v1t/arena.py` | DanZero-V1T (DanLM's MLP reproduction of DanZero) without DanLM's binaries, our engine as referee; runs on Linux | `onnxruntime` and the V1T ONNX file (`--model`, `V1T_ONNX`, or the DanLM checkout) |
| `v1t/verify.py` | Decision-for-decision check against the compiled agent | macOS DanLM |
| `danlm/pure.py`, `danlm/pure_arena.py` | DanLM v1 without DanLM's binaries (network, tokens and legal plays rebuilt; torch and numpy only), and its duplicate arena with our engine as referee; runs on Linux | DanLM v1's weight file (`DANLM_V1_WEIGHTS`, or a DanLM checkout at `DANLM_ROOT`) |
| `danlm/pure_verify.py` | Decision-for-decision check of `pure.py` against the compiled agent; `--fixture` records the rounds `tests/test_danlm_pure.py` replays | macOS DanLM |
| `ogd_adapter/__init__.py`, `ogd_adapter/bridge.py`, `ogd_adapter/normalize.py` | OpenGuanDan simulator adapter: locate the clone, map its actions to ours | clone at `OGD_ROOT` (required, no default); `normalize.py` is pure Python |
| `ogd_adapter/trace_logger.py`, `ogd_adapter/replay_diff.py`, `ogd_adapter/probe_rules.py` | Record random matches (default directory from `OGD_TRACES`); replay a trace through our engine; rule probes written to the required `--output` (the tracked record is `docs/ogd_parity_probes.md`; name it to regenerate it) | clone and its Java jar (replaying needs only a trace) |
| `ogd_ladder/__init__.py`, `ogd_ladder/ladder.py`, `ogd_ladder/ours.py`, `ogd_ladder/bots.py`, `ogd_ladder/bot_host.py` | Match ladder against the bots of the 1st National Guandan AI competition: CLI, our seats through a `gd` mirror, seat agents, per-bot subprocess | `OGD_ROOT`; bots at `BOTS_ROOT` (default `.work/external/DanLM/baselines`) |
| `ogd_ladder/glue/*.py` | One adapter per competition bot, loaded by name, plus `__init__.py` and `_compat.py` | the bot's sources |

## Diagnostics and one-off studies

| File | What it is |
|---|---|
| `tribute.py` | Learned against heuristic tribute on paired deals: `--checkpoint` compares a history checkpoint with itself (learned vs heuristic exchanges), `--agent`/`--opponent` the old Stage A2 MLP pair; reports the partner single-tribute subgroup separately |
| `probes.py` | Small scripted legal-play scenarios used by `arena.py` |
| `q_offline.py` | Offline check of Q-boosting against GAE on one checkpoint: `check` (reruns from a stored state change only the later draws; both teams' returns and the critic have the right sign), `collect` (rounds plus rerun truth points), `fit` (Q critic), `evaluate` (estimators against the truth). Port of the October scripts removed in `53f0030`; see [the critic topic](../docs/topics/critic-and-advantage.md) |

`elo.py`, `history_entropy.py`, `private_attention_audit.py`, `tribute_review.py`, the
`danlm.arena diff` mode and the `arena.py --belief-logs` probe were removed on December 9,
2026; commit `d18381a` has them.
