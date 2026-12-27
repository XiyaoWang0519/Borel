# GuanZero agent instructions

Shared instructions for Codex, Antigravity, and Claude Code. Codex and
Antigravity read this file directly; Claude Code imports it from `CLAUDE.md`.
Maintain project instructions here, not in separate copies. Updated December 27,
2026.

## Start here

1. Read [docs/STATUS.md](docs/STATUS.md) when the task depends on training,
   evaluation results, project direction, or running jobs. For a local fix
   or review, start with the relevant code, tests, and directory README.
2. Use [docs/README.md](docs/README.md) to pick only the documents the task
   needs. For "what do we know about X", read the topic page in
   [docs/topics/](docs/topics/) before opening dated reports;
   [docs/reports/README.md](docs/reports/README.md) indexes the evidence.
3. Read the README of the directory you will change (`train/`, `eval/`,
   `tests/`, `bench/`, `scripts/`), then the owning code and tests, and
   `git status --short`, before changing behavior. Reports establish what was
   measured at that time; they do not prove current implementation or a
   running job's state.

## Keeping checkouts in sync

- Before editing, check `git status -sb` and fetch the upstream. On a clean
  `main` that is only behind, fast-forward with `git merge --ff-only @{u}`
  when no running task needs the checkout to stay fixed.
- Prefer a separate worktree for concurrent changes. Preserve other people's
  and agents' edits, staged files and commits. Never force-push, reset or
  stash someone else's work to make synchronization succeed.
- After the checks below pass, commit completed changes in focused batches
  and push the task branch to its remote. Review the outgoing commits and
  include only this task's work. Respect review-only, local-only and other
  owner instructions. If synchronization is blocked, report what remains.

## Current model route and authority

**GuanZero** is the project and rules engine; **Borel** is the model family
(named after Émile Borel). Tiers follow a mathematical ladder: **Borel 1
Sketch** (lightweight, 6.9M policy, started Nov 30 and finished Dec 5 `u36000`), **Borel 1
Lemma** (workhorse, 43.3M total, old codename `B+`), and **Borel 1 Theorem**
(flagship, 92.2M total, old codename `C`). Internal directory, module, run-id and
CLI flag names stay unchanged for compatibility. In conversation and in
living documents, call them Sketch, Lemma and Theorem only (the owner's
decision, December 8, 2026); do not say B+, C, C tier or Route A, which the
owner finds confusing. Old codenames survive only inside identifiers such as
run ids and paths, and in dated reports. Name the round-summary technique
"每局摘要" in Chinese.

The baseline is a history Transformer trained from random initialization by
self-play RL. Existing MLP players are evaluation-only: no weight/critic
transfer, imitation, old replay, MLP training opponents/partners,
frozen-reference filtering or MLP-reference KL. The boundary is about where
knowledge comes from: nothing learned or written outside the lineage (MLP
players, DanLM, human games, hand-written play strategies) enters training.
Training populations use current/past Transformer versions and declared
variants derived only from them (a different move-selection rule, a fixed
direction added to the internal state); tribute-only heuristics are declared.
Public actor inputs and caches must not contain opponent-private information.

[DESIGN.md](docs/DESIGN.md) defines the research boundary and describes the
model that is trained today; [TRAINING.md](docs/TRAINING.md) is the operator
guide (environment, live recipe, cluster, checkpoints, evaluation). Dated
proposals record possible work. Use actual owner approval to establish launch
and compute authorization, and apply any approved research exception only
within its recorded scope.

## Authorization and live status

- Carry authorized work through implementation, verification, and any approved
  rollout. Use the owner's current instructions and existing authorization.
  Once a run is approved, submit it, monitor it, and handle ordinary continuation
  and recovery within the approved objective, configuration, resources, and
  budget. Proceed without asking again for steps the approval already covers.
- Keep checks on the owner's Mac short and light across all concurrent jobs.
  Run bulk evaluations on separate approved compute. Ask before borrowing
  training credit, even when the account has a positive balance.
- On the owner's Mac, limit local evaluations to **2 CPU workers and 1 MPS
  worker** in total across all concurrent jobs, worktrees, and sessions of
  Codex and Claude Code. Before starting or expanding an evaluation, check
  active workers and use only the remaining capacity. Queue excess work until
  slots are free. Count subprocesses launched by scripts toward these limits.
- Get explicit authorization for a new cluster submission outside an approved
  run, a new long training run, a new rental, an increase in resources or
  budget beyond the approved scope, a change to the research boundary, or a
  destructive or otherwise irreversible action. Delete from `.work/` only with explicit authorization
  for the files in scope. Preserve checkpoints and ongoing work during recovery.
- Check live state when the task depends on it. Use the run's read-only status
  tools at appropriate intervals for monitoring. Never contact the cluster in a
  retry loop because it bans addresses. If live state is unavailable,
  give the last verified time and evidence, then continue work that can be done
  independently. Defer only actions that require the missing state, such as
  resubmitting a job when you cannot establish whether it is already active.

## Working with the owner

- The owner directs the project through agents and reads Chinese. Explain in
  plain words; define a term the first time or use
  [GLOSSARY.md](docs/GLOSSARY.md). Report times in America/Toronto.
- `docs/STATUS.md`, `docs/GLOSSARY.md`, `docs/topics/` and the report index
  are plain Chinese. Technical guides, code comments and directory READMEs
  are English.
- In reports and when quoting a result, state what was measured, with its
  interval, separately from what is inferred. Do not call a curve flat or
  rising unless the measurement error allows it.
- That rule is for results, not for decisions. Compute is limited and most
  reasonable inferences will never get their own training run. In
  conversation, give a recommendation and act on it; do not attach "this is
  inferred, not measured" or a list of small risks to every step. Mention a
  risk only when it would change the decision.
- When the owner asks to analyze a model's playing ability or what a checkpoint
  learned, still do the quantitative and causal analysis behind the scenes (and
  record exact figures and intervals in reports or data files), but in
  conversation do not dump walls of win rates, level deltas, percentages, or
  confidence intervals. Explain in plain Guandan terms what playing habits
  changed relative to earlier checkpoints and why those changes work better (or
  where they fall short); bring up raw numbers only if the owner asks for them.

## Layout

| Path | What |
|---|---|
| `cpp/include/gd/`, `cpp/src/` | `gd_core`, the C++20 rules engine; `cpp/tests/` unit tests, `cpp/fuzz/` fuzzer |
| `python/` | pybind11 bindings, module `gd._gd_core` |
| `oracle/` | `gd_reference.py`, the independent Python rules oracle. Test only. |
| `train/` | history-Transformer self-play PPO trainer and checkpoint readers ([map](train/README.md)) |
| `eval/` | evaluators, search, external opponents, the Botzone player ([map](eval/README.md)) |
| `play/` | browser table to play a full match against a model ([README](play/README.md)) |
| `infra/` | source/engine identity hashing, model identity digest, node-local checks, CPU budget |
| `bench/` | throughput benchmarks ([list](bench/README.md)) |
| `scripts/` | `check.sh`, the standard DanLM evaluation, slim checkpoint copies, docs checker, cluster staging helpers ([list](scripts/README.md)) |
| `tests/` | pytest suites, including the oracle cross-checks ([map](tests/README.md)) |
| `docs/` | living guides, `topics/` summaries, `reports/` dated evidence, `archive/` historical trackers ([map](docs/README.md)) |
| `.work/` | ignored local evidence: checkpoints, run kits, and the Python environment for this checkout |

## Build and test

There is no `.venv` in this checkout. The working environment is
`.work/external/danlm-venv` (Python 3.12); the scripts find it by themselves,
or set `PY` to another interpreter.

```sh
./scripts/check.sh          # local checks before a code commit, two pytest workers
./scripts/check.sh --full   # optional local reproduction of the full test suite
./scripts/check.sh --pytest tests/test_engine_digest.py  # focused iteration

# Individual steps:
PY=$PWD/.work/external/danlm-venv/bin/python
export PYTHONPATH=python:oracle:.
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$PY
cmake --build build -j
./build/cpp/tests/gd_tests                    # C++ unit tests
$PY -m pytest -q tests/test_history_population.py  # example of a targeted check
$PY scripts/check_docs.py                     # Markdown links, report index
```

Run Python commands from the repository root. For model imports such as
`train.history_model`, use the paths above and build this checkout's `gd`
extension with the same interpreter. Comparing saved reports with
`python -m eval.paired A.json B.json` needs only NumPy.

Choose affected cases using the diff and [test map](tests/README.md). In a linked
Git worktree, `--pytest` finds the primary checkout's interpreter, builds this
tree's extension and runs just the named tests. Keep the tree stable during a
run. Trainer tests check source identity on resume. A plain copy without Git
metadata or a verified source manifest cannot reproduce that check. HTTP and
distributed tests need loopback sockets. If the sandbox blocks them, rerun the
affected cases with loopback access and keep the original assertions.

Before committing code, tests, scripts or build files, run `./scripts/check.sh`
and any tests relevant to this change that the [local selection](scripts/check.sh)
does not cover. Include new or modified tests. For shared paths such as the
engine, model forward pass, rollout and config, check affected callers too.
Leave the full suite to CI. For documentation-only changes (Markdown, report
data and figures), run only `$PY scripts/check_docs.py`.

Local and full modes run the C++ unit tests, the independent oracle, two fuzz drivers
and the docs check. The local selection runs 2,000 rounds per driver. The
full suite runs 20,000 per driver and uses up to 8 pytest workers on the
owner's Mac. `PYTEST_WORKERS` overrides the pytest worker count.

Always pass `-DPython_EXECUTABLE` on a fresh configure: CMake otherwise picks
a system Python that lacks torch and builds an extension the environment
cannot import. About 230 tests skip on the Mac because they need CUDA or
Linux; a green local run says nothing about the CUDA paths. CI adds Linux
sanitizers. Details and
how to recreate the environment: [TRAINING.md](docs/TRAINING.md).

Sanitizer build. `-DGD_SANITIZE=ON` is address plus undefined; the variable
also takes an explicit `-fsanitize` list. Keep the Python extension out of a
sanitizer build, or it overwrites the working one in `python/gd/`.

```sh
cmake -S . -B build-ubsan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGD_SANITIZE=undefined -DGD_BUILD_PYTHON=OFF -DGD_BUILD_FUZZ=ON
cmake --build build-ubsan -j && ./build-ubsan/cpp/tests/gd_tests
UBSAN_OPTIONS=halt_on_error=1 ./build-ubsan/cpp/fuzz/gd_fuzz --rounds 100000 --threads 6
```

On macOS use `undefined` alone. AddressSanitizer deadlocks inside its own
runtime initialisation on this host, before `main` runs; it is a toolchain
problem, not this code. CI runs address and undefined together on Linux.

## Rules of the house

Read `docs/RULES.md` before touching anything in `cpp/`. It is the acceptance
standard: if the engine and that document disagree, one of them has a bug.

1. The oracle in `oracle/gd_reference.py` was written independently of the
   engine and must stay that way. Never change the oracle to make the engine
   pass. If the oracle is wrong, fix it against `docs/RULES.md` and say so.
2. Every rule decision lives behind a field of `RuleConfig` or `ActionConfig`
   (`cpp/include/gd/config.h`), never as a hardcoded constant. The `house`
   profile is the default; `ogd` and `botzone` exist for parity with those
   platforms.
3. `RoundState` and `MatchState` must stay trivially copyable: fixed-size
   arrays, no heap, no virtuals. Search clones them.
4. Nothing allocates in the rollout hot loop. Move generation appends into a
   caller-owned `std::vector<Action>` that is reused across decisions.
5. Power order and sequence order are different orderings (RULES.md 4). Mixing
   them up is the classic engine bug; name variables `power` or `window`
   accordingly.
6. New rule behaviour needs a test vector in RULES.md section 12 or a property
   in section 14 before it is implemented.
7. The actor's forward pass exists in several parallel implementations (the
   reference model, the merged snapshot forward, CUDA graphs, the cache paths,
   the NumPy Botzone player). A change to model inputs or layers must reach
   all of them or be rejected explicitly by the ones it skips; new options
   default to off so existing checkpoints load unchanged. Follow the checklist
   in [train/README.md](train/README.md).
8. Edits under the hashed source directories change the source identity that
   checkpoints and evaluation outputs record, and any edit to an engine file
   — `cpp/include/gd/*.h` and `cpp/src/*.cpp`, except `search.h` and
   `search.cpp` — changes the engine digest, even if only a comment changed
   (`infra/history_artifacts.py`). Resuming a checkpoint on a tree whose
   engine digest differs is refused unless `--allow-engine-change` is given,
   which records the override. That flag is for edits that leave game
   dynamics unchanged (comments, formatting, a refactor the engine tests and
   oracle cross-checks pass on). While a run you may need to resume is in
   flight, a change to the rules or to what the actor observes still needs a
   fresh run. See [TRAINING.md](docs/TRAINING.md).
9. Modules are called by path from cluster job scripts and local evaluation
   kits in `.work/`. Do not rename or move modules, test files or CLI flags
   without a clear payoff and a list of what breaks.

## Keeping documentation usable

1. **Report what happened.** Include negative results, failures, exclusions
   and changes that affect interpretation. For training and speed claims,
   verify effective settings (especially acceleration and fallbacks) from
   runtime evidence. Explain differences from the plan or launch command.
   Say what could not be verified.
2. **Make important results checkable.** Leave enough to reconstruct the
   question, comparison, source and model versions, actual setup, method,
   results and reasoning. Link the data and command or script where available.
   Check evidence before relying on it. Flag missing or machine-local files
   such as those in ignored `.work/`. Choose the format and detail to fit.
3. **Separate observations, explanations and decisions.** Give measurements
   with their scope and uncertainty. Explain what you infer and why it matters.
   A short test supports a claim about that test. Proposals, implemented
   features and verified behavior are distinct.
4. **Keep one home for each answer.** Follow the [documentation map](docs/README.md)
   and [naming rules](docs/README.md#document-names).
   Update the owning guide when behavior changes. Link evidence, keep historical
   reports intact and publish dated corrections where readers will find them.
5. **Respect the owner's intent in context.** Apply instructions to the task,
   run or longer period they concern. Only record a new standing restriction
   with clear owner authorization. A passing remark, preference, earlier
   decision or agent inference alone cannot establish one, even when repeated
   in handoffs. Expiry of a limit grants no additional permission.
6. **Keep research open.** Within the research boundary and authorized scope,
   explore alternatives and revisit decisions as evidence or assumptions
   change. Explain the reason for a change. Past failures inform the next
   experiment without ruling it out.

Run `scripts/check_docs.py`. Keep secrets, credentials, host and account
names and access-bearing URLs out of commits.

## DeepSeek Worker delegation

Frontier leads (**GPT-6.3 Astra** on Codex and **Gemini 4 Neon** on Antigravity)
have full autonomy over whether and how to delegate to **DeepSeek V4.1 Flash**
via T3 Code's `delegate_task` (`providerInstanceId: "deepseekWorker"`,
`model: "deepseek-flash[1m]"`, Claude Code harness, `max` effort, 1M context,
isolated `~/.claude-deepseek` config). There is no mandatory delegation quota.

Treat DeepSeek Flash as a **low-cost, independently thinking engineer whose
output requires verification**. Weigh lead time and quota saved, specification
overhead, verification difficulty, error blast radius, parallel wall-clock
speedup, and risk of wasting rented GPU time:

- **Easy to verify** → delegate end-to-end execution, then review and verify.
- **Partially verifiable** → delegate investigation, prototyping, or candidate
  alternatives, then decide and integrate.
- **Verification costs as much as doing it directly** → handle directly.

Suggested split (not a rigid ban list):

- *Prefer delegating*: large codebase reading, call-chain and dependency
  tracing, log analysis and statistics, unit and edge-case tests, benchmark
  scripts, parameter sweeps and ablations, routine feature implementation.
- *Delegate investigation, prototypes, or candidate ideas* (lead owns design,
  verification, and final judgment): Nsight profiling investigation,
  well-specified CUDA/Triton kernels and kernel fusions (when inputs, outputs,
  dtypes, math, and reference behavior are clear), CUDA Graph and NCCL/multi-GPU
  investigation, alternative training/systems proposals, and evidence gathering
  on performance limits.

Invite the worker to propose better approaches when useful, but hold every
worker result to Borel's verification bar:

1. **No recursive delegation.** A DeepSeek worker executes its assigned task
   directly and never spawns subagents or additional workers.
2. **Never weaken checks.** Workers must not relax numerical tolerances, edit
   assertions, or modify oracle/reference tests to make a check pass.
3. **No GPU contention or budget creep.** Never run concurrent workers
   benchmarking on the same GPU, and never let a worker expand GPU/cluster
   budgets, launch unauthorized runs, or cross `docs/DESIGN.md`'s research
   boundary.
4. **Verify end-to-end and systems safety.** Isolated kernel speedups must be
   confirmed on end-to-end training throughput (`decisions/s`). Before accepting
   GPU or distributed changes, verify CUDA stream ordering, buffer lifetimes,
   CUDA Graph capture/replay safety, and cross-GPU/NCCL synchronization.
5. **Respect noise.** If a measured gain overlaps with measurement noise or
   uncertainty intervals, label it inconclusive.
6. **Take over early on stalls.** If a worker repeatedly fails or loops, re-scope
   the subtask or take over directly.

## Style

C++20, `snake_case` for functions and variables, `CamelCase` for types,
trailing `_` on private members, two-space indent, no exceptions in the hot
path. Python: 4 spaces, type hints on public functions, no dependencies in
`oracle/` beyond the standard library.
