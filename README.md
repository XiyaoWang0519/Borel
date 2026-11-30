<p align="center">
  <img src="docs/assets/banner-guanzero.svg" alt="GuanZero: learning Guandan by self-play" width="100%">
</p>

<p align="center"><i>A Guandan agent that starts from random weights and learns only by playing against itself.<br>
No human games, no imitation, no hand-written play strategy.</i></p>

<p align="center">
  <img src="docs/assets/stats-2026-11-29.svg" alt="10x fewer self-play decisions than our earlier line needed for the same strength; −0.13 levels per round against the strongest published agent, up from −2.05; 47% of rounds won; 15.4B self-play decisions in the longest run, from random weights" width="100%">
</p>

## The game

Guandan is a four-player team card game played with two decks. Partners sit across from each other, each holding 27 of the 108 cards, and race to empty their hands. The winning team climbs levels from 2 to A over a match of many rounds, and losers pay tribute cards to the winners before the next round starts.

For an AI it combines three hard problems at once:

- **Hidden information.** Three hands are unseen and have to be inferred from play.
- **Silent teamwork.** Partners cooperate without communicating, against a pair doing the same.
- **A large, structured action space.** Wild cards, bombs and combinations give hundreds of legal moves in some positions.

## Where it stands

<p align="center">
  <img src="docs/assets/progress-linear-2026-11-29.svg" alt="Net levels per round against the strongest published Guandan agent against self-play decisions. Main line: −2.05 at 172M to −0.13 at 12.8B. Wider decision network: −2.29 at 33M to −0.48 at 2.33B. New recipe: −0.99 at 33M, −0.44 at 301M, −0.33 at 354M and −0.28 at 479M" width="100%">
</p>

Measured against the strongest published Guandan agent on duplicate deals, where every deal is replayed with the teams swapped. Three training runs, each from random weights:

| Run | Policy size | Best checkpoint | Net levels per round | Rounds won |
|---|---:|---|---:|---:|
| Main line | 1.5M | 12.8B decisions | **−0.13** | 47.1% |
| Wider decision network | 6.6M | 2.33B decisions | **−0.48** | 39.3% |
| New recipe | 6.8M | 479M decisions | **−0.28** | 45.5% |

- **The main line** closed the gap from −2.05 to −0.13 and levelled off after about 8.5B decisions.
- **A wider decision network** is +0.39 levels per round ahead of the main line at the same 2.33B decisions, and about +0.24 ahead at equal GPU time.
- **The new recipe** learns with over ten times fewer decisions: −0.28 after 479M, a level the main line reached between 5.7B and 6.5B. It has not reached the main line's best yet.
- **Test-time search** adds about +0.3 levels per round on early checkpoints and +0.08 at 4.84B decisions: the stronger the policy, the less search adds.

A from-scratch run of the new recipe on a fuller set of legal plays was queued on November 29, 2026 ([launch record](docs/reports/full-actions-run-2026-11-29.md)).

Sources: [November summary](docs/reports/strength-summary-2026-11-29.md), [October summary](docs/reports/strength-summary-2026-10-04.md), [wider network](docs/reports/large-vs-old-2332M-2026-11-27.md), [new recipe](docs/reports/from-scratch-run-2026-11-27.md).

## How it learns

<p align="center">
  <img src="docs/assets/selfplay-loop.svg" alt="The self-play loop: four seats play on the C++20 rules engine; game records feed a PPO update of the policy and auxiliary heads; new versions join the snapshot pool of opponents; test-time search uses the same policy at play time" width="100%">
</p>

- **Engine.** `gd_core`, a C++20 rules engine specified line by line in [RULES.md](docs/RULES.md).
- **Model.** A 6.8M-parameter Transformer that reads the whole match as a token stream, with auxiliary heads for the next move, the hidden hands, the round outcome and who leads the next trick.
- **What the new recipe changed.** Every candidate play shows the cards it would leave behind, candidates are scored in view of each other, the scoring layers keep nearly all their units active, and the training-time critic knows which seats are past snapshots.
- **Training.** PPO against the current network and its own past snapshots. The only scripted part is a fixed tribute rule between rounds.
- **Search.** When someone is close to going out or the policy is unsure, the agent samples hidden hands and compares its best moves by rollouts.

## Open questions

1. **What makes the new recipe so much more sample-efficient, and how far does it go?** Its changes were switched on together; the next runs show whether it passes the main line's best result.
2. **Why did the main line stop improving?** It is not loss of plasticity, and it is not running in circles: fifteen head-to-head pairings of six checkpoints fit a single strength rating each ([diagnostics](docs/reports/plateau-diagnostics-2026-11-27.md)). Single-decision replays of real games place part of the remaining gap in choosing which kind of combination to lead late in a round ([replay review](docs/reports/decision-replay-review-2026-11-29.md)).
3. **Can an agent learn its opponents' habits within a match?** The main line hardly uses earlier rounds ([ablation](docs/reports/history-ablation-2026-09-29.md)). The wider network's play does respond to them, about eight times as strongly ([check](docs/reports/large-vs-old-1300M-2026-11-23.md)). Whether that wins games is open, and so is how much there is to win: knowing the opponent's style is worth little for one isolated decision ([value study](docs/reports/history-habit-value-2026-10-17.md)).
4. **How should search and learning fit together in a hidden-information team game?** Search gains shrink as the policy improves, and sampling hidden hands from the learned belief head is not yet better than sampling uniformly ([distillation plan](docs/reports/search-distillation-plan-2026-10-06.md)).

## Built to be trusted

- **An independent rules oracle.** `oracle/gd_reference.py` was written separately from the engine. They agree on 100,000 `interpret` cases, all 37,636 `beats` pairs and 10,000 move-generation hands, with 0 mismatches.
- **Fuzzing.** 10,000,008 rounds and 735,492,869 decisions with every invariant checked; 100,002 rounds clean under UBSan.
- **Rules parity with an external engine.** 70 rounds with zero tribute, finish-order or reward mismatches against the reference agent's own engine.
- **Legal plays checked against an external judge.** Training candidates match the engine's full list on 650 random hands (499,337 plays), and 39 complete rounds run on an external platform's own judge with no errors ([audit](docs/reports/play-information-2026-11-29.md)).
- **Measured claims.** Strength claims come with confidence intervals on duplicate deals, A/B tests are paired, and results that showed no effect are kept. There is one report per experiment in [`docs/reports/`](docs/reports/).

<details>
<summary><b>Engineering: making self-play fast</b></summary>

<br>

Rollout collection is bound by the Python host thread, not by the GPU, so most of the speed work cuts host work per decision. Every optimization is checked for bitwise-identical results against the original path.

| Change | Result | Hardware | Report |
|---|---|---|---|
| CUDA Graphs + batched attention + Triton KV-cache kernel in rollout collection | **3.48x** decisions/s (1,030 → 3,587), bitwise-identical FP32 on all 30 replays | RTX 4090 | [history-cuda-throughput-2026-09-28](docs/reports/history-cuda-throughput-2026-09-28.md) |
| Causal SDPA + batched KV cache instead of dense attention | **1.76x** full-update throughput; reserved GPU memory 24.74 GB → 0.145 GB | RTX 4090 | [history-stack-cuda-2026-09-26](docs/reports/history-stack-cuda-2026-09-26.md) |
| Paged Triton attention in full PPO updates (opt-in) | **1.40x** decisions/s (5,982 → 8,403) | L40S | [paged-attention-prototype-2026-10-18](docs/reports/paged-attention-prototype-2026-10-18.md) |
| Batched search rollouts: C++ environments + shared-prefix KV cache | **2.9x** faster per search (4.5 s → 1.57 s), bitwise-identical Q tables | RTX 4090 | [batched-rollout-design-2026-10-18](docs/reports/batched-rollout-design-2026-10-18.md) |
| 4 actor processes sharing one GPU | **1.78x** decisions/s (1,871 → 3,324); GPU utilization 55% → 82% | RTX 4090 | [history-actor-ranks-2026-09-28](docs/reports/history-actor-ranks-2026-09-28.md) |
| Learner length groups + page-padded rollout attention + paged KV cache (opt-in) | **1.71x** per training update; learner 2.4x | Apple M4 Pro CPU | [training-stack-refactor-2026-09-29](docs/reports/training-stack-refactor-2026-09-29.md) |
| C++ rules engine, random play, canonical move generation | **190,533** decisions/s on one core; **1,839,581** on 12 threads | Apple silicon, 14 cores | [M0](docs/reports/M0.md) |

**A rejected idea.** torch.profiler showed about 300 kernel launches per rollout step. A two-stage in-process pipeline made collection 1.4–2.2x *slower*, because splitting each batch doubled the per-decision host cost ([perf-pipeline-2026-09-25](docs/reports/perf-pipeline-2026-09-25.md)). That led to the two changes that did work: CUDA Graphs, which cut launches per step, and separate actor processes.

**How changes are measured.** Same-host A/B trials in interleaved orders (for example `ABDEEDBA`) with warmup discarded; replay digests compared for bitwise parity, with deterministic CUDA algorithms on (a CUDA `index_add_` was shown to be nondeterministic); torch.profiler, cProfile and nvidia-smi for profiling. Throughput, numerical parity and playing strength are reported separately: a faster component is never claimed to make a better player.

</details>

## Repository

| Path | Contents |
|---|---|
| `cpp/` | `gd_core` C++20 engine, unit tests, fuzzer |
| `python/gd/` | pybind11 package (`gd._gd_core`) |
| `oracle/` | independent Python rules oracle, used only in tests |
| `train/` | PPO trainer, history Transformer, KV caches, CUDA Graphs, Triton kernel, actor ranks |
| `eval/` | duplicate-deal arenas, external-agent bridges, test-time search |
| `play/` | browser table to play a full match with and against the model |
| `tests/` | pytest suites, including the oracle cross-checks |
| `bench/` | throughput benchmarks |
| `scripts/`, `infra/` | one-command check, standard evaluation, cluster helpers, source identity |
| `docs/` | rules, design, training guide, topic summaries and one report per experiment |

Agent development: Codex reads [AGENTS.md](AGENTS.md); Claude Code imports the
same instructions through [CLAUDE.md](CLAUDE.md). Start with the dated
[project status](docs/STATUS.md), [documentation map](docs/README.md) and
[report index](docs/reports/README.md).

## Build and test

In a Python 3.11 or 3.12 environment with PyTorch installed:

```sh
python -m pip install -r requirements-dev.txt -r requirements-train.txt
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(command -v python)"
cmake --build build -j
./build/cpp/tests/gd_tests          # C++ unit tests
python -m pytest -q tests           # Python suites and oracle cross-checks
./scripts/check.sh                  # all of the above plus fuzzing and the docs check
```

To play a match in the browser against a local checkpoint, see [play/README.md](play/README.md).

The rules are specified in [docs/RULES.md](docs/RULES.md), the system design in [docs/DESIGN.md](docs/DESIGN.md), and training entry points in [docs/TRAINING.md](docs/TRAINING.md).
