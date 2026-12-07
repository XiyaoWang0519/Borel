<p align="center">
  <img src="docs/assets/banner-guanzero.svg" alt="GuanZero: learning Guandan by self-play" width="100%">
</p>

<p align="center"><i>A Guandan agent that starts from random weights and learns only by playing against itself.<br>
No human games, no imitation, no hand-written play strategy.</i></p>

<p align="center">
  <img src="docs/assets/stats-2026-12-05.svg" alt="12x fewer self-play decisions than our earlier best checkpoint, and stronger than it; +0.20 levels per round against the strongest published agent, up from −2.05; 52.8% of rounds won; +0.15 levels per round head-to-head against our earlier best" width="100%">
</p>

## The game

Guandan is a four-player team card game played with two decks. Partners sit across from each other, each holding 27 of the 108 cards, and race to empty their hands. The winning team climbs levels from 2 to A over a match of many rounds, and losers pay tribute cards to the winners before the next round starts.

For an AI it combines three hard problems at once:

- **Hidden information.** Three hands are unseen and have to be inferred from play.
- **Silent teamwork.** Partners cooperate without communicating, against a pair doing the same.
- **A large, structured action space.** Wild cards, bombs and combinations give hundreds of legal moves in some positions.

## Where it stands

<p align="center">
  <img src="docs/assets/progress-linear-2026-12-05.svg" alt="Net levels per round against the strongest published Guandan agent against self-play decisions. November 30 run: −0.66 at 146M, −0.22 at 577M, −0.06 at 1.10B, +0.09 at 1.69B and +0.20 at 2.21B. New recipe: −0.99 at 33M to −0.28 at 479M. Wider decision network: −2.29 at 33M to −0.48 at 2.33B. Main line: −2.05 at 172M to −0.13 at 12.8B" width="100%">
</p>

Measured against the strongest published Guandan agent on duplicate deals, where every deal is replayed with the teams swapped. Four training runs, each from random weights:

| Run | Policy size | Best checkpoint | Net levels per round | Rounds won |
|---|---:|---|---:|---:|
| **November 30 run** (finished) | 6.9M | 2.21B decisions | **+0.20** [+0.18, +0.21] | 52.8% |
| Main line | 1.5M | 12.8B decisions | −0.13 | 47.1% |
| New recipe | 6.8M | 479M decisions | −0.28 | 45.5% |
| Wider decision network | 6.6M | 2.33B decisions | −0.48 | 39.3% |

- **The November 30 run is our strongest player, and it beats the reference agent.** At 2.21B decisions it wins **+0.198** levels per round [+0.182, +0.214] and 52.8% of rounds over 20,000 duplicate deals; it has been clearly ahead since 1.69B. Already at 1.10B it beat the main line's best checkpoint head-to-head by **+0.145** levels per round [0.109, 0.181] over 4,000 duplicate deals, with twelve times fewer decisions behind it.
- **Its last stretch levelled off.** On the same 20,000 deals it gained +0.085 levels per round [0.064, 0.105] between 2.04B and 2.21B decisions; the final checkpoint at 2.36B (36,000 updates) scores +0.200 [+0.184, +0.215], level with 2.21B (+0.001 [−0.018, +0.023]).
- **Training now: a larger new architecture from scratch.** Since December 7, a 33M-parameter policy (43M with the critic) reads its own hand as 15 rank slots that attend to each other, scores candidates after four rounds of exchange through shared adviser slots, and reads earlier rounds of the match as per-seat summaries; the actor sees the full public table. Not yet evaluated.
- **What it changed from the new recipe.** It plays the full set of legal moves, predicts who leads the next trick from the first update, and past snapshots in its opponent pool play their best move instead of sampling.
- **The main line** closed the gap from −2.05 to −0.13 and levelled off after about 8.5B decisions.
- **Test-time search** adds about +0.3 levels per round on early checkpoints and +0.08 at 4.84B decisions: the stronger the policy, the less search adds.

The November 30 run is scored under today's rules on its own deal set; the older rows were measured before the November 29 rule update. The head-to-head match puts both players on the same deals.

Sources: [November 30 run at 2.21B and 2.36B](docs/reports/greedy-fresh-u33728-2026-12-05.md), [at 1.10B](docs/reports/greedy-fresh-u16740-2026-12-03.md), [head-to-head with the main line](docs/reports/h2h-u16740-u195450-2026-12-03.md), [launch record](docs/reports/greedy-fresh-run-2026-11-30.md), [November summary](docs/reports/strength-summary-2026-11-29.md), [wider network](docs/reports/large-vs-old-2332M-2026-11-27.md), [new recipe](docs/reports/from-scratch-run-2026-11-27.md), [current run](docs/reports/bplus-run-2026-12-07.md).

## How it learns

<p align="center">
  <img src="docs/assets/selfplay-loop.svg" alt="The self-play loop: four seats play on the C++20 rules engine; game records feed a PPO update of the policy and auxiliary heads; new versions join the snapshot pool of opponents; test-time search uses the same policy at play time" width="100%">
</p>

- **Engine.** `gd_core`, a C++20 rules engine specified line by line in [RULES.md](docs/RULES.md).
- **Model.** The strongest player so far is a 6.9M-parameter Transformer that reads the whole match as a token stream, with auxiliary heads for the next move, the hidden hands, the round outcome and who leads the next trick.
- **What the new recipe changed.** Every candidate play shows the cards it would leave behind, each candidate is scored together with a summary of all the others, the scoring layers keep nearly all their units active, and the training-time critic knows which seats are past snapshots.
- **Training.** PPO against the current network and its own past snapshots. The only scripted part is a fixed tribute rule between rounds.
- **Search.** When someone is close to going out or the policy is unsure, the agent samples hidden hands and compares its best moves by rollouts.

## Architecture

```mermaid
flowchart LR
    HIST["Match history<br/>one public token per play,<br/>pass and tribute"] --> ENC["Causal Transformer<br/>4 blocks · width 128 · 8 heads"]
    OWN["Own hand +<br/>public table state"] --> PRIV["Private MLP<br/>3 × 512"]
    PRIV -->|query + seat| DEC["Cross-attention decoder<br/>4 query slots · 3 layers"]
    ENC -->|encoded history| DEC
    PRIV --> TRUNK["Decision trunk<br/>640 → 1024 → 512"]
    DEC -->|history reading| TRUNK
    CAND["Each legal play +<br/>the hand it leaves"] --> CMLP["Candidate MLP<br/>2 × 128"]
    CMLP --> CTX["Candidate context<br/>max over all plays"]
    TRUNK -->|decision state| SCORE["Scorer<br/>768 → 1024 → 1024 → 1"]
    CMLP --> SCORE
    CTX --> SCORE
    SCORE --> PI["π(a | s)<br/>softmax over legal plays"]
    ENC -.-> NEXT["Next public event"]
    TRUNK -.-> BEL["Belief: who holds each unseen card<br/>Outcome: round return"]
    SCORE -.->|chosen play| LEAD["Who leads next<br/>Opponent's reply"]
    CRIT["Critic<br/>full state + hidden hands<br/>+ which seats are snapshots"] --> V["V(s)"]

    classDef input fill:#e8f5e9,stroke:#43a047,color:#1b1b1b
    classDef core fill:#fff3e0,stroke:#fb8c00,color:#1b1b1b
    classDef head fill:#e3f2fd,stroke:#1e88e5,color:#1b1b1b
    classDef aux fill:#f3e5f5,stroke:#8e24aa,color:#1b1b1b
    class HIST,OWN,CAND,PI input
    class ENC,DEC,PRIV,TRUNK,CMLP,CTX core
    class SCORE head
    class NEXT,BEL,LEAD,CRIT,V aux
```

Solid arrows choose the play. Dotted heads and the critic (purple) run only in training: they shape what the network learns and never feed the scores. Only the critic sees hidden hands. Sizes are those of the November 30 run, the strongest model so far; [DESIGN.md](docs/DESIGN.md#76-current-implementation-november-2026) has the details. The run training now keeps this layout but replaces the private MLP with attention over 15 rank slots, the candidate context with four rounds of exchange through shared adviser slots, and the full-match history read with the current round plus per-seat summaries of earlier rounds, at 33M policy parameters.

## Open questions

1. **What makes the new recipe so much more sample-efficient, and how far does it go?** Its changes were switched on together. The November 30 run has passed the main line's best and the reference agent; where it levels off is open.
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

Rollout collection is bound by the Python host thread, not by the GPU, so most of the speed work cuts host work per decision. Every optimization is checked against the original path: bitwise where the arithmetic is unchanged, within a measured tolerance where it is not (TF32 matrix multiplies changed no non-tied choice on 8,453 decisions).

| Change | Result | Hardware | Report |
|---|---|---|---|
| Input packing + snapshot decoder K/V cache + TF32 in full PPO updates | **1.30x** per update (11.08 → 8.52 s) | 2× L40S | [topics/speed.md](docs/topics/speed.md) |
| Triton kernels for the 4-round candidate router | **1.31x** per update (14.50 → 11.05 s); peak memory 32.6 → 23.2 GB per card | 2× L40S | [topics/speed.md](docs/topics/speed.md) |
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

## Checkpoints

Inference copies (weights without the stored opponent pool) are on the [`models` release](https://github.com/XiyaoWang0519/GuanZero/releases/tag/models). `u33728` is the strongest; load any of them with `CHECKPOINT=path play/share.sh`, or score one with `scripts/eval_danlm.sh CHECKPOINT OUTPUT`.

| File | Run | Self-play decisions | vs reference agent |
|---|---|---:|---:|
| `u33728.slim.pt` | November 30 run | 2.21B | **+0.198** [+0.182, +0.214] |
| `u16740.slim.pt` | November 30 run | 1.10B | −0.056 [−0.09, −0.02] |
| `u195450.slim.pt` | main line, best | 12.8B | −0.131 |
| `u234993.slim.pt` | main line, last | 15.4B | −0.154 |
| `m7-u73780.slim.pt` | main line, October milestone | 4.84B | −0.33 |

The three main-line checkpoints were trained and scored before the November 29, 2026 legal-play change. Today's code still loads them, but they meet plays they never trained on and score lower; to reproduce their numbers, check out commit `0fe5b3d`, the last one before that change.

The rules are specified in [docs/RULES.md](docs/RULES.md), the system design in [docs/DESIGN.md](docs/DESIGN.md), and training entry points in [docs/TRAINING.md](docs/TRAINING.md).
