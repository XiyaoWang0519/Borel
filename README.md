<p align="center">
  <img src="docs/assets/banner-2026-12-08b-en.svg" alt="Borel: Guandan, learned from self-play alone. Three sizes: Sketch, 6.9M parameters, finished; Lemma, 43.3M, and Theorem, 92.2M, training" width="100%">
</p>

<p align="center"><b>English</b> | <a href="README.zh-CN.md">简体中文</a></p>

<p align="center">
  <a href="https://github.com/XiyaoWang0519/Borel/actions/workflows/ci.yml"><img src="https://github.com/XiyaoWang0519/Borel/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="docs/assets/badge-license.svg" alt="MIT License"></a>
  <a href="https://github.com/XiyaoWang0519/Borel/releases/tag/models"><img src="docs/assets/badge-models.svg" alt="Download models"></a>
</p>

<p align="center"><b>Borel</b> is an open-source AI for Guandan, the four-player Chinese team card game.<br>
It starts from random play and learns only by playing itself, with no human games, no imitation and no hand-written strategy. Borel 1 Sketch, a 6.9M-parameter proof of concept, already beats the strongest published Guandan agent; the full-size models are training now.<br>
Download a checkpoint and play a full match against it in your browser.</p>

<h3 align="center">Thank you to our compute sponsors</h3>

<table align="center">
  <tr>
    <td align="center" valign="top" width="50%">
      <br><a href="https://www.velocityincubator.com/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/sponsor-velocity-dark.png"><img src="docs/assets/sponsor-velocity-light.png" alt="University of Waterloo and Velocity" height="44"></picture></a><br><br>
      <b>Velocity GPU cluster, University of Waterloo</b><br><br>
      Trained Borel 1 Sketch and is training Borel 1 Lemma.<br>Almost every model in this project was trained here.<br><br>
    </td>
    <td align="center" valign="top" width="50%">
      <br><a href="https://www.cloudrift.ai/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/sponsor-cloudrift-dark.png"><img src="docs/assets/sponsor-cloudrift-light.png" alt="CloudRift" height="44"></picture></a><br><br>
      <b>AI Builder Grant</b><br><br>
      Provides the GPUs training Borel 1 Theorem,<br>our largest model.<br><br>
    </td>
  </tr>
</table>

<p align="center">Borel would not exist without them. Thank you.</p>

<p align="center">
  <img src="docs/assets/play-table-2026-12-08.png" alt="The browser table: you hold the bottom hand while three Borel seats play the others, with an English/Chinese switch, a card tracker, and the optional Borel view showing estimated opponent hands, team win probability, and suggested plays" width="100%">
</p>

## Results

These results are for **Borel 1 Sketch**, the small 6.9M-parameter model we built to prove the approach works. The full-size models, Borel 1 Lemma and Borel 1 Theorem, are still training; their results will be added here.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/stats-2026-12-08b-en-dark.svg">
    <img src="docs/assets/stats-2026-12-08b-en-light.svg" alt="Borel 1 Sketch, 6.9M parameters, after 2.21B decisions: +0.20 net levels per round and 52.8% of rounds won against the strongest published agent; 12 times less training than our earlier best, and +0.15 net levels per round against it" width="100%">
  </picture>
</p>

In Guandan, the winning team of each round climbs levels from 2 toward A, so strength is measured in **net levels per round**: levels gained by our team minus levels gained by the opponents, averaged over rounds. Every match uses **duplicate deals**: each deal is played twice with the teams swapped, canceling out card luck.

| Borel 1 Sketch checkpoint | Self-play decisions | Deals vs reference agent | Net levels per round [95% CI] | Rounds won |
|---|---:|---:|---:|---:|
| [`u33728`](https://github.com/XiyaoWang0519/Borel/releases/download/models/u33728.slim.pt) | 2.21B | 20,000 | **+0.198** [+0.182, +0.214] | 52.8% |
| `u36000`, last of the run | 2.36B | 20,000 | **+0.200** [+0.184, +0.215] | 52.0% |

Every model starts from scratch, and strength scales steadily with compute: each doubling of self-play added 0.16 to 0.28 levels per round.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/progress-2026-12-08b-en-dark.svg">
    <img src="docs/assets/progress-2026-12-08b-en-light.svg" alt="Borel 1 Sketch overtakes the strongest published Guandan agent: net levels per round rise from −0.66 at 146M self-play decisions to +0.20 at 2.21B; our earlier best needed 12.8B decisions to reach −0.13, a level Borel 1 Sketch passed at 1.10B" width="100%">
  </picture>
</p>

Details: [latest evaluation](docs/reports/greedy-fresh-u33728-2026-12-05.md) · [head-to-head against our earlier best](docs/reports/h2h-u16740-u195450-2026-12-03.md) · [all reports](docs/reports/README.md)

## The Borel family

Named after Émile Borel, who founded mathematical game theory by studying imperfect-information card games. Model sizes follow a mathematical ladder:

| Model | Parameters | Role | Design | Status |
|---|---:|---|---|---|
| **Borel 1 Sketch** | 6.9M | Proof of concept | History Transformer ([diagram](#how-it-learns)) | Finished: +0.20 levels per round against the reference agent |
| **Borel 1 Lemma** | 43.3M | Full-size workhorse | Adds a per-rank view of the cards and multi-round comparison of candidate plays ([DESIGN.md](docs/DESIGN.md)) | Training on the University of Waterloo Velocity cluster |
| **Borel 1 Theorem** | 92.2M | Flagship | Lemma's design at larger scale | Training on CloudRift |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/XiyaoWang0519/Borel/raw/live/training-en-dark.svg">
    <img src="https://github.com/XiyaoWang0519/Borel/raw/live/training-en-light.svg" alt="Borel 1 Lemma and Borel 1 Theorem while they train, refreshed every five minutes: self-play decisions so far, net levels per round against the strongest published Guandan agent next to the finished Borel 1 Sketch, and how well each reads who holds the unseen cards and who leads the next trick" width="100%">
  </picture>
</p>

## Play against it

Requires Python 3.11 or 3.12 with PyTorch, CMake, and Ninja.

```sh
git clone https://github.com/XiyaoWang0519/Borel.git && cd Borel
python -m pip install -r requirements-dev.txt -r requirements-train.txt
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(command -v python)"
cmake --build build -j
curl -LO https://github.com/XiyaoWang0519/Borel/releases/download/models/u33728.slim.pt
PYTHONPATH=python:oracle:. python -m play.server --host 127.0.0.1 --checkpoint u33728.slim.pt
```

Open <http://localhost:18688> in your browser. The table has:

- an English and a 中文 interface, and a card tracker;
- the **Borel view** (`V`): the hands Borel believes each other player holds, your team's chance to win the round, and how it would play your hand; when the round ends it marks which of its guesses were right;
- shortcuts: `H` hint, `Enter` play, `Space` pass.

To share a match over the internet, see [play/README.md](play/README.md).

## Why Guandan is hard

Two decks, 108 cards, four players in two partnerships. Partners sit across from each other with 27 cards apiece and race to empty their hands; losers pay tribute cards to the winners before the next round. For an AI, Guandan combines three challenges at once:

- **Hidden information.** Three hands are unseen and must be inferred from play.
- **Silent teamwork.** Partners coordinate without communication against a pair doing the same.
- **A large, structured action space.** Wild cards, bombs, and multi-card combinations produce hundreds of legal plays in a single turn.

## How it learns

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/loop-2026-12-08b-en-dark.svg">
    <img src="docs/assets/loop-2026-12-08b-en-light.svg" alt="The self-play loop: training starts from random weights; four seats play each other; public moves and hidden hands feed a PPO update; past versions stay on as opponents. At play time the policy plays directly or with optional search" width="100%">
  </picture>
</p>

- **Engine.** `gd_core`, a C++20 rules engine specified line by line in [RULES.md](docs/RULES.md).
- **Model.** A Transformer reads the match as a sequence of public events and scores every legal play. During training, auxiliary heads learn to predict the next move, who holds each unseen card, and how the round ends.
- **Training.** Self-play PPO against the current model and a pool of its own past snapshots. The only fixed rule is tribute selection between rounds.
- **Search.** At play time, the agent can optionally sample plausible hidden hands and compare its top candidate plays via rollouts.

<details>
<summary><b>Architecture of Borel 1 Sketch</b></summary>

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
    subgraph TRAIN["Training only · the critic alone sees hidden hands"]
        NEXT
        BEL
        LEAD
        CRIT
        V
    end

    classDef input fill:#ffffff,stroke:#56616b,color:#0b0c0d
    classDef core fill:#eaf0f6,stroke:#3d86cf,color:#0b0c0d
    classDef head fill:#7db4ea,stroke:#1f66ad,color:#0b0c0d
    classDef aux fill:#f5f8fb,stroke:#3f6b46,color:#0b0c0d
    class HIST,OWN,CAND,PI input
    class ENC,DEC,PRIV,TRUNK,CMLP,CTX core
    class SCORE head
    class NEXT,BEL,LEAD,CRIT,V aux
    style TRAIN fill:none,stroke:#3f6b46,stroke-dasharray:4 3
```

</details>

## Built to be trusted

- **Independent rules oracle.** `oracle/gd_reference.py` was written separately from the C++ engine. They agree with 0 mismatches on 100,000 `interpret` cases, all 37,636 `beats` pairs, and 10,000 move-generation hands.
- **Fuzzing.** 10,000,008 rounds and 735,492,869 decisions with every invariant checked; 100,002 rounds clean under UBSan.
- **External rules parity.** 70 rounds with zero tribute, finish-order, or reward mismatches against the reference agent's engine.
- **External legal-play audit.** Training candidates match the engine's full legal set on 650 random hands (499,337 plays), and 39 complete rounds ran cleanly on an external platform's judge ([audit](docs/reports/play-information-2026-11-29.md)).
- **Measured claims.** Strength numbers carry 95% confidence intervals on duplicate deals, A/B tests are paired, and negative results stay on record. Every experiment has a report in [`docs/reports/`](docs/reports/).

<details>
<summary><b>Engineering: making self-play fast</b></summary>

<br>

Rollout collection is bound by the Python host thread rather than the GPU, so most speedups cut host overhead per decision. Every optimization is verified against the baseline: bitwise where arithmetic is unchanged, and within a measured tolerance where it is not (TF32 matrix multiplies changed zero non-tied choices across 8,453 decisions).

| Change | Result | Hardware | Report |
|---|---|---|---|
| Input packing + snapshot decoder K/V cache + TF32 in full PPO updates | **1.30x** per update (11.08 → 8.52 s) | 2× L40S | [topics/speed.md](docs/topics/speed.md) |
| Triton kernels for 4-round candidate comparison | **1.31x** per update (14.50 → 11.05 s); peak memory 32.6 → 23.2 GB per card | 2× L40S | [topics/speed.md](docs/topics/speed.md) |
| CUDA Graphs + batched attention + Triton KV-cache kernel in rollout collection | **3.48x** decisions/s (1,030 → 3,587), bitwise-identical FP32 on all 30 replays | RTX 4090 | [history-cuda-throughput-2026-09-28](docs/reports/history-cuda-throughput-2026-09-28.md) |
| Causal SDPA + batched KV cache instead of dense attention | **1.76x** full-update throughput; reserved GPU memory 24.74 GB → 0.145 GB | RTX 4090 | [history-stack-cuda-2026-09-26](docs/reports/history-stack-cuda-2026-09-26.md) |
| Paged Triton attention in full PPO updates (opt-in) | **1.40x** decisions/s (5,982 → 8,403) | L40S | [paged-attention-prototype-2026-10-18](docs/reports/paged-attention-prototype-2026-10-18.md) |
| Batched search rollouts: C++ environments + shared-prefix KV cache | **2.9x** faster per search (4.5 s → 1.57 s), bitwise-identical Q tables | RTX 4090 | [batched-rollout-design-2026-10-18](docs/reports/batched-rollout-design-2026-10-18.md) |
| 4 actor processes sharing one GPU | **1.78x** decisions/s (1,871 → 3,324); GPU utilization 55% → 82% | RTX 4090 | [history-actor-ranks-2026-09-28](docs/reports/history-actor-ranks-2026-09-28.md) |
| Learner length groups + page-padded rollout attention + paged KV cache (opt-in) | **1.71x** per training update; learner 2.4x | Apple M4 Pro CPU | [training-stack-refactor-2026-09-29](docs/reports/training-stack-refactor-2026-09-29.md) |
| C++ rules engine, random play, canonical move generation | **190,533** decisions/s on one core; **1,839,581** on 12 threads | Apple silicon, 14 cores | [M0](docs/reports/M0.md) |

**A rejected idea.** `torch.profiler` showed about 300 kernel launches per rollout step. A two-stage in-process pipeline made collection 1.4–2.2x *slower*, because splitting each batch doubled per-decision host cost ([perf-pipeline-2026-09-25](docs/reports/perf-pipeline-2026-09-25.md)). That pointed directly to the two changes that worked: CUDA Graphs to cut launches per step, and separate actor processes.

**How changes are measured.** Same-host A/B trials in interleaved orders (for example `ABDEEDBA`) with warmup discarded; replay digests compared for bitwise parity with deterministic CUDA algorithms enabled (a CUDA `index_add_` proved nondeterministic); `torch.profiler`, `cProfile`, and `nvidia-smi` for profiling. Throughput, numerical parity, and playing strength are reported separately.

</details>

## Open questions

1. **How far does pure self-play scale?** Borel 1 Sketch passed the reference agent at about 1.7B decisions and was still climbing when its run ended; Borel 1 Lemma and Theorem test how far model scale carries it.
2. **Can an agent adapt to opponents within a match?** Some models condition on earlier rounds, though that has not yet been shown to win extra games ([topic page](docs/topics/history-use.md)).
3. **How should search and learning combine?** Search adds less as the base policy strengthens ([plan](docs/reports/search-distillation-plan-2026-10-06.md)).

## Build and test

```sh
python -m pip install -r requirements-dev.txt -r requirements-train.txt
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(command -v python)"
cmake --build build -j
./build/cpp/tests/gd_tests          # C++ unit tests
python -m pytest -q tests           # Python suites and oracle cross-checks
./scripts/check.sh                  # all of the above plus fuzzing and the docs check
```

| Path | Contents |
|---|---|
| `cpp/` | `gd_core` C++20 engine, unit tests, fuzzer |
| `python/gd/` | pybind11 package (`gd._gd_core`) |
| `oracle/` | independent Python rules oracle, used only in tests |
| `train/` | self-play PPO trainer and Transformer models |
| `eval/` | duplicate-deal arenas, external-agent bridges, test-time search |
| `play/` | browser table to play a full match with and against the model |
| `tests/`, `bench/` | test suites and throughput benchmarks |
| `scripts/`, `infra/` | one-command check, standard evaluation, cluster helpers |
| `docs/` | [rules](docs/RULES.md), [design](docs/DESIGN.md), [training guide](docs/TRAINING.md), [topic summaries and experiment reports](docs/README.md) |

## Checkpoints

Inference weights are on the [`models` release](https://github.com/XiyaoWang0519/Borel/releases/tag/models). Load a checkpoint with `eval.policies.load_policy(path)`, play it with `play.server --checkpoint`, or evaluate it against the reference agent with `scripts/eval_danlm.sh CHECKPOINT OUTPUT`.

| File | Model | Self-play decisions | Net levels per round vs reference agent [95% CI] |
|---|---|---:|---:|
| `u33728.slim.pt` | **Borel 1 Sketch** | 2.21B | **+0.198** [+0.182, +0.214] |
| `u16740.slim.pt` | Borel 1 Sketch, mid-training | 1.10B | −0.056 [−0.09, −0.02] |

<details>
<summary>Older research checkpoints, trained under the rules before November 29, 2026</summary>

<br>

| File | Self-play decisions | Net levels per round vs reference agent | Reproduce at commit |
|---|---:|---:|---|
| `u195450.slim.pt` | 12.8B | −0.131 | `0fe5b3d` |
| `u234993.slim.pt` | 15.4B | −0.154 | `0fe5b3d` |
| `m7-u73780.slim.pt` | 4.84B | −0.33 | `0fe5b3d` |

</details>

## Acknowledgements

Our deepest thanks go to two sponsors.

The **University of Waterloo** and its **Velocity GPU cluster** have carried this project from the start: almost every model here, including Borel 1 Sketch, was trained on Velocity, and Borel 1 Lemma is training there now.

**[CloudRift](https://www.cloudrift.ai/)** supports the project through an **AI Builder Grant**, which provides the GPUs that are training Borel 1 Theorem, our largest model.

Thank you both for making this work possible.

## Citation

```bibtex
@software{guanzero2026,
  author = {Wang, Xiyao},
  title  = {Borel: a Guandan agent learned from self-play},
  year   = {2026},
  url    = {https://github.com/XiyaoWang0519/Borel}
}
```

## License

Code and released model weights are available under the [MIT License](LICENSE).
