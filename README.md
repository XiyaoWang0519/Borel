<p align="center">
  <img src="docs/assets/borel-cover-en.svg" alt="Borel · Guandan, learned from self-play alone" width="100%">
</p>

<p align="center"><b>English</b> | <a href="README.zh-CN.md">简体中文</a></p>

<p align="center">
  <a href="https://github.com/XiyaoWang0519/Borel/actions/workflows/ci.yml"><img src="https://github.com/XiyaoWang0519/Borel/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="docs/assets/badge-license.svg" alt="MIT License"></a>
  <a href="https://github.com/XiyaoWang0519/Borel/releases/tag/models"><img src="docs/assets/badge-models.svg" alt="Download models"></a>
</p>

<p align="center"><a href="#benchmarks">Benchmarks</a> · <a href="#borel-2-in-training">Borel 2</a> · <a href="#play-against-it">Play a match</a> · <a href="#checkpoints">Models</a> · <a href="#build-and-test">Build</a> · <a href="docs/reports/README.md">Experiments</a></p>

Borel is an open-source platform for training and evaluating Guandan agents. Four players compete in teams of two. Your partner sits across from you. You can see what they play, but you can’t see their hand or tell them what to do. **Can two players learn to cooperate through self-play alone?**

We’re training **Borel 2** from scratch. **Borel 1** has finished training, and its flagship, **Theorem `u68722`**, is competing on the [Botzone ladder](https://botzone.org.cn/game/ranklist/65490c16ec1ab1389702dced).

<h3 align="center">Thank you to our compute sponsors</h3>

<table align="center">
  <tr>
    <td align="center" valign="top" width="50%">
      <br><a href="https://www.velocityincubator.com/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/sponsor-velocity-dark.png"><img src="docs/assets/sponsor-velocity-light.png" alt="University of Waterloo and Velocity" height="44"></picture></a><br><br>
      <b>Velocity GPU cluster, University of Waterloo</b><br><br>
      Trained Sketch and Lemma and now trains Borel 2.<br>Almost every model in this project was trained here.<br><br>
    </td>
    <td align="center" valign="top" width="50%">
      <br><a href="https://www.cloudrift.ai/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/sponsor-cloudrift-dark.png"><img src="docs/assets/sponsor-cloudrift-light.png" alt="CloudRift" height="44"></picture></a><br><br>
      <b>AI Builder Grant</b><br><br>
      Provided the GPUs for Borel 1 Theorem,<br>our largest model.<br><br>
    </td>
  </tr>
</table>

<p align="center">Borel would not exist without them. Thank you.</p>

## Benchmarks

**Theorem and Lemma were close against DanLM v1. Theorem won more full matches when they played each other.** In that pairing, Theorem won 627 of 1,152 matches. In a separate test on isolated rounds, neither team had a clear edge in net levels.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmark-finals-en-dark.svg">
  <img src="docs/assets/benchmark-finals-en-light.svg" alt="Final models against DanLM v1, in net levels per round. Theorem +0.792, Lemma +0.761, Sketch +0.227. Full match win rates were 54.4% for Theorem against Lemma, 81.9% for Theorem against Sketch and 82.4% for Lemma against Sketch." width="100%">
</picture>

Each team used two copies of one model, without search. For single rounds we replayed each deal with teams swapped. Full matches started at level 2 and continued through ace, with teams swapping sides for a second match from the same seed. [Scores, intervals and data](docs/reports/borel1-round-and-match-2026-12-22.md) · [Playing with unfamiliar partners](docs/reports/local-ladder-2026-12-14.md)

## Borel 2 in training

We test each new milestone against [DanLM v1](https://github.com/dashidhy/DanLM) on the same 4,000 deals, swapping sides on every deal. The horizontal axis doubles at each tick. The Borel 1 curves show historical evaluations. Use [the benchmark above](#benchmarks) for the final checkpoints.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/XiyaoWang0519/Borel/raw/live/training-en-dark.svg">
  <img src="https://github.com/XiyaoWang0519/Borel/raw/live/training-en-light.svg" alt="Live Borel 2 training progress and net levels per round against DanLM v1 alongside the three historical Borel 1 curves." width="100%">
</picture>

[Training status](docs/STATUS.md) · [Evaluation schedule](docs/TRAINING.md#borel-2-live-figure) · [Training configuration](docs/TRAINING.md#3-the-live-recipe)

### How it learns

Borel 2 has 41 million parameters. On each turn it scores every legal play, including passing when allowed. It sees its own cards and public events, including earlier rounds summarized by seat.

- **Read the table.** A grid tracks 15 ranks for each of four seats. Eight additional readers pull information from the public record.
- **Compare plays.** The model weighs the alternatives over four rounds. After the first and third, it reviews each player’s history separately.
- **Learn from the result.** We train with PPO against current and earlier versions of the same model. A critic sees all four hands during training. The policy learns to predict the critic’s assessment using only what a player can see. Its reward is the team’s net level gain for that round.

[Model design](docs/DESIGN.md) · [Trainer](train/README.md#borel-2-reference-training) · [Two-GPU benchmark](docs/topics/training-speed.md)

## Play against it

Play a match with three AI players in your browser. Press `V` to see which cards the model would expect each player to hold from your seat, then check the guesses when the round ends. The demo uses the public **Sketch `u33728`** checkpoint.

<p align="center">
  <img src="docs/assets/play-table-2026-12-08.png" alt="The browser table: you hold the bottom hand while three Borel seats play the others, with an English/Chinese switch, a card tracker, and the optional Borel view showing estimated opponent hands, team win probability, and suggested plays" width="100%">
</p>

<details>
<summary>Run the table locally</summary>

Requires Python 3.11 or 3.12 with PyTorch, CMake, and Ninja.

```sh
git clone https://github.com/XiyaoWang0519/Borel.git && cd Borel
python -m pip install -r requirements-dev.txt -r requirements-train.txt
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(command -v python)"
cmake --build build -j
curl -fLO https://github.com/XiyaoWang0519/Borel/releases/download/models/u33728.slim.pt
PYTHONPATH=python:oracle:. python -m play.server --host 127.0.0.1 --checkpoint u33728.slim.pt
```

Open <http://localhost:18688>. Press `H` for a hint, `Enter` to play or `Space` to pass. [Table controls and sharing](play/README.md)

</details>

## Checkpoints

The [model release](https://github.com/XiyaoWang0519/Borel/releases/tag/models) includes two Sketch checkpoints for the demo and a local comparison. The benchmark uses the final checkpoints listed in the [training record](docs/TRAINING.md#0-today).

[Sketch `u33728`](https://github.com/XiyaoWang0519/Borel/releases/download/models/u33728.slim.pt) · [Sketch `u16740`](https://github.com/XiyaoWang0519/Borel/releases/download/models/u16740.slim.pt)

<details>
<summary>Compare the two downloads on CPU</summary>

What changes with more self-play? After [building the project and downloading Sketch](#play-against-it), run these commands from the repository root to play it against an earlier version on CPU.

```sh
curl -fLO https://github.com/XiyaoWang0519/Borel/releases/download/models/u16740.slim.pt
PYTHONPATH=python:oracle:. python -m eval.lineage_eval \
  --candidate u33728.slim.pt --baseline u16740.slim.pt \
  --deals 8 --seed 42 --output sketch.json
```

Each deal is played twice, with the teams swapping seats to reduce the effect of card luck. The terminal shows the newer model’s average net levels per round and a 95% confidence interval. The report in `sketch.json` includes hashes of the checkpoints, code, and deal set.

Eight deals are enough to check the setup. Increase `--deals` before drawing conclusions about strength. To study teamwork, [hold the partner and opponents fixed](eval/README.md#local-ladder) and change the model in just one seat.

</details>

## Build and test

After cloning the repository, run these commands from its root.

```sh
python -m pip install -r requirements-dev.txt -r requirements-train.txt
PY=python ./scripts/check.sh          # build and run the local checks
PY=python ./scripts/check.sh --full   # optional full suite and longer fuzz runs
```

The [C++20 engine](docs/RULES.md) is checked against an independent [Python implementation](oracle/gd_reference.py). Use the [test map](tests/README.md) to find the rules, privacy and model checks. For new comparisons, keep both legs of each deal together when estimating uncertainty.

[Training](train/README.md) · [Evaluation](eval/README.md) · [Benchmarks](bench/README.md) · [Experiment reports](docs/reports/README.md) · [Documentation map](docs/README.md) · [Filing rules](docs/README.md#keeping-this-tree-usable)

## Citation

The project takes its name from Émile Borel, a pioneer of game theory who studied card games with hidden information.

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
