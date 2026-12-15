[中文](danlm-on-linux-2026-12-03.md) | **English**

# DanLM no longer runs only on a Mac: we rewrote its runtime code and evaluate on Linux (2026-12-03)

Evening of December 3, 2026, Toronto. Only evaluation tooling was done; no training, and the running training jobs were not touched.

**Conclusion: the standard DanLM evaluation can now run on any Linux machine. On GitHub's free Linux machines, 4,000 deals split across 4 machines go from launch to result in under 20 minutes. Our rewritten DanLM and the original chose the same card play in every one of 50,579 decisions over 600 deals; the score it gave u16740 is −0.0559, and in 4,000 deals (8,000 games) every single game scored exactly as in the earlier standard evaluation.**

## Why we did it

DanLM is the external strong player we use to measure playing strength. Only two things of it are public: the weights file (an ordinary PyTorch file), and a compiled program that runs only on Apple-silicon Macs (the rules engine, the code that turns a deal into model input, the model architecture). The author explicitly does not provide a Linux version ([the October 20 investigation](danlm-linux-velocity-2026-10-20.md)). So up to today, every test against DanLM had to occupy a Mac; a 12-process, 20-minute test on the afternoon of December 3 used up 40% of the battery.

The first step was done earlier that day: moving the existing evaluation onto GitHub's free Mac machines (`danlm-eval`, see section 9 of [TRAINING.md](../TRAINING.md)). Those machines have only 3 cores, and at most 5 can be opened at once. This report is the second step: do not use DanLM's program, use only its weights.

## What was done

`eval/danlm/pure.py` uses our own code to do the three things the original program does. No DanLM code was copied; the format was worked out bit by bit by treating the original as a black box, feeding it inputs and looking at outputs.

1. **Model architecture.** A 3-layer Transformer (3 attention heads per layer, queries and keys normalized before rotary position encoding, SwiGLU feed-forward layers), reading the output of the last position; the hand and each candidate play also go through a small network; the two are concatenated to give each candidate a score. The weights are read directly from the original file.
2. **Writing the deal as a sequence of 91 kinds of tokens.** The level card, the tribute record, every play (who, pattern type, rank, each card), who has finished, and after a trick ends whether the previous winner keeps the lead or the lead passes to the partner (接风). Several unobvious rules were found by matching:
   - In straights, consecutive pairs and plates, the wild card is written at the position it stands in for.
   - For a full house, the triple is written first and then the pair. **The original has a quirk**: it groups by "card number modulo 13", so the small joker is counted as a 2 and the big joker as a 3; when a triple of 2s or 3s takes a pair of jokers, the jokers are written into the triple's group and the extra cards are dropped. The model was trained with this quirk, so it is reproduced as is.
   - The tribute record seen at return tribute is written inconsistently in one place (the second returner of a double tribute sees a different record from the first), caused by the way the original evaluation program passes its arguments; this is also reproduced as is, to stay consistent with the evaluation we have always used.
3. **Which plays are legal, and which to pick on a tie.** Reuses the code written and checked in October for DanZero-V1T (`eval/v1t/player.py`).

`eval/danlm/pure_arena.py` is the match program: cards, seeds and seat arrangement are exactly the same as the standard evaluation, each deal is played twice with seats swapped, and the output file format is the same. **There is only one difference: the referee is our own rules engine, no longer DanLM's.**

## Verification

Three layers, each closer to the final use than the last.

**1. Decision by decision (on the Mac, with the original present).** `eval/danlm/pure_verify.py` has the original DanLM fill all four seats and play; each time it is to play, pay tribute or return tribute, our version first makes a decision on the same position, and then the original's is looked at.

| Item | Result |
|---|---|
| Deals | 600 (no tribute 161, single tribute 278, double tribute 116, tribute refusal 45), seed 2026120301 |
| Decisions | 50,579 (plays 49,559, tribute 510, return tribute 510) |
| Mismatches in input sequence, hand or candidate set | 0 |
| Mismatches in the chosen play | **0** |
| Largest score difference on the same candidate | 0.000015 (the score range is single digits) |

Two other smaller runs (60 deals with seed 7, 80 deals with seed 11, 11,750 decisions in total) likewise had 0 mismatches. Data: [verify-600.json](data/danlm-on-linux-2026-12-03/verify-600.json).

**2. Scores on the same cards (on the Mac).** u16740 played the first 200 deals of the standard deal set (400 games): the new program scored −0.170, and **every one of the 400 games scored the same** as in the original evaluation.

**3. The full 4,000 deals.** u16740, standard deal set (seed 2026111001, half of the deals with tribute), three ways of running:

| Run | Level difference per game | 95% interval | Win rate |
|---|---|---|---|
| Original evaluation (original DanLM, DanLM engine as referee; GitHub Mac machines, afternoon of December 3) | −0.055875 | [−0.0913, −0.0184] | 48.64% |
| New program, GitHub Linux machines (4) | −0.055875 | [−0.0913, −0.0184] | 48.64% |
| New program, own Mac | −0.055875 | [−0.0913, −0.0184] | 48.64% |

Game-by-game comparison: between the new program (Linux) and the original evaluation, **0 of 8,000 games scored differently**; the new program on Linux versus on Mac also differs in 0 games. Between Linux and Mac, 1 game (the first game of deal 3813) took a different path (78 steps versus 86 steps) with the same score; this is a rounding difference between machines when two candidate scores are nearly equal. Data: [compare-lockstep-vs-linux-4000.json](data/danlm-on-linux-2026-12-03/compare-lockstep-vs-linux-4000.json), [linux-github-4000-summary.json](data/danlm-on-linux-2026-12-03/linux-github-4000-summary.json), [mac-pure-4000-summary.json](data/danlm-on-linux-2026-12-03/mac-pure-4000-summary.json). GitHub run number 47240567257.

Before it starts, each Linux machine also automatically replays a "recording of the original's decisions" (`tests/fixtures/danlm_pure_reference.json.gz`: one deal each of no tribute, single tribute, double tribute and tribute refusal, 308 decisions in all, recording the original's input, scores and choice at every step), and raises an error on any mismatch. This time all 4 machines (two kinds of AMD and one kind of Intel processor) passed, with scores differing from the recording by at most 0.0000045.

## Speed

| Run | Machine | Time for 4,000 deals (8,000 games) |
|---|---|---|
| Original evaluation, Mac GPU batched | own Mac | about 3 minutes |
| Original evaluation `danlm-eval` | GitHub free Mac (3 cores) | 24 minutes |
| New program `danlm-eval-linux` | GitHub free Linux, 4 machines, 4 cores each | 19.5 minutes (each machine played for 8–10.5 minutes, the rest is setting up the environment and merging; GitHub had an outage that evening and startup was about 1 minute slower) |
| New program, local | own Mac, 4 processes | 8.7 minutes |

The new program takes about 0.26 seconds per game per core on the Mac, and about 1.1 seconds per core on GitHub's Linux machines (its 4 "cores" are about 4 times slower than the Mac's); up to 20 Linux machines can be opened at the same time, and `machines` in the workflow can be set to at most 10. The old program that ran step by step took about 3 seconds per game, slow in the original program itself; this is also why the afternoon test drained the battery.

## How to use

```sh
gh workflow run danlm-eval-linux -f model=u16740.slim.pt -f deals=4000 -f machines=4
gh run download RUN_ID --name danlm-eval-linux-result --dir .work/<directory>/
```

The model file must first be put on the public `models` release page. Locally or on another Linux machine:

```sh
PYTHONPATH=python:oracle:. DANLM_V1_WEIGHTS=/path/to/dansformer_v1_best_eval.pt \
  python -m eval.danlm.pure_arena duplicate --checkpoint X.pt --deals 4000 --workers 4 --output out.json
python -m eval.danlm.pure_arena compare original-eval.json out.json   # compare two results game by game
```

## Limitations

- **The referee is different.** The original evaluation has DanLM's engine decide wins and losses; the new program uses our engine. Known differences between the two engines: DanLM allows a single wild card played alone to declare another rank, while our engine always counts it at the level-card rank (in these 4,000 deals, DanLM never chose that when it had other cards to play; what rank it declares when that is its only remaining card is not counted, since our engine has only one way to play then); a few of our candidate plays have no corresponding notation on DanLM's side, and the original evaluation drops them (228 occurrences in the 4,000 deals). These differences did not change the score of any game in these 8,000 games, but it is not guaranteed to stay that way for another model or another set of deals; when the two sides disagree, the original evaluation on the Mac is authoritative.
- **Only the DanLM v1 weights** are covered, and only the "always pick the highest score" way of playing. The other opponents in the DanLM repo (the rule-based bot, V1T) are not included; V1T has its own `eval/v1t/`.
- **The weights file is not in our repository.** The GitHub workflow downloads it each time from a pinned version of the DanLM repo (`16ace5ad`) and checks the checksum; DanLM's license is Apache 2.0 plus a non-commercial clause.
- The original evaluation on the Mac is kept unchanged and remains the final authority when in doubt. The step-by-step verification (layer 1) can only be done on the Mac.
- The style test that needs plays recorded step by step (`style-probe`) still goes through the Mac machines; moving it to the new program is the next step and was not done this time.

## Files

| Content | Location |
|---|---|
| The rewritten DanLM | `eval/danlm/pure.py` |
| Matches, merging shards, game-by-game comparison | `eval/danlm/pure_arena.py` |
| Step-by-step check against the original (Mac) | `eval/danlm/pure_verify.py` |
| Tests and the recording of the original's decisions | `tests/test_danlm_pure.py`, `tests/fixtures/danlm_pure_reference.json.gz` |
| GitHub workflow | `.github/workflows/danlm-eval-linux.yml`, `.github/actions/pure-danlm-setup/` |
| Verification data | [data/danlm-on-linux-2026-12-03/](data/danlm-on-linux-2026-12-03/) |

Code commit `4c3f939` (afterwards only the reading of the weights file was changed to a safer way, which does not affect results). u16740 evaluation copy SHA-256 begins `23dfd01c85f49db1`, DanLM v1 weights SHA-256 begins `5341d7316bac1ead`.
