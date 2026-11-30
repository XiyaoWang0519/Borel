# train/configs/: legacy DMC settings

These three JSON files configure only the **legacy** DMC (Deep Monte Carlo) MLP trainer,
`train.dmc`. The Transformer has no JSON config: its runs are defined by command-line
flags (see [train/README.md](../README.md#where-the-training-recipe-lives)).

| File | Used by |
|---|---|
| `smoke.json` | Tiny model and run: `scripts/preflight.sh cpu` in CI, the default of `train.dmc --config`, and tests |
| `gpu-smoke.json` | `scripts/preflight.sh cuda` |
| `m1.json` | Full-size DMC settings, added with the M1 pipeline; default `--throughput-config` of `eval.stage_b_baseline` |

Loading an existing checkpoint, M1 included, does not read these files: the checkpoint
stores its own `model_config`.
