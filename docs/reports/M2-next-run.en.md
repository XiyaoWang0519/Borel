[中文](M2-next-run.md) | **English**

# Corrected Card-Guessing and Cross-Round Memory Experiment

> Historical record. The proposals, budgets and next steps below belong to
> this dated experiment. The active route is now random-start Transformer
> self-play, with old MLPs used only for evaluation; see
> [DESIGN.md](../DESIGN.md) and [STAGE_C_TODO.md](../archive/STAGE_C_TODO.md).
> Preserve the recorded results and artifacts; do not launch an old plan as
> the new experiment or infer current provider state from its snapshot.

Completed 2026-09-22. Using 100,000 rounds re-collected with the fully trained M1, we completed nine Task3 training runs and six Task4 training runs. All best weights, per-deal results, logs and charts are saved and verified; the GPU has been deleted. This round had no RL updates.

**Current decision: Stage B uses no_history; the v3 memory prototype from this round does not enter the formal policy.** The main line remains critic → PPO → league, validated by match win rates. This decision applies only to the current data, model and training budget; it cannot be used to rule out the value of human habits or of a larger memory model.

## Within-round history: the structure helps, extra history has no stable benefit

| Model | Three-seed mean test CE, lower is better |
|---|---:|
| flat | 0.342105 |
| no_history | 0.336602 |
| history | 0.336681 |

no_history lowers micro CE by **1.61%** relative to flat. After adding within-round history, the three seeds go **1 win, 2 losses**; the pooled equal-weight per-deal gain is -0.000081, 95% interval [-0.000100, -0.000061]. So there is no stable extra benefit from history. 7 of 9 training runs hit the 50,000-step cap; the other two stopped early at 42,000 steps. Best weights were selected on the validation set only.

[Full Task3 breakdown, per-seed intervals and learning curves](M2-belief-corrected.md) · [CSV](data/M2-belief-corrected-cells.csv) · [JSON](data/M2-belief-corrected-summary.json)

## Cross-round memory: slightly better on average, but seeds disagree, and there is no evidence of adaptive growth

| Model | Three-seed mean test CE, lower is better |
|---|---:|
| memory_masked | 0.337168 |
| memory | 0.336921 |

Mean micro CE falls by about **0.073%**, but the three seeds go **2 wins, 1 loss**. The late-stage gains are: seed 41 significantly positive, seed 42 interval crosses zero, seed 43 significantly negative. The pooled overall and late-stage intervals are positive, but they cannot substitute for agreement across seeds.

"Adaptive growth" compares the memory gain in the later part of the same deal (round index ≥5) with the earlier part, over **862 deals**. All three seeds' adaptive-growth intervals cross zero; the pooled value is +0.000022, 95% interval [-0.000130, +0.000173]. This round has no reliable evidence that the model exploits opponent habits better the longer it plays; the pre-set gate resolves to `v3_not_yet_justified`. 3 of 6 training runs hit the cap; the other three stopped early.

[Full Task4 breakdown and per-seed intervals](M2-memory.md) · [CSV](data/M2-memory-cells.csv) · [JSON](data/M2-memory-summary.json)

![Memory adaptation and late-stage gain](assets/M2-memory/adaptation.png)

## Boundaries of the data and conclusions

- The policy source this round is M1 final, trained for 34,496 updates, with identity `8a8e2b08dec2e73998092a67cbc25c26df75b4c0d2f02fd0a791d5d16cd4f745`. Results from the old six-step smoke model are kept in the [original report](M2-belief-scaled.md); the two datasets are not merged.
- The data contain 5,553,998 raw decisions and 18,384 recorded deals. 18,128 deals can be confirmed complete; 256 environment tail deals may have been truncated by the collection quota. The test set has 2,757 deals; after conservatively excluding the 35 possibly truncated tail deals among them, the conclusions of both stages are unchanged, and the adaptation analysis still has 860 deals.
- Task3 keeps at most 40 decisions per round and 100,000 validation decisions; Task4 uses 20 and 20,000 respectively. Both stages use the same raw data and split, but keep different decisions, so CE cannot be compared directly across tables.
- The attention tower has width 256 and four layers; flat uses four layers of width 916 to match the parameter count. Parameter counts are flat 4,660,178, history/no_history 4,662,246, memory/memory_masked 4,665,318.
- Task3 looks only at the current round's history. Task4 reads public summaries of up to eight finished rounds, without stacking the current round's token history on top, and without the end-of-round card reveal information that the logs do not record; it is a memory prototype probe.
- Opponent styles come from synthetic bots, and the style label is not a model input. The current evidence cannot establish real human adaptation or match win rate; even if the memory gain is positive, controls such as shuffling the opponent history are still needed to separate habits from other within-deal information.
- Percentages are relative changes in decision-weighted micro CE; the paired bootstrap intervals are for the equal-weight per-deal absolute difference. The resampling unit is the whole deal, and the three seeds are first averaged within a deal, so seeds are not counted as extra independent deals. Per-cell intervals are not corrected for multiple comparisons and are conditional on these three trained models.
- 10 of the 15 training runs hit the step cap, so there is no "all converged" conclusion. This round was also not extended to larger models or more raw rounds.

## Run, storage and cost

- RTX 5090, rented for **2.706 hours**, covering preparation, upload, training, evaluation and download. The GPU quote is $0.99/hour; the estimate including run storage is $0.998929/hour.
- The account balance fell by **$2.6856** (about $2.69); this is a balance observation, not an itemized bill. The cap was set at 5 hours/$6; the final node no longer exists and the account billing rate is $0/hour.
- 49 targeted tests passed both locally and on the GPU node; hash, config, selected-step, source and finite-value checks passed for all 15 best checkpoints; both stages exited with code 0.
- The final archive is `.work/runpod-next/results.tar.gz`, 281,170,941 bytes, SHA-256 `db51a059503f9e4cc51c896eff824bea23c7c880392ead82978a0cb59f02f2a0`. The first SCP timed out at the end; after checking the already-downloaded prefix we resumed the transfer, verified the whole archive, and then deleted the GPU.
- Weights and raw evaluations are in `.work/runpod-next/artifacts/runs`; the training code snapshot, data archive, analysis scripts, data-source audit and run cleanup evidence are kept in `.work/runpod-next`.

Run and cost evidence (`.work/runpod-next/runtime-final.json`) · verification of the 15 checkpoints (`.work/runpod-next/checkpoints-verified.json`) · provider final status (`.work/runpod-next/provider-verification.json`)
