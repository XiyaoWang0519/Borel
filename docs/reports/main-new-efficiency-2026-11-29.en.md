[中文](main-new-efficiency-2026-11-29.md) | **English**

# New recipe vs. the old main line on the same deals, at about 300 million training decisions

On 2026-11-29 two checkpoints were re-run on local CPU. Both played greedy moves against DanLM v1, using the same arena version, seed 2026111001, and tribute fraction 0.5. Each of the first 384 deals of the standard deal set was played once per seat swap, and all 384 deals were valid. A higher net level difference per deal is better.

| Route | Checkpoint | Cumulative decisions | Net level difference per deal | 1st-finisher rate |
|---|---|---:|---:|---:|
| Old main line | u4650 | about 305 million | −1.990 | 12.89% |
| New recipe | u4588 | 301 million | −0.490 | 40.76% |

The paired per-deal difference is +1.500 levels/deal, 95% interval [+1.340, +1.660], by resampling whole deals 5,000 times. The interval describes card-draw error only. The comparison matches approximate training decisions, not matched GPU hours. The result comes from two specific training instances, so it cannot by itself identify the contributions of the widened decision path, the remaining-cards input, the training recipe, or other changes.

Local raw artifacts are in `.work/main-new-efficiency-2026-11-29/`, including the two per-deal JSON files, logs, compare.py and paired.json. Both runs have source digest `89d5b808ce4235e50774f8a6d3c8ddf3cf92875192406adfd0b0c1cd21751966` and deal-set SHA-256 `907895ee932f7ef716b0aa376d562f94e2719d8b3c3df8325ae6a2ef85345a45`. Weight identities and file hashes are in each raw JSON. See also [old main-line training curve](strength-summary-2026-10-04.md), [previous-generation large model vs. old main line](large-vs-old-2332M-2026-11-27.en.md), and [new recipe design and evaluation](from-scratch-run-2026-11-27.en.md).
