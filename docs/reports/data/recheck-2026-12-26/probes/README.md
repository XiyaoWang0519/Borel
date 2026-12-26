# Frozen probes and steering, December 26, 2026

Run from the project root with the project Python, its matching engine build,
and a trusted local copy of the historical files. The raw archives, checkpoints,
logs and uncompressed cache are private. Use a fresh cache outside the tree.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=python:oracle:.
P=docs/reports/data/recheck-2026-12-26/probes
ROOT=.work
CACHE=$(mktemp -d)
python -B "$P/style.py" --root "$ROOT" > "$CACHE/style.json"
python -B "$P/extract.py" --root "$ROOT" --cache "$CACHE"
python -B "$P/readouts.py" --root "$ROOT" --cache "$CACHE" > "$CACHE/readouts.json"
ALL=$(mktemp -d)
python -B "$P/extract.py" --root "$ROOT" --cache "$ALL" --stride 1 --ages 68722 36456 5828
python -B "$P/readouts.py" --root "$ROOT" --cache "$ALL" --stride 1 --ages 68722 36456 5828 > "$ALL/full.json"
python -B "$P/untrained.py" --root "$ROOT" > "$ALL/untrained.json"
```

## [064](../../../theorem-neurons-2026-12-18.md)

[Extraction](extract.py) reads the three trusted archives under
`neurons1218` and the frozen policies listed in `MODELS`. Policy and model
digests must match the [original record](../../theorem-neurons-2026-12-18.json.gz).
The checkpoint files have been repackaged. [Readouts](readouts.py) runs
the entire selection pass before any refit. This includes intercepts, calibration,
score bins and the inner cross-fitting of predicted response ability.

In [the results](readouts.json), `full_old` uses all 7,271 archive positions
and the saved final-model contrast. The original score difference was reconstructed
as log odds from the recorded probabilities, with two underflows resolved
by fresh forward passes. This reproduces the old net improvement to eight
decimal places. Hidden hands and true response capacity are offline controls.
The archive did not include individual activations or per-position candidate
removals. The full predicted-input block cannot be inferred from contrasts.
`full_flip_bounds` shows the range allowed by the original aggregate counts.

`sample` refits the mid and final models' probes on the same systematic
subsample of 119 matches. It includes all four branch comparisons, seat-specific
interventions and paired changes in readout errors. Both the intervention and
direction evaluation require a follow decision and cards at the target seat.
This estimates a different fitted probe from the original full-data one.

The [complete follow-up](full.json) uses stride 1. All 12,434 positions, including 5,163 from
the independent test groups, are shared by u5828, u36456 and u68722.
The [untrained control](untrained.py) sets the original seed, loads the three
trained actors in their original order, constructs a fresh actor of the
same shape and [records its digest and results](untrained.json). The old untrained weights were not
archived, so exact weight identity is unknown. To parallelize the latter
on Linux, add `--workers 6`. Only frozen model outputs and the fitted
readouts were recomputed. No new games or policy training were run.

## [109](../../../latent-style-directions-2026-12-03.md)

[Recount](style.py) reads `latent-style-2026-12-03/calib.jsonl` and
`main.jsonl`. The recorder compared the selected candidate index with
the unmodified model's individual maximum at that position. Each arm reached
its own positions. [The results](style.json) retain the old grouped comparison
only as a cross-check. Every main arm's score and eleven style measures agree
with the original rounded [summary](../../latent-style-2026-12-03/summary.json).
The new intervals resample deals with both seat assignments together.
The PCA uses unrounded style measures and excludes disagreement rates.
