# Reproduction guide for the December 26 audit

Use the [report](../../recheck-2026-12-26.md) for decisions and the
[original report numbers](corrections.md) for individual corrections.
`db24f42` fixes the original 273 documents. The last implementation change in
this recheck is `e3feb0a`. Some programs require historical commits, including
commits predating the November cleanup. Run from the project root, keeping
assertions enabled, with a separate scratch directory and one thread per
process. Only load local, trusted archives and checkpoints.

## Checks using tracked data

The first three commands need Python 3.12, NumPy and the data in this checkout.
The fourth also needs the project interpreter and matching engine build.
All write to standard output. Compare parsed values on other platforms.

```sh
D=docs/reports/data/recheck-2026-12-26
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=python:oracle:.
python -B "$D/stats/recheck.py" | diff - "$D/stats/results.json"
python -B "$D/selection/select_candidates.py" | diff - "$D/selection/selection.json"
python -B "$D/search/recount.py" | diff - "$D/search/results.json"
python -B "$D/ogd/replay.py" | diff - "$D/ogd/result.json"
```

## Rebuilding inputs

Start with the docstring in each program. Where a program takes a directory,
use the original archive and send outputs to a new location outside it.
Each directory corresponds to a distinct evidence source.

| Question | Inputs and entry point |
|---|---|
| Were the logs continuous, and which settings ran? | [Segment and rank counts](receipt/segments.csv), [individual switches](receipt/flags.csv), [counter transitions](receipt/counters.csv), [recovery comparison](receipt/recovery.py) and the [formal chain audit](../../../../scripts/velocity/borel2_audit.py) use the December 21 run kit. [Curve sensitivity](receipt/swings.py) also uses the archived December 7–9 evaluations. |
| What changes on resume? | [Exit](runtime/exit.json) and [resume](runtime/resume.json) include offline commands. [Deal seeds](seeds/reproduce.py), [age limits](population/age_probe.py) and [cumulative counts](population/recount.py) use different checks. |
| Which numerical equivalence tests ran? | [Historical step counts](equivalence/recount.py) and [three CPU builds](equivalence/cpu.py) have separate inputs. The latter requires Git history and a compiler. |
| Are simulated hands consistent with public information? | [Current and historical C++ samplers](determinize/replay.cpp) run on identical cases. [112 and 113](identity/README.md) also require original records and two frozen opponents. |
| How was data leakage checked? | [Partner folds](partner/README.md), [population membership](league/history.py), [new opponents](league/replay.py), [temporal gradients](causality/replay.py), [frozen activations](probes/README.md) and [selection cutoffs](selection/README.md) document different checks. |
| What was paired? | [Statistical rechecks](stats/README.md) include a fresh holdout. [Search prior](search/prior.py) and [round reset](search/round_only.py) generate additional small samples. |
| Did the referee change? | [Historical judge and toggles](judge_origin/replay.py), [balanced judge](botzone/compare.py), [fallback](botzone/fallback.py), [exchange](danlm/replay.py), [declaration counts](danlm/declarations.py) and [single-decision sensitivity](pathcheck/replay.py). |
| Do native and portable INT8 scores agree? | Set `V1T_ONNX` to the model identified in [the Linux receipt](v1t/linux.json). Run [replay](v1t/replay.py) with and without `--portable`. Compare the four score digests with [the Mac receipt](v1t/mac.json). The [integer check](v1t/integer.py) also needs ONNX. [Arena comparison](v1t/arena_check.py) requires the final Sketch checkpoint. |

The [report map](receipt/reports.csv) links the original document hashes to
related script batches. A shared batch can check only part of a report.
Paths in that table and the [code references](receipt/code-links.csv) belong
to `db24f42`. Use the report number in [corrections](corrections.md) to find
the current file after renaming. Run the scripts here against the current
data paths.
The [43 pairs of hashes](receipt/replays.csv) identify a separate replay of
the local audit scripts at the original revision. They are receipts only.
Private models, raw training kits, machine-specific paths and local logs are
excluded. A missing input prevents that particular reconstruction.
