# Stage 0 selection and loss checks

Run from the repository root with Python 3.12. The first command needs only the
[archived summary](../../counterfactual-rollout-plan-2026-12-06/stage0-u6448-35k.json).
The other two also need a built `gd` extension, PyTorch, NumPy and the trusted
local originals listed below. Set `WORK` to their parent directory.

```sh
D=docs/reports/data/recheck-2026-12-26/selection
OUT=$(mktemp -d)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:python:oracle
python -B "$D/select_candidates.py" > "$OUT/selection.json"
python -B "$D/loss_probe.py" --work "$WORK" > "$OUT/loss.json"
python -B "$D/pilot.py" --work "$WORK" --output "$OUT/pilot.json"
```

## What can be recovered

[Selection](selection.json) replays every arm, including the epoch-zero fallback,
then changes only the KL cutoff. The original script ranks by validation
`dv_cf` and requires entropy above 30% of the base. Passing epoch lists follow
the listed parameter order. The [plan](../../../counterfactual-rollout-plan-2026-12-06.md)
used a different grid and sampling scheme. The intersection check covers just
one setting per method. A full replay of the plan would require six missing
settings and new collection on 6,000 deals with six roots per deal.

For the seven PG epochs passing the strict gate, all seven greedy validation
means were negative and each interval included zero. Both `dv_cf` and
`dv_greedy` use only the old policy's top four moves or fewer. The former
renormalizes probabilities among those moves. The latter picks the highest
scoring move in that set. The original parity check counts equal final returns
(34,988 of 35,000), without checking the move sequence. Validation intervals are per candidate and ignore selection. Original
test and match intervals apply only to the selected wide-gate PG model.
Triples give the estimate and endpoints of a 95% percentile interval from
3,000 whole-deal resamples with seed 0.

The archived `cf-stage0-2026-12-06/stage0_cf.py` saves only `pg_best_actor.pt`
and `neurd_best_actor.pt` alongside the summary. The first is the wide-gate
winner and the second is the base fallback. The script does not persist
individual epochs, root examples or paired scores. No local copy of the
strict PG actor or base weights was located. To play the missing matchup,
recover both the base and the actor for PG learning rate 0.0002, beta 0.2,
epoch 4. The base receipt in `velocity-router4-2026-12-05/eval/u6448.slim.slim.json`
identifies `u6448.slim.pt` by SHA-256
`e582583366c787656f1c08379cdafb57b7d4996a8a8c2f731463584287880972`
and the full checkpoint by
`01b0e8a17606cdd53ce1ce5e4acfed2350999970e9fe5e5fa4dbef33c288abd2`.

If the actor was never retained, a reconstruction needs the original base,
28,000 training roots with all candidate features, histories, old log
probabilities and branch returns, or fresh collection using the original
runtime and seed 2026120610. The fourth arm used shuffle seed 2026120713,
batch size 128 and four passes. Verify its validation metrics on deals
4000–4499 (zero-based) before testing deals 4500–4999 and playing 4,000 duplicate deals
with teams swapped (seed 2026120620, greedy, no search).
Regenerating stochastic training or changing the numerical backend can produce
a different model. The earlier 256-deal probes have a different seed and lack
the full model inputs.

## Loss and deal checks

[Loss diagnostics](loss.json) use the archived loss with autograd. For an
untested move the full penalty contributes beta times the change in probability
per root. For NeuRD, lowering one tested logit by t while holding the others
fixed leaves log-sum-exp bounded. The coefficient of t is
`beta * old_probability + (return - subset_mean_return) / 1.5`.
A value below −0.00001 at beta 0.5 certifies an unbounded descent direction
even at the largest tested penalty. This concerns independently adjustable
scores at one position. Shared network weights and other positions can
constrain that direction. The two `cf-rollout-probe-2026-12-06/u*-256.jsonl`
files sample late leads and endgames. The negative-slope check held at
585/913 roots for u6448 and 550/907 for Sketch u36000. These rates cannot be
extrapolated to the 35,000 roots or used to identify why a trained model lost.

Regenerated deal hashes use the seed arguments and the ordered deal generator.
The earlier `cf-stage0-2026-12-06/smoke-out/stage0_summary.json` uses the same
first 16 match deals. Dropping those deals shifts the wide-gate PG mean into
the reported deterministic bounds because a pair contributes at most three
levels per round in magnitude. No historical scores were imputed.

## Small independent CPU pilot

[Pilot](pilot.json) uses Sketch u36000 from
`velocity-greedy-fresh-2026-11-30/eval/u36000.slim.pt`. The scripts use the
evaluation and model paths of `db24f42`, engine digest `2dc636ab06cb`.
The archived collector's retired `VecEnv.load` call is replaced in memory
by `train.rerun.SeatRerunner` for greedy continuation. Both settings use the
same 20 deals with three roots each, split 16/2/2 by deal, identical ordering,
four optimizer steps and fixed epoch 4. Both play the same 32 new duplicate
deals against the original Sketch. The paired contrast subtracts each
setting's result against that base on the same deal. The stored integer
pair differences must be divided by two to recover levels per round.
Three of 32 pair scores differed. The paired mean change from beta 0.05 to
0.2 was −0.016 levels per round (95% interval −0.219 to +0.203).
This small run checks the procedure only. It cannot answer the u6448 matchup.
