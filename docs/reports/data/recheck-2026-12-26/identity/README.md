# November 15 identity diagnostics, rechecked December 26, 2026 (Toronto)

See the original [identity oracle](../../../filtered-identity-oracle-2026-11-15.md)
and [history identification](../../../history-identification-2026-11-15.md).
The [summary](summary.json) separates the archived 20-policy analysis from a
new two-policy experiment. Brier gains measure improvements in probability
forecasts. Playing strength was outside these experiments.

The archived 20-policy, three-round recovery estimate moved from 79.13%
to 78.88% (95% interval 72.95–83.98%). The paired change was −0.25 percentage
points (−1.48 to +1.09). The relative reduction in held-out action-type
Brier error was 0.401% (0.208–0.727%) after weighting. These fractions have
different denominators. The first measures how much of the small advantage
of knowing the opponent's identity can be recovered from public histories.

## Legal replacements

Keep all 192 independent source matches and their original public prefixes,
observers and stages. There are 64 questions per stage and two independent
halves of 128 hidden deals per question. [Replay](replay.cpp) uses the November
engine, original seeds and the Mac shuffle. It verifies the legal candidate
counts and action-type supports against all archived probability records.

For each draw, restore played cards to their owners, undo transfers, then
start the November engine on the resulting four hands of 27. Check anti-tribute,
legal tribute and return choices, transfers, leader and post-exchange hands.
Keep accepted draws in place. A rejected slot gets a separate stream of
replacement seeds. Their high bit is set, with disjoint fields for question
index, slot and attempt number. Each accepted replacement must preserve the
observer's hand and observation. Starting from the replacement as hidden
truth and using the same seed must reproduce the same hands.

Of 49,152 old draws, 12,611 in 88 questions failed. It took 78,606 additional
attempts to refill all slots, at most 411 for one slot. The final 49,152 pass
these exchange checks. This conditions on legal public transfers. It does
not condition on the likelihood of previous actions or greedy choices.

## What can be recovered for the original 20 policies

The u196664 population checkpoint was unavailable. The archive records all
11 action-type probabilities per draw, but only 32-draw block means for full
actions. [Rescoring](rerun.py) reproduces both original tasks and estimates the
effect of imposing legal exchanges on action types. There are no new forward
passes for the original pool or corrected full-action scores for that pool.

For each old draw, fix the target's hand. Weight it by the probability that
the other two hidden seats form a legal allocation. Their individual cards do
not enter the target policy. For every positive weight, the replay constructs
a feasible allocation, verifies the exchange and compares target observations.

Every return in these questions qualifies under the ordinary rule. Once
publicly known cards are fixed, free copies are restricted by the payer's
rank ceiling, except wilds. A payer who tendered a red joker cannot retain
another red joker, which would have triggered anti-tribute. Let N physical
copies be free across the two seats, of which the first needs K. If the target
violates a rule, a copy has no eligible seat or capacity is insufficient, the
weight is zero. Assign copies that have just one eligible seat. If F copies
remain free and the first seat still needs J, the weight is
`C(F,J) / C(N,K)`. Copies with the same face count separately, as in the
original draw.

Normalize weights within each half. There are 44,709 feasible target hands.
Question 048 has only 0 and 1 originally legal deals in its halves, but 49
and 70 feasible target hands. Their effective sizes are about 30 and 37.
The smallest effective size across all halves is 9. Self-normalization can
introduce finite-sample bias. These estimates cannot substitute for 128 fresh
policy evaluations per half.

The oracle uses the original 5,000 stage-stratified question bootstraps.
History recovery uses 3,000 joint resamples of 160 test histories stratified
by identity and 192 questions stratified by stage. Differences and ratios
use paired draws. Intervals exclude uncertainty from substituting policies
and finite-sample bias of the weighting estimator.

Recompute posteriors from saved likelihoods, including the 40-history
precision check. Recheck validation selection for the 48 archived probe
fits and score the eight three-seed ensembles from saved predictions. No
sequence probes are retrained. Refit the supplemental four ridge diagnostics
at three lengths on 640 archived feature sets, with the original split of
400 train, 80 validation and 160 independent test histories. Retain the
12-comparison correction. Verify the original scores before changing the
independent question kernels.

## Separate two-policy experiment

[Paired inference](pair.py) uses two available checkpoints of the same model
architecture, u195450 and u130000, with equal prior weight. Each frozen policy
encodes the public prefix independently. Old and refilled sets share forwards
on unchanged draws. Compare the original, rejected-and-refilled and weighted
estimates for 11 action types and full public actions (first 146 encoding
features). The null control duplicates one policy. The positive control
mixes in a 25% artificial preference for playing more or fewer cards.
Results apply only to this pair.

The refilled deals give held-out improvements of 0.000796 for full actions
(0.000466–0.001189) and 0.001491 for action types (0.001009–0.002041).
Both 95% intervals for the paired changes from the old draws include zero.
Weighting gave a smaller held-out full-action improvement than refilling,
with a paired difference of −0.000078 (−0.000141 to −0.000015). The
corresponding action-type difference was −0.000010 (−0.000093 to +0.000081).
These are descriptive checks on the estimator, with no family-wise correction.

## Reproduction

Use a private scratch directory separate from any live checkout. The scripts expect the archived root states, public streams, predictions, likelihoods, probe outputs, opportunity features and two CPU policy archives under the original relative paths. No game policies are trained. No evaluation service or cluster connection is used. Supply a Python environment with PyTorch, NumPy, pybind11 and pytest. Start in the current repository with `PY` and `WORK` set to absolute paths for Python and the archived input directory.

```sh
evidence="$PWD/docs/reports/data/recheck-2026-12-26/identity"
scratch=$(mktemp -d)
git archive 8e7851088f213dbba0e34e6e927eca4f5bafb32f CMakeLists.txt cpp python train eval bench infra oracle tests | tar -xC "$scratch"
cd "$scratch"
export PYTHONPATH=python:oracle:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cmake -S . -B build -G Ninja -DPython_EXECUTABLE="$PY" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF
cmake --build build --target _gd_core -j2
g++ -std=c++20 -O2 -Icpp/include -Icpp/src "$evidence/replay.cpp" build/cpp/libgd_core.a -o replay
mkdir -p .work
ln -s "$WORK/history-identification-smoke2-2026-11-15" .work/
"$PY" -B -m pytest -q tests/test_filtered_identity_oracle.py tests/test_history_identification.py \
    tests/test_filtered_history_diagnosis.py tests/test_history_decision_value.py
"$PY" -B "$evidence/rerun.py" "$WORK" ./replay summary.json
```

Use a little-endian host and the original state layout. The historical archive is required because the current engine and Python interfaces differ. The binary states stay in memory during the documented rerun. Keep the resulting summary separate from the archived inputs.
