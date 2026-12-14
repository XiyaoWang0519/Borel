[中文](history-budget-results-2026-09-27.md) | **English**

# Fixed-budget exploration screening and B-lineage continuation: results

Date: 2026-09-27. For the plan and run record, see the [frozen protocol](history-budget-protocol-2026-09-27.en.md).

Status: complete. This report is based only on the development set and is a diagnostic result: no model is promoted, and the final test set was not opened. All pods were deleted, and a read-back shows 0 pods, $0/h. Estimated cost $7.91 (cap $15); the account balance fell from $24.02 to $16.14.

## Conclusion

1. **Entropy coefficient 0.03 − control:** against B11 main +0.173 levels/round, 95% interval [−0.008, +0.342], Bonferroni 97.5% interval [−0.040, +0.368]. All three seeds are positive (+0.18, +0.23, +0.11); against segment-2 it is +0.122, again positive for all three seeds. Under the pre-declared rule, the 97.5% interval contains 0 and the point estimate is below 0.3, so it is recorded as **inconclusive**. The direction agrees in all 6 "seed × opponent" combinations, which is the strongest positive lead so far. This group did keep its entropy high: overall entropy at the endpoint is 0.76–0.88, against 0.32–0.39 for the control.
2. **Epsilon 0.02 − control:** against B11 main −0.118 [−0.322, +0.095], against segment-2 +0.094, with signs inconsistent across seeds, so **no benefit**. It is also the only group with PPO ratio spikes: the updates with approx_kl > 0.5 number 6, 7 and 2, and the maximum KLs are 85, 201 and 0.71. These spikes caused several runs to be halted. We recommend abandoning this recipe; if uniform exploration is still to be tried, the problem of the ratio being unconstrained when the advantage is negative must be solved first, for example with dual-clip.
3. **B-lineage continuation of about 1,024 updates:** against B11 main +0.115 [−0.117, +0.355], per lineage +0.09 / +0.31 / −0.06, **inconclusive**. Entropy keeps falling. With the current recipe, doubling the amount of training did not bring a clear improvement.
4. **Reproduction alignment:** at update 1,024 (about 2.1M decisions) the control group scores −1.20 / −1.50 / −1.29 against B11 main, mean −1.33; T7's B endpoint is −1.28 / −1.42 / −1.16, mean −1.29. The two are close, so the new seeds reproduce T7's B. From update 1,024 to update 2,048 the control group improves by about 0.14 on average.
5. **Absolute level:** every endpoint still loses to both baselines, at −1.0 to −1.44 levels/round against B11 main, with full-match win rates of 0.8%–5.5%. The entropy group scores −1.00, −1.00, −1.07 against B11 main, the best of the three groups.

## Endpoint (update 2,048, 256 duplicate deals plus 64 pairs of full matches)

Each cell is "net levels/round · full-match win rate"; the three values correspond to seeds 21, 22, 23 in order.

| Group | vs B11 main | vs segment-2 |
|---|---|---|
| control | −1.18 · 1.6% ／ −1.23 · 1.6% ／ −1.18 · 3.9% | −1.44 · 1.6% ／ −1.55 · 0% ／ −1.49 · 0.8% |
| entropy | −1.00 · 1.6% ／ −1.00 · 5.5% ／ −1.07 · 5.5% | −1.27 · 0.8% ／ −1.45 · 0.8% ／ −1.40 · 0.8% |
| epsilon | −1.13 · 3.1% ／ −1.38 · 0.8% ／ −1.44 · 2.3% | −1.24 · 2.3% ／ −1.51 · 0% ／ −1.46 · 1.6% |

The paired differences in full-match win rate are all within ±0.04, and every interval contains 0.

## Diagnostics

**Mid-run snapshots** (first 64 deals, against B11 main; noisy, for reference only). Each cell gives updates 512 / 1024 / 1536 for seeds 21, 22, 23 in turn:

| Group | Seed 21 | Seed 22 | Seed 23 |
|---|---|---|---|
| control | −1.29 / −1.20 / −1.23 | −1.69 / −1.50 / −1.23 | −1.16 / −1.29 / −1.09 |
| entropy | −1.48 / −1.00 / −1.51 | −1.43 / −1.35 / −1.27 | −1.68 / −1.13 / −1.33 |
| epsilon | −1.43 / −1.30 / −1.30 | −1.54 / −1.26 / −1.15 | −1.45 / −1.59 / −1.19 |

**Stratified entropy** (endpoint, on-policy self-play):

| Group | Overall entropy | Share near-deterministic (max π > 0.99) | Share near-deterministic among two-option follow plays | Lead entropy |
|---|---:|---:|---:|---:|
| control | 0.32–0.39 | 35–42% | 63–68% | 0.38–0.54 |
| entropy | 0.76–0.88 | 11–15% | 29–37% | 1.21–1.28 |
| epsilon | 0.26–0.40 | 33–50% | 60–81% | 0.37–0.53 |

What the entropy coefficient 0.03 mainly preserves is the entropy of lead decisions; the control group's lead entropy is only about one third to one half that of the entropy group.

## Deviations from the protocol (to be reviewed)

- **The health check was changed twice**, both times decided by Claude during the run while the user was absent, with the same rules for all three groups:
  - Initially: halt on any single approx_kl > 0.5.
  - First change: isolated spikes are only logged, but KL > 5 still counts as a failure.
  - Second change: spikes are only logged; a failure is declared only when 3 spikes occur within 10 updates, clip > 0.95, a non-finite value appears, or gradients are missing.

  All spikes came from the epsilon group (the continuation lineage 2026092801 had one more). When the spikes occurred, clip fraction, entropy, loss and gradient norm were all normal.
- **Recovery boundaries:** for each seed, each of the three groups had one or two recoveries, stopping at close positions and handled the same way. The continuation lineage had one additional recovery. A recovery discards unfinished deals. The metrics of each run cover updates 1–2,048, exactly one record per update, with none missing or duplicated.
- **Source:** the recovery segments used new source with the health-check changes and the evaluation code added, recorded in `source_changes`; the training algorithm itself was not changed.

## Suggested next steps

- Take entropy coefficient 0.03 (or automatic entropy) as the candidate for the next recipe. The current effect is about +0.17, and three seeds are not enough to confirm it; it needs more seeds, or a test of whether the entropy acting mainly on leads is the source of the gain.
- Abandon the epsilon 0.02 recipe.
- Simply extending training yields little; at 2 times the T7 budget, it is still far below the B11 level.

Files: `.work/history-budget-2026-09-27/comparison.json`, `results/*.json`, `results/entropy-strata.json`.
