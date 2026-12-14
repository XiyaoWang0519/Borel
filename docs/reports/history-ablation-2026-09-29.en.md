[中文](history-ablation-2026-09-29.md) | **English**

# Does the main-line endpoint use the history stream: input ablation (2026-09-29)

Status: completed, analysis only. Local CPU (Apple M4 Pro, 1 thread per process), no training, no cloud instances, no spend.
The model tested is the main-line endpoint u2623 (`.work/longrun-batched-eval-2026-09-29/ckpt/u2623.pt`, SHA256 `6fd3b94d...`), against B11 only, with all plays greedy. The deals are newly generated, not the 256-deal development set; the final test material was not opened. This report draws no strength conclusion.

## Question

The history Transformer has two inputs for each decision (code checked against `b8c0c54`):

- **The 1,849-dimensional observation** (`cpp/src/encoder.cpp`, `kObsDim` in `gd/encoder.h`): own hand, unseen cards, the cards each of the four players has played this deal (only the set of cards, with no order or card type), the remaining card counts of the other three players, finishing ranks, this deal's level card and both teams' levels, wild-card information, the largest card of the current trick, its holder and the consecutive-pass count, each other player's most recent play, the phase, own rank in the previous deal, this deal's tribute record, and the known holdings inferred from tribute.
- **The public event stream** (`PublicStream` in `train/history_model.py`): every play, pass and public tribute exchange of the whole match takes one token (4 dimensions for seat, 154 for the action encoding, 28 for the remaining counts, 186 in total), plus embeddings of the deal number and phase, arranged in time order.

So what only the event stream contains is: the **order** of plays in this deal, who used which card type and when, who passed on which cards, and the entire course of **all earlier deals**. The observation contains only the levels and own rank in the previous deal about earlier deals.

## Method

Four conditions change only what the event stream holds at decision time, with the model and observation unchanged (script `ablate_lib.py`, implemented as a subclass on the source exported at `b8c0c54`, without changing the exported code):

| Condition | Event stream |
|---|---|
| FULL | As is, the whole match |
| ROUND | Cleared at the start of each deal, keeping only this deal's events (the real deal number is kept) |
| NONE | Always empty, only BOS |
| SWAP | This deal's events unchanged; the earlier deals' events are replaced by the same number of earlier-deal events from another match (used only in the probe) |

- **Strength**: single-deal duplicate play, 1,000 deals (`generate_deals(1000, seed=20260929)`), each deal played once by each team in each seating; full matches, with each pair using the same seed (`29092600 + p`) so that side A sits on each side once. The intervals are bootstrap by deal or by pair (4,000 resamples).
- **Decision probe**: along FULL's own play, at every play decision the candidate distributions for NONE, ROUND and SWAP are also computed on the same position, but their plays are not used (teacher forcing). The fraction of greedy choices that change (called the "switch rate" below) and the total variation distance TV are counted. Only decisions with at least 2 legal actions are counted. The SWAP donors are 12 FULL-vs-B11 matches (pairs 500-505).
- **Checks** (`out/verify.json`): the FULL wrapper is identical to the original evaluator at every decision on 20 deals with 3,015 decisions, and on one full match (seed 424242, 17 deals, 1,239 decisions, longest prefix 1,747); ROUND never saw an event from another deal in the 613 decisions of one full match (longest prefix 126); NONE had an all-zero prefix in 448 decisions, blocking 1,228 events; the first switch reported by the probe agrees in every case with the position where the trajectory first diverges when actually playing with NONE (40 deals) or with ROUND (3 matches). After a SWAP replacement the prefix length equals that of the original stream (asserted in code).

## Results

### Strength

| Match | Sample | Net levels per round | 95% interval |
|---|---|---:|---|
| Single deal: FULL vs B11 | 1,000 deals | +0.076 | [-0.009, +0.162] |
| Single deal: NONE vs B11 | 1,000 deals | +0.114 | [+0.028, +0.198] |
| Single deal: FULL - NONE (paired on the same deals, both vs B11) | 1,000 deals | -0.037 | [-0.097, +0.022] |
| Single deal: FULL vs NONE | 1,000 deals | -0.015 | [-0.070, +0.042] |
| Full match: FULL vs ROUND | 185 pairs, 370 matches, 4,067 deals | -0.010 | [-0.071, +0.053] |

The full-match FULL vs ROUND win rate is 48.6% [44.6%, 52.7%]. The intervals of the three comparisons between FULL and the ablated conditions (the last three rows) all contain 0. The paired difference against B11 in the single-deal setting rules out "FULL wins more than 0.022 levels per round more than NONE"; smaller differences cannot be resolved here.

### Decision changes

| Comparison | Data | Decisions | Switch rate | Mean TV |
|---|---|---:|---|---|
| FULL vs NONE | Single deal, 2,000 deals | 72,192 | 1.48% [1.39%, 1.57%] | 0.0130 |
| FULL vs NONE | Full match, 20 matches 226 deals | 8,075 | 1.10% [0.90%, 1.32%] | 0.0107 |
| FULL vs ROUND | Full match, from deal 2 | 7,290 | 0.82% [0.59%, 1.07%] | 0.0072 |
| FULL vs SWAP | Full match, from deal 2 with a donor | 6,122 | 0.08% [0.02%, 0.15%] | 0.0009 |

Intervals are bootstrap by deal (single deal, 1,000 clusters) or by match pair (full match, only 10 clusters), recomputed by this report from `out/probe_*.records.jsonl.gz`. In the single-deal setting, decisions with TV > 0.1 are 1.0%, and those with TV > 0.3 are 0.003%.

**Nearly all switches happen where FULL was already hesitating** (grouped by the probability gap between FULL's own first and second candidates, `out/margin_analysis.txt`):

| Probability gap | Single-deal NONE | Full-match NONE | Full-match ROUND | Full-match SWAP |
|---|---|---|---|---|
| < 0.05 | 715 / 3,360 (21.3%) | 71 / 407 (17.4%) | 52 / 375 (13.9%) | 5 / 319 (1.6%) |
| 0.05-0.2 | 319 / 7,668 (4.2%) | 18 / 903 (2.0%) | 8 / 825 (1.0%) | 0 / 707 |
| 0.2-0.5 | 33 / 12,690 (0.3%) | 0 / 1,462 | 0 / 1,328 | 0 / 1,115 |
| >= 0.5 | 0 / 48,474 | 0 / 5,303 | 0 / 4,762 | 0 / 3,981 |

### SWAP control and deal number

- On the same 6,122 decisions: removing earlier deals (ROUND) gives mean TV 0.0074 and 55 switches; replacing them with another match's earlier deals (SWAP) gives mean TV 0.0009 and 5 switches. The difference is +0.0065 [+0.0060, +0.0070] (bootstrap by match pair). That is, **how long** the event stream is slightly changes the output, while **what specifically happened in the earlier deals** hardly changes the output.
- The FULL vs ROUND switch rate does not visibly rise with deal number: deal 2 is 0.78% (772 decisions), deal 10 and later is 0.92% (1,851); the mean TV falls from 0.0109 to 0.0073. FULL vs SWAP has 0 switches in deals 2-6 and 5 in deal 7 and later (out of 2,875 decisions), with mean TV no more than 0.0013 in every group. Each group is small, so no grouped intervals were computed.

### Evaluation cost per decision (`out/time_decision.txt`, 1 thread, one position with 67 legal actions)

| Prefix tokens | 100 | 300 | 600 | 1,000 | 1,500 | 2,000 |
|---|---:|---:|---:|---:|---:|---:|
| ms per decision | 1.8 | 9.2 | 32.3 | 87.2 | 193.5 | 353.9 |

B11 takes 0.5 ms on the same position. In full matches FULL's mean prefix is about 520-690 tokens (by batch), and at most 2,143; ROUND averages about 48. The first call with prefix 0 took 4.8 ms including warm-up and is not listed.

## Conclusions

1. **No measurable dependence on the history stream.** With the event stream removed, the intervals of the strength differences all contain 0; the greedy choice changes in only 1.1-1.5% of decisions, and almost all of those are cases where FULL's own first and second candidates differ by less than 0.2.
2. **No evidence that the model uses the content of earlier deals.** Replacing earlier deals with the content of another match changes only 0.08% of choices; when earlier deals are removed, the switch rate is 0.78% at deal 2 and 0.92% at deal 10 and later, with no visible rise with deal count (the groups are small, no intervals were computed, and small changes cannot be resolved).

This is a measurement of this one checkpoint against this one opponent, not a conclusion that "history has no value".

## Limitations

- **The ablated inputs are outside the training distribution.** The model always saw the full event stream in training, so what is measured here is how much it **depends** on the event stream, not how much worse a model trained without history would be.
- **The SWAP donors are also matches against B11.** What is swapped in is another stretch of history from the same opponent, so it tests whether the model remembers specific content, not whether it can recognize who the opponent is.
- **A single opponent, all greedy.** Only B11; the full-match part of the probe has only 10 pairs, 20 matches, so few clusters.
- **A hypothesis about the cause (not a finding)**: the opponents in training were all recent snapshots of this lineage, with almost identical behavior, so perhaps there were no opponent differences worth remembering, and the model did not learn to use history. This measurement cannot distinguish this explanation from others.

## Planned measurements not done

- Full matches under three conditions against B11: 192 pairs each of FULL / ROUND / NONE (`jobs_match.txt`); none was run. Only 12 FULL-vs-B11 matches were played, used as SWAP donors and not as a strength result.
- FULL vs ROUND was planned for 192 pairs, and 185 were completed.

## Code and artifacts

- No repository code was changed. The evaluation used the export at `b8c0c54` (`.work/longrun-batched-eval-2026-09-29/src-b8c0c54/`); B11 is `.work/runpod-longrun-2026-09-25/payload/artifacts/b11-main.pt` (`margin=0.0`).
- The kit is in `.work/history-ablation-2026-09-29/` (`.work/` is not in the repository): scripts `ablate_lib.py`, `run_strength.py`, `run_probe.py`, `verify_ablation.py`, `analyze_probe.py`, `summarize_strength.py`, `margin_analysis.py`, `time_decision.py`; results in `out/`: `strength_summary.txt|json`, `probe_analysis.txt`, `examples.txt` (the largest-TV example of each kind of switch), `verify.json`, the per-decision probe records `probe_*.records.jsonl.gz`, the per-match records `match_*` and `dup_*`. `margin_analysis.txt` and `time_decision.txt` were generated by the corresponding scripts while writing this report.

## Relation to STAGE_C T7

T7 in `docs/archive/STAGE_C_TODO.md` says "history-use controls pending". This is a post-hoc ablation (a dependence measurement) of the existing main-line endpoint, not the "reduced-history group controlled from the start of training" that T7's acceptance requires, so T7's status was not changed.

## Next steps (options listed, no choice made)

1. **Add opponent differences within this lineage**: for example, use a pool of archived snapshots so opponents actually behave differently.
2. **Add an auxiliary objective that can only be completed by reading the event stream**: for example, predicting which snapshot each seat is playing.
3. **Two zero-cost diagnostics**: whether the accuracy of the auxiliary response head depends on the event stream (using the same ablation); and how much it would be worth if the model were told the opponent identity directly.

Boundary: `docs/DESIGN.md` specifies that styled bots and MLPs are used for evaluation only, and their trajectories must not enter training, auxiliary data or the training pool. The opponent differences above can come only from the Transformer's own lineage.
