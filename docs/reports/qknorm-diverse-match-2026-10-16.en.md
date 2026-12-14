[中文](qknorm-diverse-match-2026-10-16.md) | **English**

# Diverse old opponent pool: full-match FULL/ROUND ablation at two endpoints (2026-10-16)

Status: **All 2,048 matches are complete; the public paths of both endpoints are affected by the history scope. The control has a weak positive win-rate signal of +3.91 pp, but it did not pass the predefined two-primary-comparison threshold; norm16 shows no cross-deal win-rate gain.** The user authorized only a frozen
evaluation: no training, no change to the production implementation, mainline checkpoints or existing jobs.

## Fixed design

This follows the [public-history prediction check with diverse old models](public-history-diverse-2026-10-16.en.md). That round
confirmed that the public behavior of the first three deals carries a small amount of follow-up prediction information, but did not test whether the current actor can turn it into match gains. This round only changes the opponent pool of the original [neighbor-pool FULL/ROUND ablation](qknorm-match-ablation-2026-10-16.en.md),
keeping the two endpoints, the history scope, sampling, pairing and the primary statistical method.

- The two endpoints are still u94608 from the isolated 120-update continuation:
  the original qk-both control, and norm16 after a one-time norm-16 / Adam `m/a, v/a²` transfer. Both are frozen, with no further scaling,
  optimization or new snapshots. The checkpoint SHA256s are
  `a3d5e42ea6f6dc9a4b514f1bce948a061ee4be0b08c376dc8ce659ccf46948c7` and
  `64d3fbd56bb7ea6968a4a54b3b7fd06f9d505c844920b2aa7c8636e4bcb22bdb`.
- The four models independently selected last round, **u2623, u20264, u35588, u86800**, are fixed and are not reselected by this round's win rates.
  Each match has a fixed identity among the four, the two opponents use the same model and are always FULL; each keeps its original configuration/weights.
  `47241..47244` are only compatible evaluation category labels, not native neighbor snapshot identities; the real
  checkpoint path, update, checkpoint SHA and acting SHA are fixed by last round's `selected.json`
  and this round's per-wave metadata.
- The two teammates both use FULL (the public sequence of the whole match) or ROUND (the public sequence of the current deal, including exchanges);
  the ROUND encoder/reader restarts from the current deal, carries no cross-deal KV cache, but keeps the real
  deal number. Game state, level, the public roles of the previous deal and normal private observations are not reset. Opponents are not truncated along with them.
- **256 match seeds × two team swaps = 512 matches per condition**, 2,048 matches over the four conditions.
  Each opponent has 64 seeds × 2 matches per condition, balanced. 16 waves, 32 slots per wave, main seed
  16102671; each seed/seat has an independent sampling stream, temperature 1, fixed tribute heuristic.
- The seeds of the previous round's public prediction check are reused, and the four conditions are paired match by match; FULL must exactly rerun its existing
  1,024 match records. **The FULL replay is not a new independent strength sample**; what this round adds is the ROUND
  counterfactual on the same cases and the full paired comparison. No samples were chosen by earlier win rates, and the actor was not changed because of the prediction check.
- The first match of every scheduled slot must finish completely, without picking those that finish first; at most
  20,000 vector steps per wave/condition, 1,800 seconds per worker, four single-threaded local CPU workers, a fixed
  16 waves, no automatic sample expansion or resubmission, no new training/GPU jobs.

## Checking "affects play" and "helps win"

Hard checks: the first-deal action summaries of FULL and ROUND at the same endpoint must be exactly identical match by match; FULL must be identical field by field to last round's records
against the same opponent. In addition, a hash is taken of the **actual public actions** (including automatic passes) of the whole match,
using only the deal number, seat, phase, public remaining card counts and public action encodings, without reading the forced flag. Different whole-match hashes
mean that under a fixed seed the two history scopes produced different public paths, which does not prove that useful
opponent modeling was learned; identical hashes also do not prove that all policy probabilities are exactly the same.

Primary metric: full-match win rate of each endpoint **FULL−ROUND**; with the whole seed as the cluster, keeping the
team swap and the joint pairing across the four conditions, bootstrapped 20,000 times within the four opponent strata. The 95% interval is reported, plus
the 97.5% intervals of the two primary comparisons, used for the Bonferroni family-wise
95% judgment. An interval that contains zero means a positive gain is not established; it does not mean equivalence or that history is entirely unused.

The history-gain interaction of the norm scheme relative to the control, the difference between the two endpoints under FULL, the point estimates for each opponent
stratum, and return/match length are secondary metrics, and none of them replaces the primary win-rate conclusion.

FULL/ROUND change the cross-deal content, the encoder context and the positions at the same time; even if the net gain is positive, it cannot
simply be interpreted as "recognized the opponent's habits". The four old models differ in strength; this holds only for this frozen pool, the two fixed
short-range endpoints and the current sampling rules, and does not represent the mainline or a larger training budget.

## Implementation, privacy boundary and evidence

Entry point: [bench/qknorm_diverse_match.py](https://github.com/XiyaoWang0519/GuanZero/blob/767f7f9e15f9794e7360749d658ac8d704909059/bench/qknorm_diverse_match.py).
It reuses the original `EvalCollector`'s sampling, the ROUND store/key/cache and `run_wave`, builds the actor input through the existing
metadata path that does not read `hidden_counts`, and only then cuts the teammates' prefix
to the current round; opponents still get the full prefix. Players see their own cards as normal; the analysis/trajectory recorders
do not read private cards, the candidate set or forced, and do not export private observations/candidates; there is no trainer or optimizer.

Three new checks: only the teammates' prefix changes under FULL/ROUND (two parameterization cases), and the public
hash does not read private attributes and can detect a change in public play; together with the existing sampling/statistics/privacy checks, **14 passed**.
The old statistics script and the training/model/cache/native sources keep their original SHAs.

The primary statistics call the unchanged `bench/qknorm_match_summary.py` directly; the outer layer first verifies that the new pool matches the selection
manifest exactly. The `parent` compatibility field in the metadata only refers to the common parent of the two learners
and does not mean the four old opponents come from that parent's resident pool; a separate `parent_note` states this.

Local evidence: `.work/qknorm-diverse-match-2026-10-16/`, containing `protocol.json`,
`results/wave-00..15/`, logs, manifests and summaries; this directory is ignored and is not a portable dependency.

## Results

### Completeness and behavioral effect

All 16 workers exited with code 0 and took **289.73 seconds**. All scheduled **2,048 matches, 20,593 deals and
1,442,292 explicit decisions** finished (including fixed exchange actions, excluding the engine's internal automatic passes); the longest
match was 24 deals, with no timeouts, illegal actions or non-finite probability anomalies, and no excluded/replaced matches.

The 512 FULL matches at each of the two endpoints are identical field by field to the full records of last round's different old opponents, a total of
**1,024 exact FULL replays**; the whole-match hashes were then independently recomputed from last round's 944,584 raw public events,
and they match this round's FULL hashes match by match for all 1,024 matches. **All 1,024 pairs of FULL/ROUND first-deal action summaries are identical.**
Whole-match public action hashes for the same endpoint, same seed/team: control **512/512 pairs differ**, norm16
**512/512 pairs differ**. So changing the cross-deal context did change the actual public path; the win-rate result can no longer be explained by "the two
views play exactly the same". This count does not by itself prove that the model is recognizing opponent habits, and identical/different hashes
do not directly measure the policy-probability difference or the value of that difference.

The SHAs of the model/endpoint/opponent checkpoints and of the owning implementation/native extension are unchanged; the roster/source/sampling metadata of the four conditions
is the same in every wave. The new prefix tests confirm that ROUND truncates only the teammates, that the opponents' prefix is still FULL, and that the sampler does not read hidden counts; in total 14 instrument tests pass.

### Primary metric: full-match win rate

| Endpoint | FULL | ROUND | FULL−ROUND | Paired 95% CI | 97.5% CI for the predefined two comparisons |
|---|---:|---:|---:|---:|---:|
| Original qk-both control | 374/512 = 73.05% | 354/512 = 69.14% | +3.91 pp | [+0.20, +7.62] pp | [−0.20, +8.01] pp |
| norm16 / moment transport | 366/512 = 71.48% | 372/512 = 72.66% | −1.17 pp | [−5.27, +2.93] pp | [−5.86, +3.52] pp |

For the control, FULL wins while ROUND loses / the reverse is **65 / 45**, a net of 20 more matches won; for norm16 it is
**50 / 56**, a net of 6 fewer matches won. The former's single-comparison 95% interval is slightly above zero, a positive sign; but this round
agreed in advance to check both endpoints and to control the two primary comparisons with the 97.5% interval, which still crosses zero, so it **has not passed the
predefined positive-gain threshold**. One cannot switch to the single-comparison threshold after the fact to declare the gain established; nor should the positive signal be erased by
writing "the original shows no sign of gain at all".

The norm16 point estimate is negative, but the interval allows several percentage points in either direction, so one cannot declare its history harmful or
ROUND and FULL equivalent. At present neither endpoint is enough to support a long-training or mainline adoption decision.

### Endpoint comparison and opponent strata (secondary/descriptive)

The history-gain interaction of norm16 relative to the control is **−5.08 pp**, 95% CI
**[−10.16, 0.00] pp**, 97.5% CI **[−10.94, +0.78] pp**; there is no evidence that norm 16 strengthens
the cross-deal gain. Under FULL, the win-rate difference of norm16 relative to the control is **−1.56 pp**, 95%
CI **[−5.66, +2.54] pp**; a strength difference between the two endpoints is not established.

Each of the four opponents accounts for 128 matches per condition; only the FULL−ROUND point estimates are reported below, and no single stratum is picked as the main conclusion:

| Frozen opponent | control | norm16 |
|---|---:|---:|
| u2623 | +0.78 pp | 0.00 pp |
| u20264 | +3.12 pp | −4.69 pp |
| u35588 | +7.81 pp | −1.56 pp |
| u86800 | +3.91 pp | +1.56 pp |

| Condition | Mean deals per match | Mean cumulative return per match | Mean over matches of the per-deal mean return |
|---|---:|---:|---:|
| control FULL | 10.174 | +5.3574 | +0.7310 |
| control ROUND | 10.234 | +5.0391 | +0.6952 |
| norm16 FULL | 10.043 | +5.6094 | +0.7601 |
| norm16 ROUND | 9.770 | +5.9668 | +0.8209 |

These returns are descriptive metrics; they did not replace the predefined full-match win rate. The absolute win rates of both endpoints are higher than in the earlier
neighbor pool, but this does not mean the model suddenly became stronger: this round switched to clearly different old opponents of varying strength. To compare the value of history one must look at FULL−ROUND within the same pool, not at absolute win rates across pools.

### In plain words, and the stopping point

**History changes how the model plays; the original shows a slight sign that "remembering the whole match helps win more", and norm 16 does not.**
The original wins 20/512 more matches, but by the standard agreed in advance of checking both arms at once, the evidence is still short, and one cannot declare
it established. Norm 16 shows no better ability to turn history information into win rate.

Combined with last round, three things can now be told apart: the public history of this batch of opponents does contain predictable clues;
the actor's public path is indeed affected by the history scope; but a **reliable net match gain is still not established**. This is neither
"the model completely ignores history" nor proof that "the model already effectively recognizes and exploits opponent habits".
This round does no training, changes no production implementation or mainline, adds no matches, and schedules no next step automatically.

In the evidence directory, `summary.json` holds the output of the original statistics code and the whole-match path counts, and `workers.json`
holds each worker's exit status; `results/wave-00..15/{metadata.json,waves.jsonl,complete.json}`
are the raw per-match records and completion markers. `source-manifest.json`, `evidence-manifest.json` and
`validation.json` hold the source/evidence SHAs and the independent count verification.

Recompute:

```sh
PYTHONPATH=.claude/worktrees/heuristic-kirch-e482e8:python:oracle:. \
  .work/external/danlm-venv/bin/python bench/qknorm_diverse_match.py \
  --output .work/qknorm-diverse-match-2026-10-16 --summarize
```
