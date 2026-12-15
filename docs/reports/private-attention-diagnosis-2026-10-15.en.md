[中文](private-attention-diagnosis-2026-10-15.md) | **English**

# Main-Line Private Attention Diagnosis: Saturation, Landing Positions, History Sensitivity and Per-Module Learning (2026-10-15)

Status: measured (Mac CPU, completed 2026-10-15 12:58 Toronto time). Read-only diagnosis: no training code was changed,
no main-line job was touched, and no GPU was used.

## Scope

- **There is only one input**: the rank 1 failure fixture of 2026-10-14
  (`.work/stack-fixture-2026-10-14/rank1-fixture.pt`, SHA256 `9c3d1018…2cd8`),
  8 matches, 328 decisions, in 2 length groups. All the numbers below compare **the same minibatch under different historical weights**
  and do not represent all training inputs. Match 6 has only deal 0 (prefix 0–79) and has no "earlier deals".
- **Weights**: m5-u58528, m6-u66092, m7-u73780, u74028, u74648, m8-u81344, u86800, and
  the isolated diagnostic actor bundled with the fixture (from the 7220 diagnostic job; its update number was not checked in this report).
  u74028 is before the gradient blow-up window (u74484–u77584, see the [incident report](main-gradient-blowup-2026-10-15.en.md)),
  u74648 is inside the window, and m8 and u86800 are after the math SDPA fix.
- **Operator under test**: the masked SDPA in `HistoryActor._attend_by_match` (one call per length group, 2 calls in total).
  Statistics take only valid decision rows (taken out by `local_match`/`match_rank`), excluding padding slots; the visible positions of each row are
  `0..prefix`, position 0 is BOS, and position `s` encodes the first `s` tokens. Check: the model's actual mask agrees with
  `arange <= prefix` row by row; repeated forwards with the same weights give a candidate log-prob difference of 0.
- Scores are recomputed in FP64 from the captured FP32 q/k (`q·k/√16`). Gradients use CPU math SDPA, consistent with the 2026-10-14 CPU
  replay (the fixture actor's outcome loss is 3.16934, the same as that report's 3.1693379879).

## Conclusions (Measured vs. Inferred)

**Measured:**

1. **Every head under every set of weights is a hard one-hot.** The 99th percentile of per-row entropy is ≤ 2.7e-7 nats, and the 1st percentile of maximum probability is
   ≥ 0.99999998. The FP64 score gap between top-1 and top-2 is at least 113 times the FP32 ulp, **rows with a gap below 1 ulp are 0%**,
   and not one row has a different FP32 and FP64 argmax. So this is not "near-tie" saturation but saturation with an enormous gap.
   From m7 on, the minimum gap of every head is ≥ 293 nats, beyond the FP32 `exp` underflow bound (about 104), so the FP32 softmax
   is therefore an **exact** one-hot. m5 was already one-hot (only head 7 has rows with a minimum gap of 3 nats),
   so saturation predates the blow-up window.
2. **The landing position is decided by the match, not by the decision.** For all decisions of the same match, the same head almost always picks the same
   absolute position (the number of distinct landing positions per length group ≈ the number of matches; the only exception is match 6, whose prefix grows from 0).
   The landing position is not the last visible token (≤ 2%), and is rarely in the current deal; some heads land on BOS, and the others on a fixed token
   in the earlier deals, neither its in-deal index nor its distance to the end being fixed. The number of heads landing on BOS jumps with the weights:
   m5 0/8, m6 3/8, m7, u74028, u74648 6/8, m8 0/8, u86800 7/8 (only head 7 reads history),
   fixture actor 1/8. The BOS encoding is exactly the same across the 8 matches, so a head landing on BOS outputs a constant.
3. **The cause is on the query side: the direction of q barely changes with the decision.** The median of the pairwise cosines of each head's q across the 328 decisions
   is ≥ 0.9994; replacing each row's q with the in-batch mean q leaves the argmax unchanged in 100% of rows (91% for m6 head 7).
   The input of q_proj (private MLP output + seat, with no LayerNorm before it) has a median norm of 0.9k–5.3k, of which the mean component
   is the vast majority; the largest singular value of q_proj goes 56 (m5) → 224 (m7) → 235 (u86800), with the second at about 20.
   That is, which history position is selected is determined almost only by the key, independent of that decision's private state.
4. **Changing the history content moves the landing position, but the policy barely changes.** On the 7 matches with earlier deals (296 decisions),
   replacing or shuffling the content of the earlier-deal tokens: among (row, head) pairs whose original landing was not on BOS, 85%–100% have an argmax move,
   and the median relative change of the encoding at the selected position is 0.01–1.1; but the median relative change of the attention block output (after out_proj) is only
   0.09%–5%,
   the median policy TV is 1e-4–2e-3, the 95th percentile ≤ 0.019 and the maximum ≤ 0.077, and the greedy choice changes in
   0–2 of the 295 decisions with options (each change is a decision whose first-second candidate probability difference was ≤ 0.1). The **positive control** (shuffling the whole stream including the entire current deal)
   gives a policy change of the same magnitude as changing only the earlier deals. The unperturbed match 6 changes by exactly 0 under the first two perturbations.
5. **q/k receive no gradient under the math backend.** On this fixture, the q_proj and k_proj gradient norms of all weights from m7 on
   are exactly 0 (for both the outcome loss and the on-policy PPO loss); m5/m6 have gradients of order 1e-3 only in head 7 (and for m6 also 1e-9 in head 5).
   The gradients of v_proj, out_proj, the private MLP and the decision head are normal; the history encoder's gradients are
   0.005–0.16, two orders of magnitude smaller than the private MLP's (about 4).
6. **Adam state (covering all training minibatches, not just this fixture):** on u86800 the median √v of q, k for heads 0/1/4/5 is 8.4e-22.
   This is the fixed point of `v ← 0.999 v` among FP32 subnormals: decaying to here from m8's √v≈1e-7 takes
   at least about 65 thousand optimizer steps without real gradients (165 thousand steps from m8 to u86800 in all). The median |m|/√v of m8's q, k
   is already 0.000. By contrast, before the blow-up window, the median q, k |m|/√v of heads 0/4 of m7 and head 0 of u74028
   is 0.28–0.49 (same-sign gradients persisting), while the exact gradient of these heads on this fixture is 0.
7. **Parameter change:** from m6 to m7 (7,688 updates) the relative change of q_proj and k_proj is 2.2 and 3.2 times (norms 77→226, 54→197),
   mainly in heads 0/1/3/4/5/6. From m8 to u86800 (5,456 updates), the q, k of heads 0/1/3/4/5/6 landing on BOS
   changed only 0.2%–1.3%, while the q, k of head 2 and head 7 changed 12%–26%; over the same period v_proj changed 21%, out_proj 26%,
   the history encoder layers 28%–37%, the next head 36%, and the decision head 13%.

**Inferred (unconfirmed):**

- For the narrow scope of **q/k** of heads 0/1/3/4/5/6 on u86800, four pieces of data point the same way on this fixture:
  one-hot, landing on the constant BOS, insensitive to history content (by construction), exact gradient 0, and the Adam record showing a long period without gradient.
  One can say "the selection of these heads is fixed to BOS on this fixture, and their q/k have not been learning recently".
  This **cannot** be generalized to "the private attention module has degraded" or "is no longer learning": head 7 (and before it head 2) still reads history positions,
  v_proj/out_proj/the encoder are still changing markedly, and the BOS landing was not measured on other inputs.
- The influence of the history stream on the policy is small for all weights measured (median TV ≤ 2e-3), which is consistent in direction with the September 29 SWAP conclusion,
  but this report did not measure u2623, so it cannot be used to explain the September 29 result.
- Before the blow-up window, the Adam state of q/k has persistent same-sign momentum while the exact gradient is 0. An explanation compatible with the trigger report is that
  during training these gradients came from the probability reconstruction error of the efficient SDPA backward at large scores; they may also have come from unsaturated rows
  outside this fixture. This report cannot tell them apart. After the fix, the second moment of q/k decayed all the way down, which is compatible with the former explanation but is not proof.
- The landing positions jump as a whole between adjacent weights (m8 reads history everywhere, u86800 has seven heads back on BOS), while q/k changed only 2–3%.
  At the scale of scores of 1e7–1e8 and gaps of 1e3–1e7 nats, a 2% change in q/k or a change in the encoder's keys is enough to flip
  the argmax, and this report cannot attribute it.

## Method

### Saturation and Landing Position
For each call, each head and each valid row (with at least 2 visible positions), compute the entropy and maximum probability of the FP64 softmax,
the FP64 top-1 − top-2 score gap, and the ratio of that gap to the FP32 ulp at the top-1 score (`2^(e−24)`, e being the frexp exponent).
Landing position: the offset of the argmax relative to the prefix (0 = the last visible token), whether it is BOS, which deal it is in (the current deal =
the deal of the last visible token), relative position argmax/prefix, the number of distinct positions hit per match, and the probability mass on BOS /
the last token / the current deal / earlier deals.

### History Perturbation
For each match, take the deal r0 of its earliest decision, and define all tokens before r0 as "earlier deals" (matches 0–7 have
646/594/273/781/205/261/0/258 tokens). Only token content is changed, while the deal number, phase labels, length and prefix stay the same:

- `swap_earlier`: replace with the first N tokens of the token stream concatenated from the other 7 matches in turn (following the September 29 SWAP:
  change only the content of the earlier deals, with length unchanged);
- `shuffle_earlier`: randomly shuffle the token order within the earlier deals (seed 20261015);
- `shuffle_all_positive_control`: shuffle the whole stream (including the current deal), as the positive control.

Measurements: the relative change of the `stream_norm` encoding at the original argmax position, the relative change of each head's SDPA output,
the relative change of the out_proj output, the decision state, all candidate log-probs (TV, KL, maximum |Δlogp|, the chosen action's
|Δlogp|, greedy change), and whether the argmax moved.

### Per-Module Learning
Modules: q_proj, kv_proj split into k (first 128 rows) and v (last 128 rows), out_proj, the encoder embedding, each encoder
layer (further split into attn/ffn/norm), the encoder's final norm, the private MLP+seat, the private block (attention_norm/
feed_forward/output_norm), the decision head (action_tower+fusion), and each auxiliary head; q and k are additionally split by head.
Parameter change is ‖Δ‖ and ‖Δ‖/‖θ_before‖. Gradients come from one backward under math SDPA: the outcome loss (same as the 10-14 replay)
and the on-policy PPO loss (`ratio = exp(logp − logp.detach())`, i.e. the PPO gradient at ratio=1; advantages normalized with the fixture's
`advantage_moments`, behavior weight clamp 1.0, entropy coefficient 0.03). The old logp stored in the fixture is not used to compute
the ratio because it belongs to the fixture actor, and for other historical weights most gradients would be clipped away. All 7 checkpoints carry
`optimizer['actor']` (a single param group, lr 3e-4, eps 1e-8, parameter order consistent with `named_parameters`,
shapes asserted); for each module the median and mean of √v and |m|/√v are reported (elements with v equal to 0 are excluded from the ratio).

## Results

### 1. Saturation (two calls, worst value over 8 heads)

| Weights | Max of 99th-percentile entropy (nats) | Min of 1st-percentile max probability | Min gap (nats) | Min gap / FP32 ulp | Rows with gap < 1 ulp | Range of median top-1 \|score\| |
|---|---:|---:|---:|---:|---:|---|
| m5-u58528 | 5.6e-36 | 1.000000000 | 2.98 | 3.1e3 | 0% | 5.4e4–3.4e5 |
| m6-u66092 | 1.8e-7 | 0.999999991 | 1.97 | 252 | 0% | 6.7e4–7.4e5 |
| m7-u73780 | 0 | 1.000000000 | 4.6e3 | 1.5e5 | 0% | 2.5e5–7.7e7 |
| u74028 | 2.6e-154 | 1.000000000 | 293 | 3.8e4 | 0% | 3.0e5–8.1e7 |
| u74648 | 0 | 1.000000000 | 634 | 1.0e4 | 0% | 5.6e5–1.3e8 |
| m8-u81344 | 0 | 1.000000000 | 1.1e3 | 286 | 0% | 1.8e5–1.7e8 |
| u86800 | 0 | 1.000000000 | 2.4e3 | 7.8e4 | 0% | 3.2e5–1.1e8 |
| fixture actor | 2.7e-7 | 0.999999986 | 17.1 | 113 | 0% | 1.5e5–3.3e8 |

The minimum gap of each head (nats); only m5 head 7 (3), m6 head 5 (21) and head 7 (2), and
fixture actor head 7 (17) are below 104:

| Weights | h0 | h1 | h2 | h3 | h4 | h5 | h6 | h7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| m5 | 1.6e3 | 1.0e3 | 196 | 472 | 165 | 1.1e3 | 228 | 3 |
| m6 | 1.2e5 | 5.2e4 | 1.8e3 | 217 | 1.7e5 | 21 | 399 | 2 |
| m7 | 1.1e7 | 2.3e7 | 4.8e3 | 1.7e7 | 1.9e7 | 2.1e7 | 5.8e6 | 4.6e3 |
| u74028 | 1.3e7 | 2.6e7 | 293 | 2.3e7 | 2.3e7 | 2.5e7 | 7.5e6 | 2.5e3 |
| u74648 | 3.9e6 | 8.9e6 | 634 | 8.9e6 | 9.3e6 | 9.5e6 | 3.0e6 | 3.1e4 |
| m8 | 9.2e3 | 1.1e5 | 1.9e3 | 2.8e5 | 2.0e4 | 3.3e4 | 1.1e3 | 3.6e3 |
| u86800 | 4.8e6 | 1.3e7 | 7.4e4 | 7.9e6 | 9.6e6 | 6.9e6 | 3.7e6 | 2.4e3 |
| fixture actor | 2.1e3 | 9.8e3 | 7.7e4 | 4.0e3 | 7.6e3 | 1.8e3 | 1.9e3 | 17 |

### 2. Landing Positions

B = all valid rows land on BOS; otherwise "BOS share / earlier-deals share / last-visible-token share / number of distinct
(match, position) combinations". The 8 matches fall into 2 groups, so with "one fixed position per match" the number of combinations is about 8, plus a few
produced by match 6's growing prefix.

| Weights | h0 | h1 | h2 | h3 | h4 | h5 | h6 | h7 |
|---|---|---|---|---|---|---|---|---|
| m5 | 9/90/0/9 | 7/90/0/10 | 0/91/2/18 | 0/80/1/15 | 4/90/0/14 | 1/79/1/14 | 0/82/2/18 | 0/91/2/18 |
| m6 | B | B | 0/80/2/15 | 0/77/1/12 | B | 0/91/0/10 | 5/85/2/15 | 0/91/0/10 |
| m7 | B | B | 0/90/2/17 | B | B | B | B | 0/70/0/9 |
| u74028 | B | B | 0/90/2/22 | B | B | B | B | 0/70/1/10 |
| u74648 | B | B | 0/91/1/20 | B | B | B | B | 0/91/0/8 |
| m8 | 0/84/1/13 | 3/84/1/12 | 9/74/0/8 | 0/84/1/13 | 3/84/1/12 | 0/84/1/14 | 3/84/1/12 | 0/90/1/10 |
| u86800 | B | B | B | B | B | B | B | 0/91/1/15 |
| fixture actor | 0/77/0/15 | 0/87/0/16 | B | 0/87/0/16 | 0/80/1/18 | 0/87/0/16 | 0/74/2/17 | 0/57/2/21 |

(Each entry is a percentage; the part of "earlier deals" short of 100% is mainly match 6, which has only the current deal.)

- Non-BOS landings are almost all tokens of the play phase (phase 3), with in-deal index from 0 to 110 and no fixed offset.
  Head 2 of m8 lands on the first token (phase 1) of some deal in matches 0, 2 and 5.
- Different heads often land on the same position: heads 0/1/3/4/5 of m8 pick the same token in every match.
- Per-match, per-head landing positions (absolute position, deal, phase, in-deal index, token nonzero features) are in `landing.json`.

Mechanism check (`mechanism.json`, `query_norm.json`):

| Weights | Median pairwise q cosine (worst head) | Argmax unchanged after replacing with mean q (worst head) | Median query input norm | Of which mean component | Median residual norm | q_proj σ1 / σ2 |
|---|---:|---:|---:|---:|---:|---|
| m5 | 0.9994 | 100% | 942 | 911 | 244 | 56 / 12.6 |
| m6 | 0.9995 | 91% | 1,062 | 1,027 | 272 | 71 / 13.0 |
| m7 | 0.9998 | 100% | 1,789 | 1,758 | 317 | 224 / 19.8 |
| u74028 | 0.9998 | 100% | 1,907 | 1,881 | 315 | 228 / 19.7 |
| u74648 | 0.9999 | 100% | 2,750 | 2,740 | 353 | 232 / 19.5 |
| m8 | 0.9999 | 100% | 3,140 | 3,156 | 473 | 234 / 19.6 |
| u86800 | 0.9999 | 100% | 2,726 | 2,696 | 422 | 234 / 19.6 |
| fixture actor | 1.0000 | 100% | 5,349 | 5,378 | 630 | 235 / 19.6 |

The key norm at a non-BOS landing is usually 1.5–10 times the median over visible positions (m7 head 0: 1,080 vs 144); on m8 and
the fixture actor the two are close, showing that the landing position is not always determined by the key norm.

### 3. History Sensitivity (296 decisions of the 7 perturbed matches, 295 of them with ≥2 candidates)

| Weights | Perturbation | Argmax moved (all heads) | Median relative change of encoding at selected position (non-BOS) | Head output relative change median / 95% | Median attention block output relative change | TV median / 95% / max | Median chosen-action \|Δlogp\| | Greedy changes |
|---|---|---:|---:|---|---:|---|---:|---:|
| m5 | swap_earlier | 98% | 0.97 | 0.82 / 2.0 | 0.051 | 0.0022 / 0.018 / 0.051 | 0.0033 | 2 |
| m5 | shuffle_earlier | 97% | 1.1 | 0.81 / 1.8 | 0.053 | 0.0023 / 0.017 / 0.049 | 0.0031 | 2 |
| m5 | shuffle_all (positive control) | 100% | 1.2 | 0.67 / 1.7 | 0.058 | 0.0018 / 0.015 / 0.040 | 0.0031 | 1 |
| m6 | swap_earlier | 56% | 0.55 | 0.35 / 3.3 | 0.051 | 0.0009 / 0.013 / 0.026 | 0.0016 | 0 |
| m6 | shuffle_earlier | 58% | 1.1 | 0.24 / 3.0 | 0.047 | 0.0012 / 0.018 / 0.069 | 0.0017 | 2 |
| m6 | shuffle_all (positive control) | 62% | 1.1 | 0.55 / 2.5 | 0.051 | 0.0013 / 0.014 / 0.031 | 0.0018 | 1 |
| m7 | swap_earlier | 24% | 0.89 | 0 / 1.4 | 0.032 | 0.0011 / 0.014 / 0.035 | 0.0021 | 1 |
| m7 | shuffle_earlier | 25% | 0.83 | 0 / 1.7 | 0.025 | 0.0012 / 0.015 / 0.036 | 0.0018 | 1 |
| m7 | shuffle_all (positive control) | 25% | 0.88 | 0 / 1.8 | 0.045 | 0.0014 / 0.017 / 0.033 | 0.0022 | 2 |
| u74028 | swap_earlier | 24% | 0.88 | 0 / 1.2 | 0.025 | 0.0013 / 0.013 / 0.076 | 0.0018 | 0 |
| u74028 | shuffle_earlier | 22% | 0.67 | 0 / 2.4 | 0.026 | 0.0015 / 0.017 / 0.052 | 0.0026 | 0 |
| u74028 | shuffle_all (positive control) | 25% | 0.88 | 0 / 2.1 | 0.027 | 0.0014 / 0.011 / 0.027 | 0.0018 | 0 |
| u74648 | swap_earlier | 24% | 0.73 | 0 / 1.6 | 0.018 | 0.0015 / 0.017 / 0.077 | 0.0022 | 1 |
| u74648 | shuffle_earlier | 35% | 0.84 | 0 / 1.5 | 0.019 | 0.0013 / 0.018 / 0.059 | 0.0018 | 2 |
| u74648 | shuffle_all (positive control) | 28% | 0.88 | 0 / 1.3 | 0.020 | 0.0014 / 0.019 / 0.041 | 0.0022 | 1 |
| m8 | swap_earlier | 94% | 0.19 | 0.52 / 1.9 | 0.0062 | 0.0004 / 0.0083 / 0.031 | 0.0010 | 0 |
| m8 | shuffle_earlier | 92% | 0.21 | 0.54 / 1.5 | 0.0068 | 0.0005 / 0.0062 / 0.029 | 0.0008 | 0 |
| m8 | shuffle_all (positive control) | 100% | 0.20 | 0.59 / 4.9 | 0.021 | 0.0014 / 0.016 / 0.041 | 0.0028 | 2 |
| u86800 | swap_earlier | 12% | 0.60 | 0 / 1.2 | 0.0033 | 0.0003 / 0.0040 / 0.033 | 0.0004 | 0 |
| u86800 | shuffle_earlier | 12% | 0.66 | 0 / 1.1 | 0.0036 | 0.0003 / 0.0069 / 0.034 | 0.0005 | 0 |
| u86800 | shuffle_all (positive control) | 12% | 0.48 | 0 / 1.1 | 0.0065 | 0.0003 / 0.0056 / 0.014 | 0.0007 | 0 |
| fixture actor | swap_earlier | 82% | 0.012 | 0.0025 / 0.0062 | 0.0009 | 0.0001 / 0.0023 / 0.008 | 0.0001 | 0 |
| fixture actor | shuffle_earlier | 78% | 0.016 | 0.0024 / 0.0066 | 0.0011 | 0.0001 / 0.0026 / 0.010 | 0.0001 | 0 |
| fixture actor | shuffle_all (positive control) | 87% | 0.017 | 0.0025 / 0.0061 | 0.0008 | 0.0001 / 0.0022 / 0.010 | 0.0001 | 0 |

- The denominator of "argmax moved" includes heads landing on BOS (which by construction cannot move), so m7–u74648 are about 2/8 and
  u86800 is 1/8; looking only at original non-BOS landings, the moved fraction is 85%–100% (`argmax_changed_fraction_excluding_bos_argmax`
  in `attention.json`).
- The fixture actor's encoder sensitivity to content perturbation (0.01–0.02) is one to two orders of magnitude lower than the other weights' (0.2–1.2);
  it comes from the diagnostic job after the blow-up window, and this report does not explain the reason.
- There are 0–2 greedy changes in total, and the original first-second candidate probability gap of the changed decisions was 0.005–0.099.

### 4. Per-Module Learning

Relative parameter change ‖Δ‖/‖θ_before‖ (the number of updates between the two points in parentheses):

| Module | m5→m6 (7,564) | m6→m7 (7,688) | m7→u74028 (248) | u74028→u74648 (620) | m8→u86800 (5,456) |
|---|---:|---:|---:|---:|---:|
| q_proj | 0.351 | 2.234 | 0.030 | 0.037 | 0.020 |
| k_proj | 0.393 | 3.216 | 0.037 | 0.043 | 0.032 |
| v_proj | 0.549 | 0.444 | 0.097 | 0.164 | 0.215 |
| out_proj | 0.418 | 0.429 | 0.075 | 0.119 | 0.259 |
| Encoder embedding | 0.150 | 0.140 | 0.024 | 0.037 | 0.185 |
| Encoder layer 0 | 0.257 | 0.246 | 0.044 | 0.077 | 0.281 |
| Encoder layer 1 | 0.325 | 0.297 | 0.048 | 0.084 | 0.292 |
| Encoder layer 2 | 0.265 | 0.262 | 0.044 | 0.076 | 0.372 |
| Encoder layer 3 | 0.287 | 0.310 | 0.041 | 0.062 | 0.345 |
| Encoder final norm | 0.101 | 0.630 | 0.021 | 0.058 | 0.065 |
| Private MLP + seat | 0.274 | 0.264 | 0.058 | 0.099 | 0.206 |
| Private block norm/ffn | 0.250 | 0.240 | 0.056 | 0.081 | 0.188 |
| Decision head | 0.215 | 0.194 | 0.033 | 0.048 | 0.134 |
| next head | 0.213 | 0.183 | 0.029 | 0.042 | 0.356 |
| outcome head | 0.236 | 0.220 | 0.047 | 0.067 | 0.164 |

q, k by head: in m8→u86800, q of heads 0/1/3/4/5/6 is 0.002–0.007 and k is 0.003–0.013; q/k of head 2
are 0.18/0.26, and of head 7 0.12/0.24. In m6→m7, q of heads 0/1/3/4/5/6 is 1.1–4.7 and k is 2.0–5.1,
while head 2 and head 7 have only 0.20–0.34.

Gradient norms under the math backend (this fixture, one backward):

| Module | m5 | m6 | m7 | u74028 | u74648 | m8 | u86800 | fixture actor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| outcome loss | 2.641 | 2.546 | 2.954 | 2.962 | 3.020 | 2.821 | 2.947 | 3.169 |
| q_proj | 8.2e-4 | 7.0e-4 | 0 | 0 | 0 | 0 | 0 | 2.6e-7 |
| k_proj | 1.5e-3 | 3.3e-3 | 0 | 0 | 0 | 0 | 0 | 1.4e-6 |
| v_proj | 0.20 | 0.13 | 0.29 | 0.45 | 0.37 | 0.12 | 0.15 | 0.48 |
| out_proj | 0.25 | 0.25 | 0.55 | 0.82 | 1.3 | 1.2 | 1.1 | 4.6 |
| Encoder layers (range) | 0.012–0.034 | 0.073–0.16 | 0.017–0.029 | 0.016–0.027 | 0.017–0.040 | 0.016–0.030 | 0.007–0.016 | 0.005–0.016 |
| Private MLP + seat | 3.8 | 3.5 | 4.0 | 4.3 | 5.2 | 4.0 | 3.6 | 6.2 |
| outcome head | 16 | 15 | 13 | 14 | 14 | 15 | 15 | 13 |
| **On-policy PPO loss** | 0.218 | 0.219 | 0.219 | 0.218 | 0.220 | 0.219 | 0.220 | 0.219 |
| q_proj | 2.5e-6 | 1.9e-6 | 0 | 0 | 0 | 0 | 0 | 2.1e-9 |
| k_proj | 4.5e-6 | 6.0e-6 | 0 | 0 | 0 | 0 | 0 | 1.1e-8 |
| v_proj | 0.064 | 0.018 | 0.040 | 0.15 | 0.039 | 0.050 | 0.056 | 0.080 |
| out_proj | 0.070 | 0.052 | 0.14 | 0.21 | 0.30 | 0.39 | 0.25 | 0.91 |
| Encoder layers (range) | 0.004–0.011 | 0.002–0.006 | 0.002–0.006 | 0.005–0.013 | 0.005–0.017 | 0.005–0.011 | 0.003–0.005 | 0.001–0.003 |
| Decision head | 1.3 | 1.3 | 1.2 | 1.3 | 1.2 | 1.4 | 1.2 | 0.81 |

"0" is an exact floating-point 0, not rounding.

Adam state (median / mean of √v; median / mean of |m|/√v):

| Module | m5 | m6 | m7 | u74028 | u74648 | m8 | u86800 |
|---|---|---|---|---|---|---|---|
| q_proj | 1.7e-6 / 4.6e-6; 0.065 / 0.086 | 3.6e-7 / 2.9e-6; 0.031 / 0.056 | 6.0e-6 / 3.3e-5; 0.074 / 0.126 | 1.1e-5 / 5.1e-5; 0.054 / 0.104 | 5.5e-5 / 1.8e-3; 0.097 / 0.187 | 5.4e-8 / 8.7e-7; 0.000 / 0.003 | 8.4e-22 / 2.1e-6; 0.000 / 0.003 |
| k_proj | 2.6e-5 / 3.9e-5; 0.044 / 0.078 | 9.5e-6 / 2.5e-5; 0.021 / 0.051 | 1.2e-5 / 4.9e-5; 0.079 / 0.130 | 2.8e-5 / 7.6e-5; 0.037 / 0.096 | 7.0e-4 / 2.2e-3; 0.107 / 0.197 | 7.5e-6 / 1.5e-5; 0.000 / 0.004 | 8.4e-22 / 1.2e-5; 0.000 / 0.003 |
| v_proj | 2.9e-5 / 4.7e-5; 0.167 / 0.199 | 1.6e-5 / 3.3e-5; 0.151 / 0.198 | 1.2e-4 / 6.0e-4; 0.092 / 0.117 | 1.5e-4 / 7.0e-4; 0.124 / 0.212 | 3.4e-3 / 1.8e-2; 0.101 / 0.132 | 2.3e-5 / 4.3e-5; 0.175 / 0.210 | 9.6e-6 / 2.6e-5; 0.128 / 0.166 |
| out_proj | 3.6e-5 / 5.4e-5; 0.168 / 0.209 | 1.8e-5 / 4.4e-5; 0.197 / 0.314 | 5.5e-5 / 1.3e-4; 0.092 / 0.137 | 6.8e-5 / 1.8e-4; 0.099 / 0.145 | 9.3e-5 / 2.4e-4; 0.069 / 0.096 | 2.8e-5 / 1.1e-4; 0.151 / 0.190 | 1.5e-5 / 8.5e-5; 0.110 / 0.177 |
| Encoder layer 0 | 1.3e-5 / 6.2e-5; 0.020 / 0.042 | 1.1e-5 / 5.2e-5; 0.023 / 0.044 | 9.1e-6 / 3.7e-5; 0.009 / 0.019 | 1.0e-5 / 4.3e-5; 0.016 / 0.036 | 1.7e-5 / 8.2e-5; 0.037 / 0.128 | 2.0e-5 / 6.5e-5; 0.012 / 0.019 | 8.7e-6 / 4.0e-5; 0.019 / 0.038 |
| Encoder layer 3 | 2.8e-5 / 6.4e-5; 0.063 / 0.089 | 2.4e-5 / 5.0e-5; 0.045 / 0.074 | 1.7e-5 / 3.5e-5; 0.031 / 0.060 | 2.4e-5 / 5.0e-5; 0.028 / 0.053 | 3.9e-5 / 2.5e-4; 0.050 / 0.123 | 2.2e-5 / 4.6e-5; 0.024 / 0.048 | 1.2e-5 / 3.1e-5; 0.032 / 0.060 |
| Private MLP + seat | 8.3e-5 / 2.3e-4; 0.126 / 0.174 | 7.3e-5 / 2.2e-4; 0.117 / 0.154 | 1.2e-4 / 2.8e-4; 0.110 / 0.155 | 1.2e-4 / 3.2e-4; 0.099 / 0.147 | 3.4e-3 / 5.8e-3; 0.073 / 0.119 | 6.4e-5 / 2.0e-4; 0.124 / 0.171 | 6.0e-5 / 1.8e-4; 0.130 / 0.177 |
| Decision head | 2.5e-4 / 4.1e-4; 0.100 / 0.148 | 2.2e-4 / 3.7e-4; 0.096 / 0.137 | 2.0e-4 / 3.5e-4; 0.092 / 0.134 | 2.1e-4 / 3.7e-4; 0.092 / 0.133 | 1.7e-4 / 3.0e-4; 0.058 / 0.089 | 2.0e-4 / 3.7e-4; 0.096 / 0.151 | 1.9e-4 / 3.3e-4; 0.100 / 0.152 |

q_proj by head (median √v; median |m|/√v):

| Weights | h0 | h1 | h2 | h3 | h4 | h5 | h6 | h7 |
|---|---|---|---|---|---|---|---|---|
| m5 | 7.4e-7; 0.06 | 2.8e-6; 0.15 | 1.1e-6; 0.02 | 3.5e-6; 0.11 | 8.3e-7; 0.04 | 3.4e-6; 0.03 | 2.4e-6; 0.12 | 1.9e-5; 0.09 |
| m6 | 2.8e-7; 0.03 | 6.8e-9; 0.05 | 4.3e-6; 0.00 | 2.9e-6; 0.07 | 2.1e-7; 0.04 | 5.2e-6; 0.15 | 1.5e-6; 0.02 | 5.9e-6; 0.03 |
| m7 | 1.3e-5; 0.34 | 2.5e-5; 0.17 | 1.1e-6; 0.02 | 4.4e-6; 0.06 | 2.5e-4; 0.28 | 9.4e-6; 0.06 | 5.4e-6; 0.10 | 8.0e-6; 0.00 |
| u74028 | 2.9e-5; 0.48 | 8.9e-5; 0.05 | 1.6e-6; 0.05 | 1.1e-5; 0.01 | 3.1e-4; 0.11 | 2.8e-5; 0.09 | 6.2e-6; 0.03 | 1.2e-5; 0.00 |
| u74648 | 5.3e-4; 0.05 | 4.9e-3; 0.26 | 2.2e-6; 0.00 | 2.3e-3; 0.39 | 8.2e-3; 0.11 | 2.2e-3; 0.58 | 2.4e-5; 0.08 | 3.1e-6; 0.07 |
| m8 | 1.0e-7; 0.00 | 2.0e-8; 0.00 | 6.6e-7; 0.00 | 1.5e-7; 0.00 | 6.9e-9; 0.00 | 3.7e-8; 0.00 | 5.4e-8; 0.02 | 5.1e-6; 0.00 |
| u86800 | 8.4e-22; 0.00 | 8.4e-22; 0.00 | 2.3e-17; 0.00 | 1.4e-19; 0.00 | 8.4e-22; 0.00 | 8.4e-22; 0.00 | 2.9e-13; 0.00 | 1.4e-5; 0.02 |

The pattern of k_proj by head is the same (`learning.json`, `k_proj.headN`). The median √v of the private block norm/ffn is 8.4e-22 for all
weights, meaning more than half of that module's elements have had no gradient for a long time (mostly ReLU units of feed_forward); this report did not look into it further.

## Limitations

- One fixture, 328 decisions, 8 matches; match 6 has no earlier deals. The landing-position and sensitivity conclusions hold only for these inputs.
  The Adam state is the only evidence covering all training minibatches.
- CPU, PyTorch 2.14.0, math SDPA and FP64 recomputation; it is not CUDA's efficient kernel and does not reproduce the training-time
  backward numerics. "Gradient is 0" is only a conclusion of the math backend on this fixture.
- The on-policy PPO loss uses the ratio=1 form and does not reproduce the clipping under the old logp stored in the fixture; the losses of the response
  and auxiliary heads are not included (only the outcome loss and the policy loss are computed).
- The perturbations change only token content, not the deal number, phase or length; the perturbed sequences are outside the training distribution. The donors for SWAP are the other matches in the same
  minibatch, not the matches against B11 used on September 29.
- The exact update number of the fixture actor was not checked.
- u2623 or earlier weights were not measured, so this cannot be used to explain the September 29 history ablation.

## Artifacts (`.work/attn-diag-2026-10-15/`, not in the repository)

| File | Contents | First 12 characters of SHA256 |
|---|---|---|
| `diag.py` | Main script for items 1–4 (`--part attn` or `--part learn`) | `af00d6cf6db9` |
| `landing.py` | Per-match, per-head landing identity | `59ad251fa297` |
| `mech.py` | q direction consistency, BOS constant, key norms | `7c2a9ee0e7c9` |
| `query_norm.py` | Mean/residual decomposition of the query input, q_proj singular values | `e88a3689ac82` |
| `tables.py` → `tables.md` | Full tables generated from the JSON | `23417bd39db2` |
| `attention.json`, `landing.json`, `mechanism.json`, `query_norm.json`, `learning.json` | All the numbers | — |

Weight SHA256 (first 12 characters): m5 `b914a6ed3c0d`, m6 `d0334d66c705`, m7 `fa10bd1ac34c`, u74028
`e626130df9e7`, u74648 `9272b2129603`, m8 `7f01eb72f9ee`, u86800 `639ccda15452`. To reproduce:

```sh
PYTHONPATH=python:oracle:. .work/external/danlm-venv/bin/python .work/attn-diag-2026-10-15/diag.py
```

All the scripts together take under 1 minute on a Mac CPU.
