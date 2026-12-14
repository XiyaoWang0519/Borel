[中文](qknorm-ab-plan-2026-10-15.md) | **English**

# Private attention normalization (query_norm / qk_norm) A/B plan (2026-10-15)

Status: **plan, not executed** (2026-10-15, Toronto time). The code, tests and Velocity kit on branch `qknorm-ab-2026-10-15`
are ready; **no training job has been submitted, the main-line job and `train-src` are unchanged, and the default behavior
is unchanged** (with both switches off, results are bitwise identical to the earlier code). This document is a proposal, not
a launch authorization; whether to launch, and when to pause the main line, is the user's decision.

> **2026-10-16 update (Toronto time): executed.** After the user approved on October 15, the main line was paused at u88100, and the three arms were trained on Velocity from u86800: qk-control to u94843, qk-query to u95143 (6.235B), qk-both to u97554 (6.393B, about 200M extra because the decision target is only checked at the end of a slice). For the 500M evaluation point all three arms took `update-094488.pt`. The 500M internal evaluation of qk-control has finished (+0.043 [−0.008, +0.098] against the starting point, +0.166 against V1T-linux); the evaluation jobs of qk-query and qk-both were submitted (October 16, 18:05), and the DanLM evaluation and the attention probes have not been run yet. A separate report will follow once results are in; the text below keeps the original plan unchanged.

## 1. Motivation

The [private attention diagnosis](private-attention-diagnosis-2026-10-15.en.md) measured on the 2026-10-14 rank 1 fixture:
from m5 on, every head of the main line is a hard one-hot with huge score gaps; the direction of q hardly changes with the decision (the input of q_proj is the unnormalized private MLP output + seat, with norm 0.9k–5.3k, dominated by the mean component, and the largest singular value of q_proj is
235); in u86800, 7 of 8 heads are fixed on the constant BOS; from m7 on the exact gradient of q/k is 0, and in u86800 the
Adam second moments of some heads have decayed to a subnormal fixed point. The [trigger investigation](training-sdpa-trigger-2026-10-15.en.md) attributes the October 12
gradient explosion to the probability reconstruction error of the masked efficient SDPA backward at score magnitudes around 1e8. Both normalization variants
target the same mechanism, "logit magnitude out of control"; whether they bring playing strength can only be answered by an A/B.

## 2. Implementation (branch `qknorm-ab-2026-10-15`, commit in `.work/qknorm-ab-2026-10-15/kit-manifest.json`)

`HistoryPolicyConfig` gains two independent switches, default `False`:

| Switch | What it does | New parameters | Initialization |
|---|---|---|---|
| `query_norm` | The private query (private MLP output + seat) goes through one `LayerNorm(width)` **before** `q_proj`; the residual path still uses the original query | `query_norm.weight/bias` | Identity (weight 1, bias 0), same style and same eps as `attention_norm` |
| `qk_norm` | q and k are RMS-normalized per head (eps 1e-6, no elementwise affine), q is then multiplied by a learnable per-head temperature; logit = temperature × √depth × cos(q, k) | `qk_temperature.log_temperature` (log space, [heads]) | temperature = ln(512)/√depth (1.559 with width 128 and 8 heads, i.e. maximum logit = ln 512 ≈ 6.24) |

Rationale for the initial temperature: after normalization, a key with cosine 1 to the query, against 511 orthogonal keys, gets exactly half of the
attention mass (e^L/(e^L + 511) = 0.5 ⇔ L = ln 512). 512 is the order of magnitude of the visible prefix length in the fixture
(median 321, longest 852). This scale "can pick out one position, but is far from one-hot", so the gradient of softmax with respect to q/k
is bounded; the temperature is learnable, so the model can still become sharper, but it has to get there through gradients rather than start saturated.

Paths covered: `_attend` (single-query masked SDPA, the default rollout path and the window comparison),
`_attend_independent` (batched rollout, per-row projection or wide projection), and `_attend_by_match`
(the learner's per-match padded call) share `_query_heads` / `_key_heads`;
the merged snapshot head of `history_snapshot_batch` (`batch_snapshot_policies=true`, used by the main line): `query_norm`
adds one more stacked LayerNorm, and `qk_norm`, because normalizing the key is nonlinear in e and W_k can no longer be folded into the query,
materializes each head's key row by row ([rows, heads, T, depth]) and then normalizes and scores, while the value folding is unchanged; the CUDA graph
storage signature includes the new method names; when the population loads an old snapshot, the missing normalization parameters take the learner's new initial values,
and the snapshot digest is refreshed (the old digest is kept in `previous_sha256`); the Botzone numpy actor does not implement normalization,
and `eval.botzone.export` rejects an actor with the switches on outright.

Checkpoint record: `config_record` writes `query_norm` / `qk_norm` only when the switch is on (the same rule as
`style_input` and `aux_heads`), so the `model_config` of an old checkpoint is byte-for-byte unchanged;
when resuming, `--resume-set query_norm=true` (both items are added to `RESUME_OVERRIDES`) is recorded by `config_changes`
as `{"query_norm": [false, true]}`. `extend_actor` now allows adding aux heads, `query_norm` and
`qk_norm` (add only, never remove). The continuation of Adam moments now matches **by parameter name** (`load_extended_optimizers`),
and no longer requires new parameters to be registered at the end; new parameters have no Adam state and start from zero.

## 3. What resuming from a milestone means

- **The attention selection is reset.** The inserted LayerNorm is an identity map and the temperature is a constant, but they change the
  logit magnitude entering softmax, so the position every head lands on changes (the probe in section 5 gives the actual
  state of u86800 at the moment of insertion). The private MLP, the k/v projections, out_proj, the decision head and the weights of all auxiliary heads continue as they were.
- **The resident snapshots are reset too.** The snapshots in the population are copies of the learner's architecture; when loading the 14 resident snapshots of u86800
  they likewise get the newly initialized normalization (all identities must share one architecture so that the merged snapshot head can stack them). With
  `population_recent=4` and one snapshot every 2 updates, these snapshots are all rotated out after about 30 updates.
- **Adam state of q/k.** On u86800 the q/k second moments of most heads are at the subnormal fixed point (√v ≈ 8e-22); after normalization
  the gradients are nonzero again, and the first Adam step size is about lr × m̂/√v̂ ≈ 3 × lr (m and v both start from 0 at the same time), then it
  calibrates itself; the control arm is unaffected.
- **Expect a dip, then a rise.** The head that reads history (only head 7 on u86800) becomes a near-uniform average at the moment of insertion, so the policy first
  loses something; this is why at 100M only a safety readout is taken and no conclusion is drawn.

## 4. Verified (Mac CPU, 2026-10-15)

- New test `tests/test_history_qk_norm.py` (27 items, CUDA parametrizations skipped without a GPU): with the switches off,
  `_attend` is bitwise identical to the code before the commit, and the three paths agree with the explicit reference implementation; with them on, the forward pass is finite, all gradients are finite,
  the normalization parameters and q_proj both receive gradients, and the `qk_norm` logit is bounded by temperature × √depth; `extend_actor` adds only and
  never removes, the other weights are preserved bitwise, and the policy does change; a resumed insertion records `config_changes`, Adam moments continue by name,
  snapshots take the new initial values and refresh the digest, and resuming again and save/reload are correct; the merged snapshot head differs from the per-identity
  `candidate_log_probs` by at most < 2e-5 under all three switch combinations; Botzone export rejects.
- Existing suites: `pytest tests` 1,404 passed / 326 skipped (CUDA, Triton and so on), `gd_tests` 84 items passed.
  This covers all existing behavior with the switches off.
- **Fixture gate** (`.work/qknorm-ab-2026-10-15/fixture_gate.py`, the fixture carries its own actor weights,
  outcome loss, CPU math SDPA, torch 2.14.0; the gate of the [10-14 report](training-fixture-backward-2026-10-14.en.md):
  gradients finite, maximum parameter gradient norm < 100):

| Arm | outcome loss | Max parameter gradient norm | q_proj.weight gradient | kv_proj.weight gradient | Gate |
|---|---:|---:|---:|---:|---|
| control (switches off) | 3.1693379879 (**bitwise identical** to the 10-14 CPU replay) | 12.924 (outcome head) | 1.9e-2 | 0.476 | passed |
| query_norm | 3.1693890 | 12.926 | 1.6e-4 | 0.474 | passed |
| query_norm+qk_norm | 3.1710577 | 12.915 | 6.2e-6 | 0.481 | passed |

The shrinking q_proj gradient with normalization is an inherent effect of normalization (the gradient is scaled by 1/‖q‖); Adam is insensitive to the per-parameter scale.

## 5. Mechanism probe at the moment of insertion (u86800, same fixture, 328 decision rows, CPU)

`.work/qknorm-ab-2026-10-15/attention_probe.py`, per head, over the valid rows of two masked calls:
attention row entropy (nats), the 1% quantile of the maximum probability, the minimum top1–top2 gap, the share landing on BOS, the median pairwise q cosine,
and the math gradient norm of q/k under the outcome loss.

| Configuration | Median entropy (8 heads) | BOS heads | Minimum gap range (nats) | Median q cosine | Heads with nonzero q/k gradient |
|---|---|---:|---|---|---|
| u86800 as is | all 0 (one-hot) | 7/8 | 2.4e3 – 1.3e7 | 1.000 | 0/8 |
| + query_norm | 0 for 7 heads; 0.35 for head 7 | 7/8 | 170 – 2.3e4 (head 7: 0.01) | 0.994–1.000 | 1/8 (head 7, 1.5e-2) |
| + query_norm + qk_norm | 5.4–5.8 (≈ uniform over the visible prefix, ln 328 = 5.8) | 0/8 (heads 2 and 6 partly) | 0.00–0.02 | 0.994–1.000 | 8/8 (2e-7 – 1.2e-2) |

m7 as is has the same order of magnitude as u86800 (gap 4.6e3 – 2.3e7, 6/8 BOS, all gradients 0).

**Meaning and predictions (written before testing):**

1. `query_norm` alone **does not undo the saturation**. LayerNorm squeezes the input to unit scale, but the weight scale of q_proj
   (σ₁ = 235) by itself pushes the logit to thousands of nats; apart from head 7 it is still exact one-hot, still on BOS, and the q/k gradient
   is still 0. Prediction: the `qk-query` arm is indistinguishable from the control arm in playing strength, and the mechanism metrics will not move either; it stays in the design in order to
   separate "LayerNorm itself" from "the temperature constraint", and as the variant with the smallest cost. If you want to save one arm, replace it with
   `qk-only` (only `qk_norm` on; the kit already defines it).
2. `query_norm + qk_norm` makes attention **near-uniform** at the moment of insertion (the direction of q is still dominated by the principal singular direction of q_proj,
   with cosine near 0 to all keys), and the q/k gradients of all heads become nonzero again. Prediction: after insertion the internal yardstick first drops
   (head 7's history reading becomes an average), then q_proj has to rotate out a direction correlated with the keys before it can pick positions again;
   whether 500M decisions are enough, and whether it can exceed the control arm, is unknown. This is the question the A/B is meant to answer.
3. The temperature is learnable, so `qk_norm` may go sharp again; the mechanism probe is rerun at every evaluation point to see the trend of entropy and BOS share,
   not just the endpoint.

## 6. A/B design (kit: `.work/qknorm-ab-2026-10-15/`, the README has step-by-step commands)

- **Starting point**: u86800 (`.work/velocity-milestones/u86800.pt`, SHA256 `639ccda1…c720`, 5.689B decisions,
  DanLM −0.312 [−0.350, −0.277]), the latest evaluation point of the repaired main line, the same starting point for all three arms. Alternative m7
  (SHA256 `fa10bd1a…fefb`): a point before the explosion, but the Adam state of q/k carries contaminated momentum.
- **Arms**: `qk-control` (no change), `qk-query` (`query_norm=true`), `qk-both`
  (`query_norm=true qk_norm=true`); optionally `qk-only`. Everything else (`fast-lg2`, 8 ranks, lr 3e-4,
  entropy 0.03, 2 epochs, auxiliary heads, snapshot cadence, paged cache, page span, merged-snapshot inference) is determined by the checkpoint
  and the logic of the main line's `train.sbatch`; the kit only adds the `--set` switches.
- **Length**: 500M decisions per arm (= one main-line milestone, about 7,630 updates); evaluation points at 100M / 250M / 500M.
- **Budget**: at the 2-card 15.6k decisions/s of job 7464, each arm takes about 9 h wall clock = 18 GPU·h, the three arms about 54 GPU·h,
  about 1.1 days of the whole machine. The per-user cap is 2,880 running GPU·minutes (4 cards × 12 h): **the arms cannot run while the main line is running**;
  the suggestion is to pause the main line for a day (`runs/main/STOP`), first run `qk-control` and `qk-both` in parallel (2 cards each), then run
  `qk-query`, and then resume the main line. This is the user's decision.
- **Order**: `make_kit.py` → upload the kit and the starting checkpoint → `prepare_source.py` (copy `train-src` to
  `train-src-qknorm`, swap in the branch's 7 files, **re-apply the October 15 math-SDPA hot patch**, rebuild the
  source-identity) → run the new tests on the server CPU → `gate_qknorm.sbatch` (1 card ≤ 1 h: the branch tests' CUDA
  cases + a single-rank smoke of 12 updates per arm) → train the three arms → `eval_arms.sbatch` / `eval_mac.sh`.
- **Yardsticks** (the yardsticks since 2026-10-03, `scripts/eval_night.sh`): internal `lineage_eval` 2,000 deals
  against the starting point and against the control arm at the same point (CI ≈ ±0.05); B11 256 deals only as a sanity check; server V1T 4,000 deals compared only with server
  numbers; external DanLM 4,000 deals, seed 20260929, duplicate (CI ≈ ±0.037) run on the Mac at the endpoint.
  Mechanism yardstick: `attention_probe.py` at every evaluation point.
- **Criteria**: DanLM at 500M is primary. A normalization arm is adopted only if it satisfies all of (a) the internal 2,000-deal CI against the control arm does not contain 0,
  (b) the DanLM lead is larger than the difference between the control arm and the main line at the same point (an estimate of run-to-run noise), and (c) the mechanism metrics of `qk-both`
  move in the predicted direction (entropy > 0, BOS share < 1, q/k gradient > 0 for most heads); if playing strength rises while the mechanism
  does not move, it is not attributed to normalization. At 100M, stop if any arm is more than 0.3 below the control arm (a sink is expected, not a collapse).
  By the rule "no plateau claims without a power analysis", overlapping intervals are written as "cannot be told apart".

## 7. Risks and unverified items

- **CUDA untested.** The Mac has no CUDA; the new code's CUDA paths (including the materialized key for `qk_norm` in the merged snapshot head)
  count only after `gate_qknorm.sbatch` has run them. The extra memory of the materialized key in the merged snapshot head is about rows × T × width
  FP32 (about 40 MB at a hundred rows and 850 tokens); the speed cost is untested.
- **Constant q direction.** Normalization does not change the fact that the direction of q is dominated by the principal singular direction of q_proj; whether a query correlated with
  the keys can be learned within 500M is an experimental question. If `qk-both` is still near uniform at the endpoint, the conclusion is "normalization is not enough in this setting",
  and only the next step would consider reinitializing q_proj or spectral normalization, which is outside this plan.
- **Temperature rebound.** The temperature is learnable and may saturate again; the probe tracks it, with no cap.
- **Compatibility.** A checkpoint with normalization can only be loaded under the branch code (`HistoryPolicyConfig(**model_config)`
  raises an error under the old code because of an unknown field); loading old checkpoints with the main-line code is unaffected. Botzone export
  rejects normalized actors; if normalization is adopted, the numpy actor has to be implemented.
- **Hot-patch overlap.** The math-SDPA patch of the server's `train-src` is in `_attend_by_match`, adjacent to the branch's changes;
  `prepare_source.py` re-applies it with exact strings and asserts that only the 7 listed files change.

## 8. Artifacts

- Branch `qknorm-ab-2026-10-15` (based on d05d75a): `train/history_model.py`, `train/history_ppo.py`,
  `train/history_population.py`, `train/history_snapshot_batch.py`, `train/history_cuda_graphs.py`,
  `eval/botzone/export.py`, `tests/test_history_qk_norm.py`, this document.
- `.work/qknorm-ab-2026-10-15/` (local, uncommitted): `README.md`, `kit-manifest.json`, `src/`,
  `make_kit.py`, `prepare_source.py`, `gate_qknorm.sbatch`, `train_qknorm.sbatch`, `submit_arm.sh`,
  `eval_arms.sbatch`, `eval_mac.sh`, `fixture_gate.py` + `fixture-gate-cpu.json`,
  `attention_probe.py` + `probe/*.json` (u86800 as is / +query_norm / +both, m7 as is).
