[中文](loop-transformer-plan-2026-12-04.md) | **English**

# Plan (v2 final): a 4-round deep candidate-interaction network via 8 advisors (with a shared Loop switch) and a scale-up scheme (2026-12-04)

> **Status: `〔plan, not executed〕` (reviewed by both GPT and Claude, and revised into the v2 final according to the owner's decisions).**
>
> **Addendum, 2026-12-05:** The code is written and committed (141fb6d, just before 3c27b05, off by default). Speed tests on two Modal L40S cards on December 4: 3 rounds is 1.75 times the current per-update time, and 4 rounds is 2.07 times ([speed topic](../topics/speed.en.md)). The owner's exact words on December 5: "4 rounds". Width is 256, as at speed-test time. The cluster launch package is on the local machine in `.work/velocity-router4-2026-12-05/` (4 rounds, critic 1024×3, `--ddp-backend ipc`, observation mode to be decided, masked by default), not yet submitted.
>
> **Further addendum, 2026-12-05:** The owner chose no masking (`--private-obs-mode full`) and said "keep training, and don't set a target either". Job 23810 (run `router4-fresh-2026-12-05`) was submitted at 16:15, source commit 6a78bd8, with the Triton acceleration written by Gemini switched on (`--candidate-router-triton --learner-chosen-response`; on the same card, 4 rounds per update goes from 14.5 to 11.0 seconds, see the [speed topic](../topics/speed.en.md)). The target is set to 100 million updates, which is effectively unset; it is stopped by a `STOP` file.
> This file is the architecture design and engineering specification for the next full self-play training run. It is **not** an experimental result, and it does **not** constitute authorization to start a long training run or rent compute.
>
> **v1 → v2 revision summary (2026-12-04)**:
> 1. **Corrected the measured candidate counts and the interaction structure**: both GPT (u20212 continuation, 180,423 steps) and Claude (u25792 self-play, 41,916 steps) measured an average of about 46–48 candidates and a single-hand maximum of 4,132–5,008, so v1's $O(C^2)$ full candidate attention and bucketing scheme is infeasible; replaced by a **Set Transformer ISAB-style "linear relay through 8 advisors"** ($O(C \cdot M)$, zero padding, no bucketing needed).
> 2. **Separated "multi-round interaction" from "weight sharing", recommended option A (4 rounds, not shared) and kept a Loop switch**: with a small-parameter model, sharing weights does not save compute; per the owner's decision, the next main run first goes with **the 4-round deep interaction version with independent parameters (option A)** to push the ceiling with full force; the same codebase keeps the `--candidate-share-rounds` switch to flip back to shared Loop mode in one step for comparison or test-time multi-step extrapolation.
> 3. **Corrected the math formulas, capacity ledger, Critic and acceptance criteria**: fixed one single residual/input-reinjection formula with no duplicate accumulation; removed the "equivalent parameters ×3.5" claim and the unverified literature citations; the Critic is widened to `1024×3` (4.17 million parameters) with the existing switches, and **keeps the scalar head** (rounds with 0 points exist when passing A, so no 6-class head); no hard speed elimination threshold, but the core module's speed is first unit-tested on `u25792` real long-tail batches before full integration.
> 4. **Additions after Claude's review (2026-12-04, written in with the owner's consent)**: (a) the batching path for old-checkpoint seats now pads candidates to about 11.5 times, which must be changed when integrating the new structure, see §2.3 item 4 and §5.1; (b) the three remaining "or"s in the text are fixed to a single way: option A has no input reinjection, self-attention among advisors is fixed on, and the scoring head is fixed at two layers; (c) the 8 advisors now use 8 independent projection initializations, and the parameter table is recomputed accordingly; (d) states which machine the first step is measured on and what is measured; (e) the "same GPU time" comparison must re-measure the baseline seconds on the same machine with the same switches; (f) restored the note from v1 on the sentence-splitting of the third voice message; (g) Claude's candidate-count measurement and recomputation are saved in the [data directory](data/loop-transformer-plan-2026-12-04/candidate-counts.json).
> 5. **Additions after GPT's review (2026-12-04)**: (a) fixed the advisor-gate read order: after Step 1 ends, first compute `B_next = B + g_b[t] * (B_new - B_in)`, then have the Step 2 candidate feedback read keys and values from `B_next`, so that the last round's `g_b` does not forever fail to receive gradients, and added this to the unit-test gate; (b) made explicit that the reporting-step segmented normalization is a newly added multi-dimensional operator `segment_softmax_nd` (normalizing independently per decision, slot and head), with forward/backward, candidate-shuffle and 1-vs-5,000 mixed-batch unit tests; (c) corrected the claim that "shared and unshared take the same time" (the matrix compute is the same, but the parameter count affects `ipc` gradient reduction, the optimizer and old-checkpoint weight loading), made explicit that `--candidate-share-rounds` is a structural configuration written into the checkpoint when the network is built, and added a formal two-card 45-update full-step speed test after integration (median of the last 35 updates); (d) added `train/history_decision_graphs.py` to the rejection list.

---

## 1. Record of the owner's exact words (kept verbatim, recording every round of decisions in full)

### Part 1 (raising the topic and the time window)

> Let's explore the possibility of this Loop Transformer, shall we? Right now, it's about waiting until our new round of training finishes, and then we study the Loop Transformer.

### Part 2 (making clear the goal of pushing the ceiling, with reference to GLM-5.4 and the context of parallel experiments)

> I actually want to do route C, because going by your description, route C has the highest ceiling, and the looping brings the most improvement. Even though it's the most complex, we now have all these cutting-edge AI models to help us write the code, so I don't think it's hard.
>
> Small-scale random deployment, I think that's fine, and I think it really is quite reasonable. I don't think we should fix one loop deployment. But you could go and look at it: in LLMs, I remember GLM 5.4, which is a Loop Transformer; you can see how they train it, and see whether there's anything we can bring over. Measuring speed first and then starting the long run, I agree with that too.
>
> For example, after we finish upgrading the whole architecture to a Loop Transformer, I think we should first do engineering optimization, that is, raise the training speed of the Loop Transformer as much as possible. But we still have time, because on one hand the new main line has to run until noon tomorrow; on the other hand we are still testing a new main line without masking. Because Claude's analysis told me that the masking of play history we had before may hurt the model's performance in the later stage, so we turned that masking off. Besides, we are using the platform's credit to train another branch, which also has to train until around tomorrow afternoon, so we have time to make this change.
>
> My core goal is to push the final playing-strength ceiling higher. But, well, I don't require the same training time, because I know the Loop Transformer will certainly take longer to train than the current one. But on the other hand, I've seen many people say that a Loop Transformer makes your model's equivalent parameter count several times bigger.
>
> On the route choice, B and C, honestly, I haven't fully understood what you mean. For the next round, I plan to go straight for the complete one, that is, once the current main line finishes. Because we have already surpassed the big LM, right? Even though it feels like it is slowing down a bit now, we have already surpassed the big LM after all, which means we have surpassed the Public SOTA, right?
>
> Actually I'm quite satisfied with this current main line, and I know at least our new recipe. And we have actually run many training runs, all landing stably on the same curve. So it shows our new recipe is very effective, and the sample efficiency is also high.
>
> What I'm thinking now is, can we upgrade the model architecture? What I've come up with is the Loop Transformer.

### Part 3 (requirements on capacity, scale-up, auxiliary heads and fusing multiple fields)

> OK, but I have several questions now.
> First, regarding the third part you mentioned, your suggestion is to replace the 1024-to-1024 scorer with a 256-wide loop block. But I'm thinking that my original intention for making this Loop Transformer was to make the model stronger while the model's parameter size stays the same. If we slim it down like this, wouldn't it be that although we use the loop, since it's roughly equivalent in the end, it doesn't get stronger?
> Of course, I understand the looking back in your steps one and two, and that it can compare several candidates. I understand that this may bring some improvement. But if the scorer is made smaller, I don't know whether it will cancel out part of that improvement.
> Because I feel that our route can start moving toward a scale-up direction, because we have after all surpassed the public SOTA, right? Maybe some, for example I saw someone at MIT recently published a new paper. That may still be a bit stronger than our current model, but at least among papers that have been peer reviewed, we have surpassed the current state of the art. That's the first question.
> As for engineering optimization, I don't know much about it, and I will hand it to Claude Code and Codex.
> About the three details you want to settle with me, honestly:
> 1. I didn't quite understand.
> 2. Same again, that's about the size question. But GLM-5.4's per-round independent gating and input reinjection, I think make a lot of sense. And also the most critical stabilizer mentioned before, right?
> 3. No auxiliary tasks either. Should they consume the post-loop features? I think they should, I agree.
> Then let's refine this plan. Of course, if you think I'm wrong anywhere, you can also push back, because you surely know more than I do and are better at connecting the dots, so that we can apply things from all these different fields.

*(Compiler's note, not the owner's words: in Part 3, "No auxiliary tasks either. Should they consume the post-loop features? I think they should, I agree." is, by context, a speech-recognition sentence-splitting artifact; the owner's meaning is that he agrees to let the `lead` / `response` auxiliary tasks read the post-interaction features, not that there should be no auxiliary tasks.)*

### Part 4 (confirming no looping over history, raising the number of advisors and Critic size, and sending for review)

> I see. Then I have a question: for example you said four advisors, would four be a bit few? Do we need to add more in this respect?
> But after reading your explanation, I think we also shouldn't put it into the loop, because:
> - We found that history does not improve the model much.
> - Repeatedly flipping through history is really not worth it, because the information history provides really is limited, and rather abstract and high-dimensional, and does not affect the vast majority of plays; I can understand this.
> Next, so I accept what you said about widening this critic too, and I don't know, like you said, whether widening it a bit is enough? About right, I think overall it's about right, but I want you to write it down, and then I'll have Claude and GPT review the complete thing. And you must keep the words I said verbatim, because I'm afraid that if only your content is kept, it might mislead the others.
> After writing it, give me a file name, so I can point them directly to it.

### Part 5 (the final decision after hearing both reviews)

> I think, first, the first question: indeed, it now looks like option A is more reasonable, but I'd like you to explain to me in more detail how exactly option A is implemented.
>
> Then for B, the speed floor, I just want to run it first. Run first, and after training finishes, we make a judgment based on the data. I don't know this floor now either, so let's make the judgment then. Just train first, and then we judge after training is done.

---

## 2. Background, constraints and measured facts

### 2.1 Research boundary (must not be violated)

Follow [DESIGN.md Section 1.1 and Section 7.5](../DESIGN.md):

- **Pure-lineage self-play RL**: random initialization, no old MLP weights/opponents/filtering, DanLM, human games or hand-written play strategies (tribute/return tribute still follow fixed rules).
- **No hidden-card leakage**: the public history encoder and shared cache must not mix in any opponent-private information; the Actor input contains only its own hand and public information. The Critic is used only in training and may read privileged state.
- **Compatibility and no engine changes**: all new switches default to off (`config_record` does not write them by default), and old checkpoints and old evaluation commands remain bit-for-bit compatible; the `cpp/` rules engine is not modified.

### 2.2 Currently running baseline and performance position (as of 2026-12-04)

- **The November 30 main line (`full-actions-greedy-fresh-2026-11-30`)**: `u25792` (1.690 billion decisions), near the end of the third segment, scores **+0.093 levels per round [+0.078, +0.110], win rate 50.98% [50.59%, 51.34%]** against DanLM on 20,000 duplicate deals ([u25792 evaluation](greedy-fresh-u25792-2026-12-04.en.md)); from u20212 → u25792, each additional 100 million decisions improves by +0.021 levels [0.009, 0.034] ([recent training review](recent-training-runs-2026-12-04.en.md)). It is expected to finish 36,000 updates on December 5.
- **The December 4 parallel branch (public-statistics masking removed, `private_obs_mode=full`)**: the first 406 million decisions are close to the November 30 line (a difference of −0.012 levels [−0.058, +0.034]); after it finishes on the afternoon of December 5, the same-deal results will decide which `private_obs_mode` the new architecture uses.
- **Speed foundation**: `--ddp-backend ipc` on two RTX PRO 6000 cards has already reduced each update from 6.15 seconds to **4.76 seconds** (learning segment 3.69 → 2.33 seconds), with GPU utilization in the learning segment of about 93% ([speed topic](../topics/speed.en.md)), keeping FP32 (`NVIDIA_TF32_OVERRIDE=0`).

### 2.3 Key measured correction: the long tail of candidate counts in real games (found jointly by both reviews)

The v1 draft designed full candidate attention on the assumption of "an average of 15–25, over a hundred for big hands"; both reviews checked it against real strong-policy data and confirmed a serious underestimate:

| Data source | Sample size | Mean candidates | Median | Share above threshold | Share of all candidates | Max candidates in one hand |
|---|---:|---:|---:|---|---|---:|
| GPT aggregate of `u20212` two-card logs (`.work/hf-bench-2026-12-04/dl/results/rtx-pro-6000x2-graphs2/graphprof/metrics.jsonl`, 35 updates) | 180,423 steps (learner) | **46.2** (old checkpoints 47.8) | — | >100 is **8.8%** (old checkpoints 9.1%) | **73.5%** (old checkpoints 73.9%) | **5,008** (old checkpoints 4,472) |
| Claude measurement of `u25792` 300 self-play deals (greedy, all four seats counted) | 41,916 steps | **46.0** | 8 | >256 is **4.2%** (95th percentile 216, 99th percentile 718) | **55%** | **4,132** |

The numbers in both rows and Claude's counting script are in [candidate-counts.json](data/loop-transformer-plan-2026-12-04/candidate-counts.json) (script [cand_counts.py](data/loop-transformer-plan-2026-12-04/cand_counts.py)); the first row was recomputed by Claude from the same log, item by item identical.

**Engineering conclusions**:
1. Under full pairwise candidate attention ($O(C^2)$), the 4% of big hands alone would consume about 93% of the attention compute, and for 5,008 candidates the explicitly expanded FP32 attention-score tensor of a single layer alone is about 767 MiB (with multi-layer backward and 4 processes sharing one card under MPS, neither speed nor peak is acceptable).
2. Note also the repository's existing L40S backward fix ([train/history_attention.py](../../train/history_attention.py)): the backward pass of masked CUDA SDPA must explicitly take the `math` backend, and merely writing "keep FP32" cannot avoid this problem.
3. **Therefore $O(C^2)$ full candidate attention and length bucketing are abandoned completely, and the design turns entirely to an $O(C \cdot M)$ "linear relay through 8 advisors" structure**.
4. **The batching path for old-checkpoint seats is currently padding candidates (found in Claude's review)**: [train/history_snapshot_batch.py](../../train/history_snapshot_batch.py) pads each old-checkpoint identity's candidates to the same length and computes them together, and the padded positions are computed too. In the 35 updates of the same `u20212` log, the old-checkpoint seats had 4,645,993 real candidate rows, and 53,267,113 rows were actually computed after padding, which is **11.5 times**, or 6.4 times the number of candidate rows when the learner samples (8,338,267). The current scorer is cheap, so this waste is still tolerable; the new structure costs more per row and would amplify it. So "zero padding, no bucketing" currently holds only for the learner path, and the old-checkpoint batching must be changed to no padding at integration (see §5.1 step 2).

### 2.4 Exact parameter breakdown of the current Actor / Critic (measured from `train/history_model.py`)

| Module | Current structure | Parameters |
|---|---|---:|
| `fusion` (the independent scorer to be replaced) | `(512 + 128 + 128) → 1024 → 1024 → 1` | 1,842,177 |
| `private` (private-observation tower) | `1849 → 512 → 512 → 512` | 1,472,512 |
| `trunk` (decision trunk) | `640 → 1024 → 512` residual | 1,181,184 |
| `private_decoder` (history reading) | 3-layer cross-attention, width 128, 8 heads, 4 slots | 852,216 |
| `stream` (public history encoder) | 4-layer causal Transformer, width 128, 8 heads, FFN 512 | 793,088 |
| Others (`feed_forward`, auxiliary heads, `action_tower`, Norm, etc.) | see [DESIGN.md §7.6](../DESIGN.md#76-current-implementation-november-2026) | 738,162 |
| **Current Actor total** | | **6,879,339** |
| **Current Critic (training only)** | `2017 → 512 → 512 → 512 → 1` | **1,562,113** |

---

## 3. Core architecture decision: option A (4 rounds of advisor–candidate interaction, not shared) + a shared Loop switch

### 3.1 Why recommend "option A (not shared)" while keeping the Loop switch?

- **History stays outside the loop (agreed)**: the public history encoding (4 layers) and history reading (3 layers) run only once before the decision, and all existing paged caches, Triton paged attention and decoder KV caches are reused as they are.
- **Separate "multi-round candidate interaction" from "weight sharing"**:
  - In the current model, all legal candidates exchange information only through one `element-wise max` (`candidate_context`), and then each is scored independently through a two-layer MLP. Upgrading the scorer to **multi-round deep "candidate ↔ 8 advisors" interaction** (similar to the Set Transformer's Induced Set Attention Block, ISAB), so that all candidates go through several rounds of global comparison and tradeoffs about breaking up hands before playing, is the core source for pushing up the playing-strength ceiling.
  - **Why run the unshared version (option A) first**: in large language models (such as GLM-5.4), sharing weights is meant to save memory and deployment bandwidth at hundreds of billions of parameters, and GLM-5.4's official technical note also says it was converted from an already pretrained base by continued training (a fixed 2 passes, independent dynamic gating); when trained from scratch at equal compute, a shared loop still trails an unshared model. We have only millions to tens of millions of parameters, memory is not the bottleneck, and the bottleneck is seconds per update: **4 rounds unshared and 4 rounds shared have the same forward/backward matrix compute** (the unshared version adds some cost only in gradient reduction, optimizer updates and old-checkpoint weight loading, the exact amount to be determined by the full two-card speed test after integration), **but the unshared version has larger capacity and the 4 rounds can divide labor naturally, so it has a better chance of reaching the final playing-strength ceiling**.
  - **Keep the Loop switch**: `--candidate-share-rounds` is a structural configuration written into the checkpoint (`HistoryPolicyConfig`) when the network is built; turning it on lets the same code train a shared-weights version separately (with optional random training step counts `K ∈ {2, 3, 4}`), so that one shared checkpoint can be used for the `K`-step comparison and test-time extrapolation of [DESIGN.md §7.5](../DESIGN.md#75-looped-decision-module) (the option A checkpoint and the shared Loop checkpoint are trained independently of each other, and no switching happens at runtime on an already trained checkpoint).

---

## 4. Detailed structure specification and the single forward formula

### 4.1 Notation and configuration items

Let `D` be the interaction channel width (the speed test compares two settings: `256` and `384`, with heads `H = 8` and per-head depth `D/H = 32` or `48`), `M = 8` the number of global position slots (the "8 advisors"), `R = 4` the number of interaction rounds (the speed test also looks at `3` rounds versus `4` rounds), `C` the number of legal candidates in a single-hand decision, `n` the number of decisions in the batch, `sum_C` the total number of candidate rows in the batch, and `rows: [sum_C]` the decision index `0..n-1` to which each candidate belongs.

### 4.2 Three-stage data flow (Prelude → 4-round ISAB interaction → Coda)

#### Stage 0: Prelude (computed once)

```text
# 1. Reuse the existing history and private-card path
state  = decision_states(encoded, inputs)                 # [n, 512]

# 2. Initialize M=8 global advisors: 8 independent projections (one Linear(512, M*D) split into M parts)
board_0 = board_in_proj(state).view(n, M, D)              # [n, M, D]

# 3. Initialize all legal candidates (keep the existing direct path: candidate + remaining-card features added directly to the position vector)
cand_raw = candidate_features(cand, rows, obs)            # [sum_C, 154 + 243]
cand_0   = cand_in_proj(action_tower(cand_raw)) + state_to_cand(state)[rows] # [sum_C, D]
```

> Note: `cand_0` explicitly keeps the `state_to_cand(state)[rows]` direct path, ensuring that the round-0 starting point already has all the position and remaining-card information of the current model, so the cold start does not fall behind.
>
> The advisors use 8 independent projections rather than "the same projection plus a small per-slot offset": with the latter the 8 starting points are almost identical, with a risk that they learn to be the same and waste 7 positions. Independent projections add about 920,000 parameters (at width 256), are computed once per decision and do not grow with the number of candidates, so the compute is negligible.

#### Stages 1 to R: the per-round interaction module `CandidateBoardRound` (`R` rounds in total)

- **Option A (`candidate_share_rounds=False`, the main run this round)**: holds an `nn.ModuleList` of `R` independent `CandidateBoardRound`s (`rounds[0..R-1]`).
- **Loop mode (`candidate_share_rounds=True`, kept switch)**: creates only 1 `CandidateBoardRound` and calls it in a loop `K` times (each round has its own gating and input-reinjection parameters).

**The single residual and input-reinjection formula (preventing duplicate accumulation of `z` and state explosion)**:

For each round `t = 0 .. K-1`, with advisor state `B` (`[n, M, D]`) and candidate state `X` (`[sum_C, D]`):

```text
# Step 0: raw input reinjection (mixes in only this round's input, not accumulated into the residual stream)
# Option A (not shared): no reinjection, no alpha parameters, B_in = B, X_in = X.
# Loop mode (shared): one scalar alpha_b[t], alpha_x[t] per round, initialized so that sigmoid = 0.1:
a_b = sigmoid(alpha_b[t])
a_x = sigmoid(alpha_x[t])
B_in = (1 - a_b) * B + a_b * board_0
X_in = (1 - a_x) * X + a_x * cand_0

# Step 1: report (Candidates -> 8 Board slots, linear O(C·M), zero padding, no bucketing needed)
# Pre-LN + QK-Norm multi-head cross-attention:
#   Q_b = q_norm(q_proj_b(ln_b1(B_in)))                   # [n, M, H, d]
#   K_x = k_norm(k_proj_x(ln_x1(X_in)))                   # [sum_C, H, d]
#   V_x = v_proj_x(ln_x1(X_in))                           # [sum_C, H, d]
#   scores = (K_x[:, None, :, :] * Q_b[rows]).sum(-1) / sqrt(d)   # [sum_C, M, H]
#   attn   = segment_softmax_nd(scores, rows, n)          # newly added multi-dimensional segmented normalization: independent softmax along the candidate dimension per (decision, slot, head), pure FP32
#   agg_b  = index_add(0, rows, attn[..., None] * V_x[:, None, :, :])  # [n, M, H, d] -> [n, M, D]
B_mid = B_in + out_proj_b(agg_b)
# 8x8 self-attention among the 8 advisors (fixed on: computed per decision, not per candidate, zero padding)
B_mid = B_mid + board_self_attn(ln_b_sa(B_mid))           # Pre-LN + QK-Norm
B_new = B_mid + board_ffn(ln_b2(B_mid))                   # D -> 4D -> D, LeakyReLU(0.01)
# Immediately finish the controlled incremental write-back on the advisor side, ensuring this round's Step 2 (including the last round) reads the gated B_next
B_next = B + g_b[t] * (B_new - B_in)

# Step 2: feedback (8 Board slots -> Candidates, fixed length M=8, zero mask, zero padding)
#   Q_x = q_norm(q_proj_x(ln_x2(X_in)))                   # [sum_C, H, d]
#   K_b = k_norm(k_proj_b(ln_b3(B_next)))                 # [n, M, H, d] (must read B_next, otherwise g_b in the last round gets no gradient)
#   V_b = v_proj_b(ln_b3(B_next))                         # [n, M, H, d]
#   scores = (Q_x[:, None, :, :] * K_b[rows]).sum(-1) / sqrt(d)   # [sum_C, M, H]
#   attn   = F.softmax(scores, dim=1)                     # softmax along the fixed dimension M=8
#   agg_x  = (attn[..., None] * V_b[rows]).sum(dim=1)     # [sum_C, H, d] -> [sum_C, D]
X_mid = X_in + out_proj_x(agg_x)
X_new = X_mid + cand_ffn(ln_x3(X_mid))                    # D -> 4D -> D, LeakyReLU(0.01)

# Step 3: controlled incremental write-back on the candidate side and advance to the next round (g_b[t], g_x[t] ∈ R^D; strictly identity when the gate is 0)
X_next = X + g_x[t] * (X_new - X_in)
B, X = B_next, X_next
```

Key notes:
1. **Strict identity and a two-part last-round gradient check**: when `g_b[t] = 0, g_x[t] = 0`, `B` and `X` stay bit-for-bit unchanged; in actual initialization every channel of `g_b[t], g_x[t]` is `0.1`, so the start is smooth and does not block gradients. Because Step 2 reads the gated `B_next` directly, the last round's `g_b[K - 1]` is likewise connected to play scoring and the auxiliary losses; the unit tests must verify both "zeroing gives identity" and "under non-degenerate inputs the last round's `g_b` receives a non-zero policy gradient".
2. **Add a multi-dimensional segmented normalization operator, and never touch the masked CUDA efficient SDPA**: the repository's existing `segment_log_softmax` ([train/history_model.py](../../train/history_model.py)) accepts only one-dimensional `[sum_C]` scores, and passing `[sum_C, M, H]` directly would raise a dimension error. Here `segment_softmax_nd(scores, rows, n)` is explicitly added, doing FP32-stable normalization independently along the candidate dimension for each `(decision, slot, head)`, combined with `index_add_` for aggregation; the feedback step uses a fixed-length-8 `F.softmax(dim=1)`, which naturally avoids the L40S SDPA backward hazard and behaves the same on CPU, Mac MPS and Linux CUDA. The unit tests must take per-decision `F.softmax` as the reference and check forward, backward and restoration consistency after the candidate order is shuffled, and cover two hands in the same batch with 1 and 5,000 candidates respectively.
3. **Loop-mode extrapolation rule (fixed in advance)**: when `--candidate-share-rounds` is on and the evaluation step count `t ≥ K_max`, the index is clamped to reuse the last step's gating and reinjection parameters, `idx = min(t, K_max - 1)`.
4. **Activation and normalization**: throughout, keep the already validated dead-neuron-free `LayerNorm + LeakyReLU(0.01)`, without mixing in an activation-function replacement variable.

#### Stage R+1: Coda and auxiliary heads (computed once)

```text
X_out  = coda_norm(X)                                     # [sum_C, D]
logits = score_head(X_out).squeeze(-1)                    # fixed two layers D -> D -> 1, last-layer weights multiplied by 0.01, bias zeroed
```

- **`lead_head` and `response_head` (confirmed to consume the post-interaction features)**: read `X_out` directly (the supervised loss is computed only over the `lead_rows` / `response_rows` of actions actually taken, keeping the existing semantics of [train/history_ppo.py](../../train/history_ppo.py)).
- **`belief_head` and `outcome_head`**: in the first round continue to read the original 512-dimensional `state`, without changing its semantics.

### 4.3 Exact parameter accounting (replacing the original 1.84M `fusion`, without the exaggerated "equivalent parameters" conversion)

Each `CandidateBoardRound` contains: the report cross-attention ($4D^2$) + the advisors' 8×8 self-attention ($4D^2$) + the advisor FFN ($8D^2$) + the feedback cross-attention ($4D^2$) + the candidate FFN ($8D^2$), about **$28 D^2$** in total. The front and back stages (8 advisor projections, the candidate projection, the position direct-path projection, and the two-layer scoring head) are about 1.28M at width 256, of which the 8 independent advisor projections account for 1.05M; the inputs of the `lead` / `response` heads change from 768 to `D`, each a little smaller:

| Configuration tier | Interaction core setting (`M=8`) | Per-round parameters | Net new parameters after replacing the old `fusion` (1.84M) | Actor total parameters | Note |
|---|---|---:|---:|---:|---|
| **Current baseline** | `fusion: 768→1024→1024→1` | — | 0 | **6.88M** | November 30 line |
| **Option A · width 256 · 4 rounds unshared** | `D=256`, FFN `1024`, 8 heads, 4 sets of independent weights | ~1.85M | +6.7M (4 rounds ~7.38M + front/back stages ~1.28M − two heads ~0.13M − 1.84M) | **~13.6M** | main run this round |
| **Option A · width 384 · 4 rounds unshared** | `D=384`, FFN `1536`, 8 heads, 4 sets of independent weights | ~4.14M | +16.6M (4 rounds ~16.58M + front/back stages ~1.97M − two heads ~0.10M − 1.84M) | **~23.5M** | parameters and compute both significantly higher; whether to adopt it is decided by real speed tests |
| **Loop-switch version · width 256** | `D=256`, 1 set of weights looped 4 rounds | ~1.85M | +1.2M | **~8.0M** | the same forward/backward matrix compute as option A at width 256 (fewer parameters, lower gradient-reduction and optimizer cost) |

> Rough compute estimate (in multiply-adds, not measured): at width 256 and 4 rounds, each candidate costs about 790,000 multiply-adds per round, about 3.15 million over 4 rounds, which is 2.5 times the roughly 1.25 million per candidate of the current scorer; the advisor side adds about 34 million per decision, equivalent to computing about 11 more candidates. Converted at an average of 46 candidates, the scoring compute per decision is about 3 times the current one, and about 7 times at width 384. Real seconds are determined by the step-1 speed test.
>
> Note: the above are values derived from the formulas; after implementation, the exact `numel()` count of the instantiated model prevails. At 36,000 updates, every extra second per update adds 10 hours to the whole run (20 GPU-hours more on two cards); width and the number of rounds (3 versus 4) are decided by the owner after the real `u25792` batch speed test gives actual seconds.

### 4.4 Critic value-network upgrade (keeping the scalar head)

- Widened from `512 × 3` (1,562,113 parameters) to **`1024 × 3` (exactly 4,172,801 parameters)**; the existing CLI switches `--critic-width 1024 --critic-layers 3` already support this directly, with no change to the Critic architecture.
- **Keep the scalar value head (do not change to a 6-class head)**: the original draft ignored the real rule that both sides' returns are 0 when passing A ([cpp/src/state.cpp](../../cpp/src/state.cpp)), and the Critic fits a continuous GAE target ([train/advantages.py](../../train/advantages.py)), so changing to a classification head would mix up the training objective.

### 4.5 Random step count `K` in Loop mode and the PPO contract (effective when the switch is on)

- Option A (4 rounds unshared) by default executes all `R` rounds on every decision, with no change to the PPO sampling and buffer protocol.
- When `--candidate-share-rounds` and random-step-count training are on:
  - the learner independently samples `K ∈ {2, 3, 4}` at each step (dropping the shallowest `K=1`, for example sampling at `15% / 25% / 60%`), and frozen old snapshots always use `K = K_max = 4`;
  - `SequenceRolloutBuffer` stores each decision's `loop_steps` (`uint8`); the learning side is passed the same `loop_steps` for recomputation, and slices by `K` in descending order to exit finished samples early (zero redundant compute);
  - the Critic still sees only `s`, estimating the average value $V(s)$ under this mixed-depth policy, with no extra `K` input needed;
  - **Dual-probability acceptance**: before the PPO update, check `logp` against `behaviour_logp` (after adding exploration) grouped by `K`; after shuffling row order, across device paths and after restoring a checkpoint, the maximum absolute log-probability error must satisfy the repository's existing tolerance (`≤ 3e-5`).

---

## 5. Step-by-step landing order, engineering change surface and speed-test plan

### 5.1 Recommended execution order (measure real speed first, then integrate fully)

1. **Step 1 (half a day): write only the standalone core module + speed-test it with real `u25792` game batches**
   - Implement only the `CandidateBoardRouter` module (and the new operator `segment_softmax_nd`); note that `candidate-counts.json` stores only summary statistics, so real batches with candidate features and batch boundaries must be re-captured from real `u25792` games (including the real long-tail distribution with mean ~46 and peaks of 4,000+ candidates, rather than the cold-start random-play distribution), and the forward + full backward timing and peak memory statistics are run;
   - Same-machine measurements to compare: `D=256` vs `D=384`, `R=3` vs `R=4`, and the actual time increase from the widened Critic `1024×3`; also run the current scorer on the same batch of data, to give "how many times the old scorer the new core is";
   - **Which machine to measure what on**: relative multiples and the sizes of the tensors can be measured on the owner's Mac, with no need to wait. Absolute seconds and peak memory must be measured on the cluster L40S used for formal training, in the actual configuration of 4 processes per card, which has to wait until the job running on December 5 ends and the cluster frees up;
   - **Old-checkpoint batching must be measured too**: per §2.3 item 4, measure separately the time under the new core of the two ways of writing it, "pad then compute together" and "no padding, compute in segments by identity", to decide which one step 2 adopts;
   - If the speed test finds that the indexed expansion of `Q_b[rows]` / `K_b[rows]` / `V_b[rows]` becomes a memory-bandwidth bottleneck at high `sum_C`, evaluate a fused implementation or a lightweight Triton kernel directly in this stage, **and hand the real seconds to the owner to choose the width and number of rounds** (per the owner's decision, no hard elimination line).
2. **Step 2: integrate the training, batching and evaluation paths, pass all gates, and add one full-step two-card speed test**
   - Integrate [train/history_model.py](../../train/history_model.py), [train/history_config.py](../../train/history_config.py), [train/history_snapshot_batch.py](../../train/history_snapshot_batch.py) (and the `history_rollout.py` / `history_ppo.py` needed by the Loop switch) and the evaluation entry points (`eval/history_policy.py`, `eval/batched.py`, `eval/danlm/batched_arena.py`);
   - **Old-checkpoint batching no longer pads candidates**: the current padding layout in `history_snapshot_batch.py` inflates candidate rows by about 11.5 times (§2.3 item 4). The new core changes this path to no padding (segmented by identity, or grouped by size), as the step-1 measurements dictate; the report step's segmented softmax would also need extra masking under the padded layout, which is another reason not to keep padding;
   - Make [train/history_cuda_graphs.py](https://github.com/XiyaoWang0519/GuanZero/blob/63dfff1ed5a029f7f5a88780d0eff25875448c8a/train/history_cuda_graphs.py) (deleted from the repository on 2026-12-07), [train/history_decision_graphs.py](https://github.com/XiyaoWang0519/GuanZero/blob/63dfff1ed5a029f7f5a88780d0eff25875448c8a/train/history_decision_graphs.py) (deleted from the repository on 2026-12-07) and [eval/botzone/numpy_actor.py](../../eval/botzone/numpy_actor.py) explicitly reject the new structure (especially to avoid `history_decision_graphs.py` silently dropping the random `K`);
   - Complete the unit tests: zero regression with the switch off by default, no hidden-card leakage, `segment_softmax_nd` forward/backward against shuffling and 1-vs-5,000 mixed batches, errors across the scalar/cache/batching/training four paths `≤ 3e-5`, gate-zero identity and the **non-zero policy gradient on the last round's `g_b`** check, PPO `logp`/`behaviour_logp` validation, and a full local pass of `./scripts/check.sh`;
   - **Formal two-card full-step speed test (45 updates, median of the last 35)**: after integration, on the formal two-card topology (with `--ddp-backend ipc`), run the current baseline and the selected option A for 45 updates each as a short run on the same machine, recording sampling seconds, learning seconds (including full-parameter gradient reduction and the optimizer step), full-step seconds and peak memory. These measured numbers are used both to learn in advance how many more hours the whole run will take (with no hard elimination line) and directly as the baseline seconds for the §6 "same GPU time" conversion.
3. **Step 3: after the two running lines finish on December 5, formally start the full training**
   - Decide `private_obs_mode` from the same-deal results of the November 30 line `u36000` and the December 4 no-masking line (if they cannot be told apart, keep the November 30 setting so its complete curve can be compared directly);
   - Turn on `--ddp-backend ipc` and all existing history paged-cache switches by default, and start a complete training run (if the remaining credit is sufficient, a shared Loop-switch comparison can also be run later as needed).

---

## 6. Evaluation and win-determination plan

All comparisons are run under the standard duplicate protocol (swapping seats for each whole deal, resampling 95% confidence intervals clustered by deal, without mixing in old-rule checkpoints):

1. **How strong the new recipe is overall (core goal)**:
   - At **400 million, 800 million, 1.2 billion and the endpoint (about 2.36 billion) decisions**, periodically evaluate against DanLM with 4,000 standard deals (20,000 at the endpoint), and compare against the current baseline with the same input settings on two curves: at the **same number of decisions** and at the **same GPU time**;
   - The "same GPU time" must be converted on the same machine with the same switches: the new run will turn on `--ddp-backend ipc`, and the November 30 line did not have it on the cluster. Before starting, run the baseline for 45 more updates on the same machine with the same switches to measure seconds per update, and convert with that number rather than using the times in the November 30 line's logs directly, otherwise the new structure would get the benefit of this switch for nothing;
   - The endpoint checkpoint plays the baseline's final version directly in duplicate with seats swapped (4,000 deals or more), reporting the whole new recipe's (candidate-interaction architecture + Critic widening) net levels per round and win rate;
2. **If shared Loop mode is enabled, additionally measure the per-step gain on the same checkpoint**:
   - Lock in `K=4` versus `K=2` (versus `K=1` if 1 round is included) as the main comparison in advance, and report each step count's net level difference and single-hand latency with independent fresh deals; `K=6, 8` are classified as extrapolation experiments and listed separately.
3. **Breakdown of real-play behavior (to see what was improved and also what was broken)**:
   - On independent deals, extract key decisions where the new model and the baseline (or different `K` in Loop mode) disagree, and replay single-step counterfactuals with hidden cards and subsequent policy fixed, focusing on mid-to-late-game leads, breaking up hands and double-up coordination, **always judging by the final net level difference rather than by hand-written heuristics** (see the [u25792 pass review](finish-or-pass-u25792-2026-12-04.en.md)).

---

## 7. References and verifiable sources

- Repository design boundary and historical design: [docs/DESIGN.md](../DESIGN.md) (§1.1, §7.5, §7.6)
- Current model and training implementation: [train/history_model.py](../../train/history_model.py), [train/history_attention.py](../../train/history_attention.py), [train/history_ppo.py](../../train/history_ppo.py), [train/history_ddp.py](../../train/history_ddp.py), [train/history_snapshot_batch.py](../../train/history_snapshot_batch.py), [train/history_decision_graphs.py](https://github.com/XiyaoWang0519/GuanZero/blob/63dfff1ed5a029f7f5a88780d0eff25875448c8a/train/history_decision_graphs.py) (deleted from the repository on 2026-12-07), [train/advantages.py](../../train/advantages.py), [cpp/src/state.cpp](../../cpp/src/state.cpp)
- Recent baseline and diagnostic reports: [u25792 evaluation](greedy-fresh-u25792-2026-12-04.en.md), [recent training review](recent-training-runs-2026-12-04.en.md), [u25792 pass review](finish-or-pass-u25792-2026-12-04.en.md), [speed topic](../topics/speed.en.md), [history-use topic](../topics/history-use.en.md)
- External structure references: Set Transformer ISAB ([Lee et al., ICML 2019](https://proceedings.mlr.press/v97/lee19d.html)); GLM-5.4 official note ([Z.ai Blog](https://z.ai/blog/glm-5.4?lang=en)); Huginn (see [DESIGN.md §2](../DESIGN.md#2-evidence-and-research-questions))
