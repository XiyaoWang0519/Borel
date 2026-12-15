[中文](rank-field-frontend-plan-2026-12-06.md) | **English**

# Plan (v2 final, aligned with Tier B scale-up): a 15-rank structured front end for Guandan + candidates reading the rank drawer directly (2026-12-06)

> **Status: `〔Current〕` (merged into `main` commit `cf3b254` on 2026-12-07 as the one-step B+ plan, and after passing the final Modal 2× L40S acceptance, launched as cluster job 23881; see the [B+ launch record](bplus-run-2026-12-07.en.md)).**
>
> **Implementation addendum (2026-12-07)**: following the second-round dual review by Claude/GPT, `cand_rank_norm` output is explicitly multiplied by `has_cards` so that the `Pass` contribution is strictly 0; turning on direct reading without the rank drawer raises an error directly; the learner side recomputes the dual-order bias from the live parameter `B_power_rel` every time to keep gradients; the final measured parameter count is Actor 33,068,451 + Critic 10,195,969 = 43,264,420 (front end 5,056,832 + direct read 75,264). The owner finally decided not to split it into two steps and to put the combined version directly on the cluster as an uncapped long run.
>
> This document is the final engineering and experiment specification for the next-generation architecture upgrade. It is **not** an experimental result and **does not constitute** authorization to start long training, stop running jobs or rent compute. All new switches are off by default and the `cpp/` rules engine is not modified.
>
> **v1 → v2 revision summary (2026-12-06 / 2026-12-07)**:
> 1. **Adopted Claude's full structure suggestion as decided by the owner**: (a) cancel the 4-slot pooling; the 16 drawers are flattened directly and passed through `Linear(16×D → state_width)` to avoid an information bottleneck; (b) **add "candidates reading the rank drawer directly"** (each candidate, in proportion to the card count it plays in each rank, takes values directly from up to 5 involved rank drawers into `cand_0` of `CandidateBoardRouter`, so that rank reasoning feeds straight into move scoring); (c) explicitly derive a **27-bit wild-card flag** (heart slot × `is_round_level`) and set a **separate small projection for the jokers**; (d) the straight-order bias becomes a static learnable `[H, 16, 16]` table per layer, dropping the false `K-A-2` wrap-around; (e) no 8-slot cross-attention initialization, no history re-injection, no change to the Critic, and no new fields on `DecisionInputs`.
> 2. **Corrected the measured state and aligned with the Tier B scale-up baseline**: 23810 / 23854 stopped at `u7123` on December 6 at 17:42; running on the cluster since 17:43 is **23860** (Tier A: Route A + 4-round advisor + no masking, Modal timing 8.25–8.88 seconds); meanwhile **Tier B (42.13M total parameters = Actor 31.93M + Critic 10.20M, commit `baed63f`)** has passed 154 CUDA unit tests and a 75-step full-opponent stress test on Modal 2× L40S (24-opponent peak memory **31.1–31.4 GiB**, steady-state step **10.12 seconds `[10.00, 10.25]`**, 12.5–13.1 seconds when converted for the cluster). This plan natively fits Tier A (`state_width=512, router_width=256`) and **Tier B (`state_width=1024, router_width=384`)**; under Tier B, after replacing the existing `1849→1024×3` (3.99M parameters) MLP front end, the net parameter increase is very small and there is ~13 GiB of memory headroom.
> 3. **Corrected the wording and acceptance thresholds (absorbing the Claude & GPT consensus)**: removed the unmeasured wording "+3%–8% / get 80% of the gain", replaced by exact multiply-add counts, with 45-step same-machine two-GPU measured seconds as the standard; the pass line is tightened to **three milestones at 150M, 300M and 600M pointing the same way + the 95% interval of the 4,000-deal head-to-head at the endpoint being entirely above 0 (same GPU-time basis)**; made explicit that the compute source for the control and experiment arms needs the owner's approval; dropped the untested "changing hidden cards leaves it unchanged", replaced by "the decomposition reads only `obs`/`cand` and the 1,849 dimensions can be restored bit by bit".

---

## 1. Background and the aligned baseline state (as of 2026-12-07 00:47 Toronto time)

| Baseline tier | Status | Actor / Critic structure | Total parameters | Modal 2× L40S measurement (TF32 + Route A + `ipc`) |
|---|---|---|---:|---|
| **Tier A (job 23860)** | Running on the cluster (since December 6 17:43, expected to reach 600M decisions on December 7 at 21:00) | `private 512×3`, `trunk 1024`, `action 128`, `router 256×4`, `critic 1024×3`, `stream 128×4` + Route A | 18.26M (14.09M + 4.17M) | 8.25–8.88 seconds/step |
| **Tier B (commit `baed63f`)** | Passed 154 CUDA unit tests and the 75-step full-opponent stress test; waiting for the owner to set a time to take over the cluster | `private 1024×3` (3.99M), `trunk 2048`, `action 256`, `router 384×4`, `critic 1536×4`, `stream 128×4` + Route A | **42.13M** (31.93M + 10.20M) | **10.12 seconds `[10.00, 10.25]`**, 24-opponent peak memory **31.1–31.4 GiB** (limit 44.4 GiB) |

**Why do Option A first (static 15-rank front end + candidate direct read) and defer Option B (the full 16×64 space-time FTT)**:
- Option A and Option B test two different questions: Option A tests the value of "reasoning over the current cards by 15 ranks with shared weights + candidates reading the corresponding rank drawers directly"; Option B additionally adds "each rank independently looking back over a dynamic 64-step timeline", but it is incompatible with the existing paged KV cache, the Triton paged attention and the just-validated Route A, and its cost is larger by an order of magnitude.
- If Option A wins at the same compute, it can directly serve as the upgrade of Tier B (**Tier B+**); if Option A ties, Option B still cannot be ruled out from that, and the conclusions of the two are recorded separately.

---

## 2. Detailed architecture specification (the only v2 wording)

### 2.1 100% lossless decomposition of `obs` (1,849 dimensions) + explicit wild-card bits + separate joker projections

Checked bit by bit by Claude and GPT against [cpp/include/gd/cards.h](../../cpp/include/gd/cards.h), [cpp/include/gd/encoder.h](../../cpp/include/gd/encoder.h) and [cpp/src/encoder.cpp](../../cpp/src/encoder.cpp):
- `card_of(rank, suit) = rank * 4 + suit` (`rank ∈ 0..12` corresponds to 2..A, `suit ∈ 0..3` corresponds to `S, H, C, D`, `kHearts = 1`; small joker `52`, big joker `53`);
- `obs` contains **27 card planes of 54 dimensions** (`27 × 54 = 1,458` dimensions in total) and **391 dimensions of non-card global features**, `1,458 + 391 = 1,849 == gd.OBS_DIM`, every bit appearing exactly once, 100% lossless.

All decomposition is computed on the GPU from `obs` (no new fields on `DecisionInputs`; it goes through `mask_public_obs` first and is decomposed afterwards, compatible with every `private_obs_mode`):

1. **13 natural-rank drawers (`r = 0..12`, 2..A, sharing the same projection `nat_in_proj`)**:
   - The slice of the 27 card planes over the 4 suits of this rank: `27 × 4 = 108` dimensions (fixed `(S, H, C, D)` order, keeping straight-flush suit alignment);
   - **Explicit wild-card derived bits (27 dimensions, purely derived, lossless)**: take the values of the heart slot (`suit = 1`) in the 27 planes above, multiplied elementwise by `is_round_level[r]` of that rank (read from `obs[:, 748:761]`) — so these 27 bits are nonzero only on the drawer of the current level card, directly marking "in hand / unseen / played by all four players / current trick / each player's previous play / tribute card / known held cards, the heart of this rank is a wild card";
   - Role bits (3 dimensions): `is_round_level`, `is_own_team_level`, `is_opp_team_level` (read from `kObsLevels`);
   - **Total `108 + 27 + 3 = 138` dimensions per natural rank** → `nat_in_proj: Linear(138, D)`.
2. **2 joker drawers (`r = 13` small joker, `r = 14` big joker, each with its own small projection, not sharing weights with spades)**:
   - Take the values of the 27 card planes at `card 52` (small joker) or `card 53` (big joker) (`27` dimensions) → `bj_in_proj: Linear(27, D)`, `rj_in_proj: Linear(27, D)`.
3. **1 global drawer (index `15`)**:
   - Receives all 391 dimensions of non-card slices of `obs` (`kObsCardsLeft` 84 + `kObsFinishStatus` 16 + `kObsLevels` 39 + `kObsWildHeld` 3 + `kObsWildUnseen` 3 + `kObsWildFlags` 12 + `kObsTrickTop[108:154]` 46 + `kObsTrickHolder/Passes/Leading` 9 + `kObsLastAction[0..2][108:154]` 138 + `kObsPhase` 3 + `kObsRoles` 6 + `kObsTribute[0..3][54:62]` 32 = `391` dimensions) → `global_in_proj: Linear(391, D)`.

### 2.2 Guandan dual-order embedding and the 16×16 self-attention dual-order bias

- **Initial node embedding**:
  - Read `round_level = argmax(-1)` (`0..12`) from `obs[:, 748:761]` with zero synchronization, and look up the dynamic size order `power_id ∈ 0..14` of the 15 ranks through the constant table `POWER_TABLE[13, 15]` (strictly reproducing `gd.power(r, level)`);
  - The natural-rank and joker drawers add `seq_emb[r]` (15 entries) + `power_emb[power_id]` (15 entries); the global drawer adds `global_emb`.
- **Per-layer 16×16 self-attention dual-order bias (Pre-LN + QK-Norm + explicit FP32 16×16 softmax, not triggering masked efficient SDPA)**:
  - **Static straight/slot bias**: a learnable table per layer `B_seq: [H, 16, 16]` (**no circular wrap-around**, to avoid encoding the illegal `K-A-2` as adjacent);
  - **Dynamic size-order bias**: a learnable bucket table per layer `B_power_rel: [H, 30]` (`power(i, level) - power(j, level) ∈ [-14, +14]`, 29 buckets in total, + a 30th bucket for those involving the global slot), pre-indexed over the 13 levels as `[13, H, 16, 16]`, with one lookup `bias[round_level]` in the forward pass;
  - The rest of the structure is unified with the current network: FFN `D → 4D → D`, `LeakyReLU(0.01)`, with `LayerNorm(D)` added on the last layer to output `tokens: [n, 16, D]` (the first 15 being `rank_tokens: [n, 15, D]`).

### 2.3 Bottleneck-free output merge (replacing the original `self.private`)

- Cancel v1's 4-slot pooling: flatten `tokens [n, 16, D]` into `[n, 16*D]`, and through a single-layer `out_proj: Linear(16 * D, state_width)` + `LayerNorm(state_width)` + `LeakyReLU(0.01)` output `private: [n, state_width]` (Tier A `512`, Tier B `1024`);
- `private` then goes as before into `query_proj` → `private_decoder` (including Route A) → `trunk` → `state [n, state_width]`; the existing history stream, Route A and `belief_head` / `outcome_head` are left completely untouched.

### 2.4 Candidates reading the rank drawer directly (`CandidateBoardRouter` hookup)

Before entering the 4-round advisor interaction, every legal candidate directly reads the rank drawers involved in the cards it plays (computed on the GPU from the existing `cand[:, :108]`, with zero new fields and zero `[sum_C, 15, D]` large tensor allocations):

1. **One-off projection per decision (computed only `n` times, not scaled up by the number of candidates)**:
   ```text
   R_cand = cand_rank_proj(rank_tokens)                 # [n, 15, D_router]
   ```
2. **Card-count-weighted extraction of up to 5 involved ranks per candidate (pure device-side vectorization, no loops, no synchronization)**:
   - Any legal Guandan play (single, pair, triple, full house, straight, consecutive pairs, plate, bomb, straight flush, four jokers) involves at most **5 distinct ranks** (a pass involves 0);
   - From `cand[:, :54] + cand[:, 54:108]`, merge by rank to get each candidate's played card count over the 15 ranks `rank_cnt: [sum_C, 15]` (`0..8`);
   - Take the 5 slots with the largest counts in each row `top_cnt, top_idx = rank_cnt.topk(5, dim=-1)` (`[sum_C, 5]`; at most 5 ranks are nonzero, so `topk(5)` exactly covers all ranks involved in the candidate);
   - Normalized count weights `w = top_cnt / top_cnt.sum(-1, keepdim=True).clamp_min(1.0)` (`Pass` is all `0.0`; in the full house `888+55`, 8 takes `3/5` and 5 takes `2/5`, naturally distinct from `555+88`);
   - Pool the rank representation:
     ```text
     cand_rank_ctx = (R_cand[rows[:, None], top_idx] * w[..., None]).sum(dim=1)  # [sum_C, D_router]
     ```
3. **Gated, controlled merge into the round-0 candidate initial value of `CandidateBoardRouter`**:
   ```text
   cand_0 = cand_in_proj(action_tower(cand_raw)) + state_to_cand(state)[rows] + cand_rank_gate * cand_rank_norm(cand_rank_ctx)
   ```
   where `cand_rank_gate` is a learnable per-channel gate (initial value `0.1`; when set to zero it degenerates strictly to the version without direct read, a smooth cold start).

---

## 3. Parameter count and compute ledger (exact estimates; the 45-step two-GPU measurement prevails)

| Configuration tier | `self.private` MLP being replaced | 15-rank front end (including `16D→state_width` and candidate direct read) | Net parameter change (relative to the whole model) | Front-end multiply-adds per decision (relative to the original MLP) |
|---|---|---:|---:|---:|
| **Tier A + `D=128, L=3`** (`state=512, router=256`) | 1.47M | ~1.71M (trunk 0.60M + merge 1.05M + input/direct read 0.06M) | +0.24M (+1.3%) | ~9.4M MACs (~6.4× the original MLP) |
| **Tier A + `D=192, L=4`** (`state=512, router=256`) | 1.47M | ~3.51M (trunk 1.77M + merge 1.57M + input/direct read 0.17M) | +2.04M (+11.2%) | ~28.3M MACs (~19× the original MLP) |
| **Tier B + `D=192, L=4`** (`state=1024, router=384`, **main recommendation**) | **3.99M** | **~5.11M** (trunk 1.77M + merge 3.15M + input/direct read 0.19M) | **+1.12M (+2.7%)** | ~28.3M MACs (~7.1× the original Tier B MLP) |
| **Tier B + `D=256, L=4`** (`state=1024, router=384`, **high-capacity alternative**) | **3.99M** | **~7.58M** (trunk 3.15M + merge 4.19M + input/direct read 0.24M) | **+3.59M (+8.5%)** | ~50.3M MACs (~12.6× the original Tier B MLP) |

*Note: the candidate direct-read step only does 5 indexed weighted sums per candidate (about `5 × 384 = 1,920` multiply-adds), which is completely negligible compared with the Tier B 4-round 384-wide advisor (about 7.1 million multiply-adds per candidate). The actual whole-step time increment is given by the measured numbers of the 45-step Modal 2× L40S timing in step 1; no percentage is guessed in advance.*

---

## 4. Engineering change surface, parallel paths and unit-test gates

Strictly follows the [train/README.md](../../train/README.md#checklist-adding-a-model-input-or-changing-the-actor) checklist (off by default, zero `cpp/` changes, no interference with running cluster jobs):

| File | Change |
|---|---|
| `cpp/`, `python/` | **Zero changes** |
| `train/history_rank_encoder.py` (new) | Lossless 1,849-dimension decomposition (including the 27 explicit wild-card bits and the separate joker slots), `POWER_TABLE`, dual-order bias, `RankFieldPrivateEncoder`, `extract_cand_rank_weights(cand)` and the stacked forward for old checkpoints (looking up the dual-order bias by `(identity, round_level)`) |
| `train/history_config.py` | Add `--private-rank-layers` (default `0`, off), `--private-rank-width` (default `192`), `--private-rank-heads` (default `8`), `--candidate-rank-readout` (default off); validation depends on `private_hidden > 0` (and turning on `--candidate-rank-readout` requires both `private_rank_layers > 0` and `candidate_router_rounds > 0`); not in `RESUME_OVERRIDES` |
| `train/history_model.py` | `HistoryPolicyConfig` and `config_record` (omitted when 0/False by default); the new module goes after `round_summarizer` and before `lead_head`, initialized with its own `fork_rng` seed; `decision_states` keeps its compatible signature, adding an internal method `decision_states_with_ranks` (or returning an optional `rank_tokens`), and `candidate_outputs` / `candidate_logits` gain an optional default `rank_tokens: Tensor | None = None` passed to all callers (`history_ppo.py`, `history_rollout.py`, `eval/batched.py`, `eval/danlm/batched_arena.py`, `eval/search.py`, `eval/history_policy.py`, `play/server.py`) |
| `train/history_candidate_router.py` | `CandidateBoardRouter.forward` and the stacked-function forward gain an optional `rank_tokens: Tensor | None = None` and the `cand_raw[:, :108]` direct-read path (behaviour bitwise unchanged when `None` by default) |
| `train/history_snapshot_batch.py` | Complete the per-identity stacked weights and batched forward of `RankFieldPrivateEncoder` and `cand_rank_proj` (take special care that each identity's own dual-order bias table is looked up by `(identity, round_level)`) |
| `history_paged_cache.py` / `history_paged_attention*.py` / `history_round_summary.py` / `history_candidate_router_kernel.py` | **Zero changes** |
| `history_cuda_graphs.py`, `history_decision_graphs.py`, `eval/botzone/numpy_actor.py` | Explicitly reject `private_rank_layers > 0` |

**Required unit-test gates (local `./scripts/check.sh` + Modal CUDA gates all green)**:
1. **Zero regression when off by default**: with `private_rank_layers=0`, same-seed initialized weights, forward scores and 2 PPO updates are bitwise unchanged;
2. **Lossless restoration of 1,849 dimensions**: a random `obs` (including all 13 levels, tribute cards, pairs, jokers) split into `13×138 + 2×27 + 391` can restore all 1,849 original dimensions exactly, and confirm that the decomposition function reads only `obs` (touching no hidden cards or external state);
3. **Dynamic size order and wild-card verification**: iterate over all 13 levels, check bit by bit that `POWER_TABLE` equals `gd.power(r, level)`, and that the 27 wild-card features equal the heart slot only when `r == round_level` and are always 0 for other ranks;
4. **Exactness of the ≤5-rank candidate direct read**: cover all patterns (including pass, single, full house `888+55` vs `555+88`, straight flush, four jokers, double wild-card combinations), verify that `topk(5)` omits no nonzero rank, that the `Pass` contribution is strictly 0, and that with `cand_rank_gate=0` it degenerates strictly to the version without direct read;
5. **Multi-path numerical consistency**: scalar / `BatchedHistoryCache` / `PagedHistoryCache` + Route A / `history_snapshot_batch` (multiple identities with different level cards in one mixed batch) / the `history_ppo` learner side, with the maximum absolute error over all paths `<= 3e-5`;
6. **Tier B CUDA gates + gradient flow check**: verify that 154+ CUDA tests are all green, and that `nat_in_proj`, `bj_in_proj`, `rj_in_proj`, `B_seq`, `B_power_rel`, `cand_rank_proj` and `cand_rank_gate` all receive nonzero policy gradients.

---

## 5. Step-by-step verification, compute budget and rollout pace (not blocking the main cluster long run)

### Step 1: implementation + unit tests + Modal 2× L40S 45-step same-machine timing (very low cost, no interference with the cluster)
- Implement the code above on a separate branch and pass the full local `./scripts/check.sh`;
- On Modal 2× L40S (same topology as `baed63f`: TF32 + Route A + `ipc` + 24-opponent memory stress), run the 45-step timing and directly compare the **Tier B baseline (10.12 seconds / 31.4 GiB)** with:
  - **B+ (`D=192, L=4`)**
  - **B+ (`D=256, L=4`)**
- Measure the real whole-step seconds and peak memory (gates: 24-opponent peak memory ≤ 36 GiB, and an acceptable whole-step time increase relative to Tier B).

### Step 2: controlled from-scratch training comparison (needs the owner's separate approval of the compute location and start time)
- **Do not delay Tier B going first**: the suggestion is, on another thread's pace, to first send the already verified **Tier B baseline** to the cluster for a long run (it naturally becomes the **baseline arm** for the later comparison, at zero duplicate cost);
- If the step 1 timing passes and the owner approves starting the B+ comparison (about 600M decisions ≈ 9,150 updates, about 25–30 hours on two L40S; whether to use free cluster slots or Modal paid credit is to be decided by the owner at that time):
  - Run to **600M decisions** with the same recipe and seed, measure the net level difference against DanLM at **150M, 300M and 600M decisions** on 4,000 standard deals, and at the endpoint (taking points at the same GPU time and the same number of decisions) run a **4,000-deal head-to-head duplicate match with seat swap** against the Tier B baseline.
- **Pass line (absorbing Claude's tightening suggestion)**:
  - **The three milestones at 150M, 300M and 600M lead against DanLM on the same deals in the same direction**, and **the 95% interval of the 4,000-deal head-to-head at the endpoint at the same GPU time is entirely above 0**, before B+ is promoted to the next-generation main model; a small lead at a single point, or a tie at the same time, does not change the main model.

---

## 6. References

- [MIT FTT paper reading and first-level measurement comparison (2026-12-02)](field-time-transformer-paper-2026-12-02.en.md)
- [Advisor 4-round candidate interaction network plan (2026-12-04)](loop-transformer-plan-2026-12-04.en.md)
- [Route A: this deal's raw stream + high-dimensional per-seat summaries of past deals, plan (2026-12-06)](route-a-round-summary-plan-2026-12-06.en.md)
- [Speed topic](../topics/speed.en.md) · [STATUS.md](../STATUS.en.md)
- Current code contracts: [cpp/include/gd/cards.h](../../cpp/include/gd/cards.h) · [cpp/include/gd/encoder.h](../../cpp/include/gd/encoder.h) · [cpp/src/encoder.cpp](../../cpp/src/encoder.cpp) · [train/history_model.py](../../train/history_model.py) · [train/history_decoder.py](../../train/history_decoder.py) · [train/history_candidate_router.py](../../train/history_candidate_router.py) · [train/history_snapshot_batch.py](../../train/history_snapshot_batch.py) · [train/README.md](../../train/README.md)
