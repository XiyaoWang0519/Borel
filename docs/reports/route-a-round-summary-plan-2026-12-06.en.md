[中文](route-a-round-summary-plan-2026-12-06.md) | **English**

# Plan (final): Route A — the full raw stream for this deal + per-seat high-dimensional summaries of past deals (2026-12-06)

> **Label**: [plan, not executed] · **Status**: architecture and engineering design final, for implementation and review; contains no measured strength or training gains.
> **Baseline code**: `main` @ `7da728d` (includes all the speedups of PR #16: `--tf32`, `--rollout-snapshot-decoder-kv-cache`, `SnapshotHeads.frozen_interval`).
> **Research boundary**: fully complies with [DESIGN.md](../DESIGN.md) and `AGENTS.md` — pure self-play within this lineage, no external priors, public history and summaries never contain any private information, **no change to the `cpp/` rules engine (engine digest stays the same)**, no change to `TOKEN_SCHEMA_VERSION`.

---

## 1. Why Route A (a one-page summary for the owner)

Today (2026-12-06), on the real checkpoint `u2108` of job 23810, we completed the **long-history steady-state breakdown** (`mean_prefix ≈ 617`): with `--tf32` on, the full step on dual L40S is already down to **8.52 seconds** ([speed topic](../topics/speed.en.md)), but in the learning forward and backward **44.9%** of the compute is still spent re-reading the raw cross-deal ledger:

| Submodule (`u2108` long-history steady state, `--tf32` on) | Forward + backward time | Share |
|---|---:|---:|
| `candidate_router` (4-round advisor) | 117.4 ms | 47.8% |
| **`private_decoder` (reads history by hand)** | **78.3 ms** | **31.9%** |
| **`stream_encoder` (reads public history)** | **31.9 ms** | **13.0%** |
| `critic` + `action_tower` | 5.6 ms | 2.3% |

Also, from the standpoint of modeling ability: having 3 layers of cross-attention search, at every decision, through a raw play stream of 600-900 plays spanning the previous 6-10 deals "like a needle in a haystack" to induce the opponent's play style is both slow and hard to learn.

The core of **Route A** is very simple and direct:
- **This deal's cards (Current Round)**: keep **100% of the full raw public play sequence** (about 70-130 plays), not a word lost, guaranteeing zero loss for card counting, calculation and coherent reasoning within this deal.
- **Past deals (Completed Past Rounds `0 .. r-1`)**: each time a deal finishes, a **seat-equivariant `RoundSummarizer`** immediately distills all the public plays of that deal into **4 high-dimensional per-seat summary vectors** (1 per player, width `width = 128`, optionally 2 per player for 8 in total). After that, the raw KV cache of the past deal is released at once, keeping only the very light summary vectors.
- **History length entering `PrivateCrossDecoder`**: from the original **600-900** straight down to **`1 + 4·r + L_r ≈ 90-160`** (at most about 160 even when reaching the closing deal 16).

**Expected gains (inference, to be measured on Modal 2× L40S after implementation)**:
1. **Better for reading people across deals**: each past deal is explicitly distilled into a high-dimensional representation of "how the previous seat / partner / next seat / I played that deal", directly aligned with the relative-seat and relative-deal-gap biases `PrivateCrossDecoder` already has, making it easier to read styles such as aggressive/conservative/likes to break bombs/protects the partner.
2. **Both speed and GPU memory fall**: the `private_decoder` sequence is about 5-6 times shorter, the single-attention length of `stream_encoder` about 6 times shorter, and sampling paged cache and old-checkpoint memory drop greatly; stacked with PR #16 (8.52 seconds), the full step on dual L40S may be pushed further to the **6-second range**, with no need to hand-write a complex long-sequence `private_decoder` backward Triton kernel.
3. **Painless compatibility with existing single-deal evaluation**: the DanLM 4,000-deal duplicate evaluation is entirely deal 0 (`round_index == 0`), with no past-deal summaries, and is fully isomorphic to the single-deal full-history model.
4. **Needs training from scratch**: this is a structural upgrade of the history representation, with no migration of old weights, to be trained from scratch as a new lineage together with the 4-round advisor + the PR #16 speedup package.

---

## 2. Configuration contract and compatibility (`HistoryPolicyConfig` / `HistoryPPOConfig`)

Strictly follows the three contracts of [train/README.md](../../train/README.md) (off by default, old checkpoints load with zero change, no change to the module construction and initialization order of old seeds):

### 2.1 New configuration fields

| Field (`HistoryPolicyConfig` & `HistoryPPOConfig`) | CLI flag | Default | Description |
|---|---|---:|---|
| `round_summary_tokens` | `--round-summary-tokens` | `0` | `0` = off (current full history); when on it must be a positive multiple of 4 (e.g. `4` = 1 slot per player, `8` = 2 slots per player). Recommended recipe **`4`**. |
| `round_summary_layers` | `--round-summary-layers` | `2` | Number of Pre-LN layers inside `RoundSummarizer` (only effective when `round_summary_tokens > 0`, must be `>= 1`). |

### 2.2 Validation and storage rules
- `config_record(config)` (`train/history_model.py`): when `round_summary_tokens == 0`, **omit** `round_summary_tokens` and `round_summary_layers`, so the structure records of old checkpoints stay verbatim unchanged.
- `HistoryActor.__init__`: construct `self.round_summarizer` only when `round_summary_tokens > 0` (and put it in an independent `fork_rng` seed stream or at the end of the module, ensuring that when off, the initial weights of existing configurations are bit-identical); the number of `rel_step` buckets of `PrivateCrossDecoder` is extended from `39` to `40` only when `round_summary_tokens > 0` (see §3.3).
- **Validation (`HistoryPolicyConfig.__post_init__` and `HistoryPPOConfig.__post_init__`)**:
  - `round_summary_tokens < 0`, or (`round_summary_tokens > 0` and `round_summary_tokens % 4 != 0`) → `ValueError`.
  - When `round_summary_tokens > 0` it is required that:
    - `private_decoder_layers >= 1` (Route A plugs into `PrivateCrossDecoder`, and does not support the deprecated single-layer reader);
    - `window == 0`;
    - `round_summary_layers >= 1`;
    - it is mutually exclusive with `--rollout-private-graphs`, `--rollout-decision-graphs`, `--rollout-triton-cache` (rejected with an error).
- **Not in `RESUME_OVERRIDES`**: structural parameters cannot be switched on or off in the middle of a resume; old checkpoints load with the default `0`.
- **Never modify `cpp/` or `TOKEN_SCHEMA_VERSION`**: `PublicStream` continues to save the whole match's raw public events as is (`tokens`, `rounds`, `phases`), and introduces no private information.

---

## 3. Architecture and mathematical specification (new `train/history_round_summary.py`)

Let `K = round_summary_tokens`, with `S_p = K // 4` slots per seat (recommended `K = 4, S_p = 1`), `width = config.width` (128), `heads = config.heads` (8), `depth = width // heads` (16).

### 3.1 Per-Round Causal Encoding

For the public event slice `E_k = (tokens_k, rounds_k, phases_k)` of any deal `k` (length `L_k >= 0`):
- Directly reuse the existing **`HistoryActor.encode_stream(tokens_k, rounds_k, phases_k, lengths_k)`**!
- The output `H_k` has shape `[L_k + 1, width]`: position `0` is `BOS`, and positions `1 .. L_k` are the causal encoding outputs of that deal.
- **Key properties**:
  1. The sinusoidal positional encoding `sinusoidal(L_k + 1, width)` **restarts from 0 for each deal** (expressing the step order within the deal), while `round_embedding(k)` and `phase_embedding(phase)` are still added as usual (so the encoder knows which deal it is and whether it is the play/tribute phase).
  2. Strictly causal within the deal: `H_k[t]` depends only on the first `t` public plays of this deal, and does not leak later plays of the deal.
  3. For deal 0 (`r = 0`), the encoding result is **mathematically fully equivalent** to the current `encode_stream`.

### 3.2 The seat-equivariant `RoundSummarizer` (compressing completed deal `k`)

The input is the encoding result `H_k` of completed deal `k` (`[B_r, 1 + L_max, width]`, including the `BOS` at position 0), the within-deal event lengths `lengths_k` (`[B_r]`), the 1-based seat of each position `pos_seat_k` (`[B_r, 1 + L_max]`, `0` for BOS/padding, `1..4` for seats 0..3) and the deal number `round_ids` (`[B_r]`, 0-based).

1. **Initial queries `Q^{(0)} ∈ R^{B_r × K × width}`** (index order `q = seat * S_p + slot`, `seat ∈ {0,1,2,3}`, `slot ∈ {0..S_p-1}`):
   - `Q^{(0)}[:, seat, slot] = slot_embed[slot] + round_embed(round_ids.clamp(0, max_rounds - 1))`
   - **Deliberately no absolute seat embedding!** The seat distinction is given entirely by the relative-seat attention bias below, which guarantees strict **4-seat cyclic equivariance** (cyclically shifting the seat numbers of all events by `+1 mod 4` shifts the output summary `Z_k` by exactly 1 seat, maximizing sample sharing and preventing seat overfitting).
   - `slot_embed` has shape `[S_p, width]` (when `S_p = 1` it is one shared base query vector, with small normal initialization `std = 0.02`); `round_embed` has shape `[max_rounds, width]`.

2. **Each `RoundSummaryLayer` (`round_summary_layers` layers in total, default 2, Pre-LN, activation sharing `negative_slope` with `HistoryActor`)**:
   - **Sublayer 1: cross-attention over the public stream within the deal (with QK-norm + relative-seat bias + within-deal phase bias)**
     - `q_normed = LN_q(Q)` → linear projection `q_proj` → reshape `[B_r, K, heads, depth]` → **per-head `LayerNorm(depth)` (Q-norm)**.
     - `kv_src = LN_kv(H_k)` → linear projection `kv_proj` → `k, v` → **per-head `LayerNorm(depth)` (K-norm)** (to prevent the attention lock-up seen in the past).
     - Additive attention bias `bias ∈ R^{B_r × heads × K × (1 + L_max)}`:
       - **Relative-seat bias** `rel_seat_bias[heads, 5]`: `0` = BOS/padding, `1..4` = `((pos_seat_k - 1 - q_seat) % 4) + 1` (`1` = own seat, `2` = next seat, `3` = partner, `4` = previous seat).
       - **Within-deal relative-progress bias** `rel_prog_bias[heads, 5]`: `0` = BOS/padding, `1..4` = the valid event positions `1..L_k` split into 4 segments by `floor(4 * (pos - 1) / max(L_k, 1)) + 1` (opening / middle / late / closing), so the summarizer can clearly distinguish opening probes from endgame run-outs/bombs.
       - Mask padding: `pos > lengths_k` is set to `-inf`; position `0` (BOS) is always visible, avoiding NaN for an empty deal (the extreme test with `L_k == 0`).
     - Call `private_sdpa(q, k, v, attn_mask=bias)` (taking the project's unified L40S-stable backward path!) → `out_proj` → residual added back to `Q`.
   - **Sublayer 2: cross-seat self-attention among the `K` per-seat summaries within the deal (`K = 4` or `8`, microsecond-level cost)**
     - Pre-LN + QK-norm multi-head self-attention, with relative-seat bias `self_seat_bias[heads, 4]` (`((other_seat - q_seat) % 4)`), and if `S_p > 1`, additionally `self_slot_bias[heads, S_p, S_p]`.
     - Purpose: let the summaries of the 4 players refer to each other before settling (who took 1st finisher, who suppressed whom, whether the partner took over the lead).
     - Residual added back to `Q`.
   - **Sublayer 3: Pre-LN FFN**
     - `LN` → `Linear(width, 4 * width)` → `activate(..., negative_slope)` → `Linear(4 * width, width)` → residual added back to `Q`.

3. **Output and metadata labeling**:
   - After the final `self.output_norm = nn.LayerNorm(width)` plus a learnable `summary_kind_bias` (`[width]`), the output is **`Z_k ∈ R^{B_r × K × width}`**.
   - The metadata labeling of each summary token `q = seat * S_p + slot` is **fully unified** with `PrivateCrossDecoder`:
     - `pos_seat = seat + 1` (`1..4`)
     - `pos_round = min(k, 253) + 1` (1-based; see §3.3 on handling matches longer than `max_rounds`)

### 3.3 Uniformly feeding into `PrivateCrossDecoder` (minimal change, zero redundant tensors)

For any decision in deal `r` (`r = decision_round`) with `p_local` public events already seen in this deal (`0 <= p_local <= L_r`):

1. **Layout of the memory sequence `M`**:
   - Keep the summaries of at most the latest **`max_summary_rounds = config.max_rounds`** (16) completed deals (let `r_start = max(0, r - max_summary_rounds)`, `n_past = r - r_start`, total summary tokens `M_sum = n_past * K <= 64`):
     - Position `0`: `BOS` (from the current deal's `H_r[0]`, `pos_seat = 0, pos_round = 0`)
     - Positions `1 .. M_sum`: the concatenated summaries of past completed deals `[Z_{r_start}, ..., Z_{r-1}]` (`pos_seat = seat + 1`, `pos_round = k + 1`)
     - Positions `M_sum + 1 .. M_sum + L_r`: the raw encoded events of the current deal `r`, `H_r[1 .. L_r]` (`pos_seat = ev_seat + 1`, `pos_round = r + 1`)
   - **Effective prefix `eff_prefix = M_sum + p_local`**!
   - The causal visibility condition is still **`pos <= eff_prefix`** (exactly the same as the current `PrivateCrossDecoder`!):
     - At `p_local = 0` (the first decision of a new deal, e.g. tribute/return tribute or the opening lead), `eff_prefix = M_sum`, so it can see `BOS` and the summaries of all completed deals `r_start .. r-1`, and cannot see any future event of this deal!
     - Each time this deal advances by 1 play, `eff_prefix` increases by 1, unlocking `H_r[1 .. p_local]` play by play.

2. **One precise extension of `PrivateCrossDecoder` (`train/history_decoder.py`)**:
   - **Keep `pos_round` able to tell "past deal vs current deal" even beyond `max_rounds`**:
     - In Route A mode, `pos_round` stores the 1-based real deal number (`uint8`, upper limit `254`; a Guandan match never exceeds 250 deals); it is truncated to `max_rounds` only when computing `round_bucket = (my_round - (pos_round - 1)).clamp(0, max_rounds - 1) + 1`.
     - This yields an **exact discriminant with zero extra tensors**:
       ```python
       is_summary = valid_event & (pos_round <= my_round)   # if and only if round_summary_tokens > 0
       ```
       (Since `pos_round` is 1-based: a past deal `k < my_round` satisfies `pos_round = k + 1 <= my_round`; all raw events of the current deal satisfy `pos_round = my_round + 1 > my_round`; `BOS` satisfies `valid_event == False`.)
   - **A dedicated summary step-gap bucket (`SUMMARY_STEP_BUCKET`)**:
     - When `round_summary_tokens == 0`: `step_buckets = REL_STEP_BUCKETS` (39), bit-identical with the current one.
     - When `round_summary_tokens > 0`: `step_buckets = REL_STEP_BUCKETS + 1` (40); in `_compute_rel_buckets`, set `step_bucket = REL_STEP_BUCKETS` (the dedicated summary bucket No. 39) at `is_summary` positions.
     - This way every query slot and every attention head of `PrivateCrossDecoder` naturally has a query-conditioned **`rel_step[..., 39]` gate**, which can freely decide, according to the current hand, whether to "look more at the raw plays of this deal" or "look more at some player's past-deal summary", without mistaking a past-deal summary for "a raw play a few steps ago".

---

## 4. Key boundary conditions (must be handled explicitly and unit-tested)

1. **Play 0 of a new deal (`p_local == 0, r >= 1`)**:
   - At this point the end of `PublicStream` is still the last event of deal `r - 1`, and **no event with `round == r` has appeared yet**!
   - The split **must use `decision_round = inputs.round_index[i]` as well**:
     - All events with `token_round < decision_round` belong to completed deals → compressed into summaries;
     - All events with `token_round == decision_round` belong to the current deal → keep the raw stream;
     - Assert that no `token_round > decision_round` exists (otherwise raise `ValueError` immediately).
   - If a caller (e.g. an old tool) passes `inputs.round_index is None` when `round_summary_tokens > 0`, **raise an explicit error** (never silently guess the deal number from the last token, because play 0 of a new deal would be wrongly guessed as `r - 1`!). Check all `DecisionInputs` construction sites such as `eval/danlm/batched_arena.py`, `eval/batched.py`, `eval/back_return_trial.py`, to make sure they pass `round_index` (single-deal DanLM passes all 0).
2. **A very short or empty past deal (unit tests/extreme cases)**:
   - If some deal `k` in `r_start .. r-1` has exactly 0 events in the public stream (real Guandan does not do this, but synthetic tests may), `H_k` has only `[BOS]` (`lengths_k = 0`), and `RoundSummarizer` still outputs a finite `Z_k` (no NaN).
3. **One match straddling two deals (Round `r` and Round `r+1`) within one learning minibatch**:
   - The learner organizes `PrivateCrossDecoder` batches by the unique **`(match_id, round_id)` context** (see §5.1):
     - Decisions in Round `r` read only `[BOS, Z_{..r-1}, H_r]`;
     - Decisions in Round `r+1` read only `[BOS, Z_{..r}, H_{r+1}]`;
     - Strictly prevent Round `r` from seeing `Z_r` or `H_{r+1}`!
4. **A single long match (`r >= max_rounds`)**:
   - Beyond `max_rounds` (16) deals, keep only the summaries of the latest `max_rounds` completed deals (`r_start = r - max_rounds`), guaranteeing a strictly bounded summary region (`<= K * max_rounds`).

---

## 5. Training-side implementation spec (reference + learner `minibatch_loss`)

### 5.1 Reference forward and learner batching (`train/history_model.py` + `train/history_round_summary.py`)

Given one `DecisionInputs` (whether 1 decision or a whole PPO minibatch of 8 matches ~600 decisions):
1. **Collect the unique deal slices**:
   - For each `(match m, round r)` involved in this batch (an 8-match minibatch usually has only 8-14 active `(m, r)` contexts):
     - Determine the past completed deals to encode, `k ∈ [max(0, r - max_summary_rounds), r - 1]` (full length), and the current active deal `r` (which only needs to be encoded up to the maximum within-deal prefix `max_p_local` over all decisions in that `(m, r)`!).
     - If the same match straddles `r` and `r+1`, deal `r` needs to be encoded **only once** (with the full deal length `L_r`), serving both as the current deal's raw stream for the `r` context and as the summary input for the `r+1` context!
2. **Encode all needed deals in one batch**:
   - Pack all the deduplicated deals of this batch (about 40-60 short deals, mostly 70-130 long) into `[B_rounds, L_max, TOKEN_DIM]` and call `self.encode_stream(...)` **once** (optionally split into 2 `length_groups` to reduce padding from a few very short unfinished deals, but most completed deals are of uniform length).
3. **Compute all completed-deal summaries in one batch**:
   - From the output of the previous step, index out all encoding results that serve as "past deals" and call `self.round_summarizer(...)` **once** to get all `Z_{m, k}`.
   - **Keep the full autograd graph throughout**: the gradients of the PPO policy loss and the `belief` / `outcome` / `lead` / `response` auxiliary losses backpropagate end to end straight through `PrivateCrossDecoder` → `RoundSummarizer` → the past deal's `stream_encoder`!
4. **Assemble the compact context and call the existing `self.private_decoder`**:
   - For each active `(m, r)` context `c`, concatenate:
     - `memory_ctx[c] = [BOS_c, Z_{m, r_start..r-1}, H_{m, r}[1..max_p_local]]` (typical length `95-150`!)
     - `pos_seat_ctx[c]`, `pos_round_ctx[c]`
   - Remap each decision `i` to `(ctx_idx[i], eff_prefix[i] = M_sum(c) + p_local[i])`.
   - Call the existing `self.private_decoder(...)` to get `base_state`. The subsequent `trunk` → `candidate_router` → `critic` are **changed not by a single line**!

### 5.2 Handling the auxiliary head `next_head` (`train/history_ppo.py`)
- When `round_summary_tokens > 0` and `"next" in aux_heads`:
  - `next_head` computes the next-public-event loss only at the **raw encoded positions of the current deal of the active `(m, r)`**, `0 .. min(L_{m,r}, max_p_local) - 1` (aligned with the raw tokens of that deal).
  - Benefit: avoids supervising deal 0's `next_loss` 10 times over across the following 10 deals, and also cuts needless computation.
- The `belief`, `outcome`, `lead`, `response` heads are completely unchanged.

---

## 6. Sampling-side cache and snapshot batching spec (not regressing any PR #16 speedup)

### 6.1 `BatchedHistoryCache` (`train/history_inference.py`) and `PagedHistoryCache` (`train/history_paged_cache.py`)

When `actor.config.round_summary_tokens > 0`, each cache entry (key = `(env_id, match_id)`) becomes a **deal-level KV cache + a light past-summary region**:
- New fields on the entry:
  - `active_round: int = 0` (the deal number the current KV cache corresponds to)
  - `round_start_token: int = 0` (the starting global index of `active_round` in `PublicStream`)
  - `encoded_global_tokens: int = 0` (up to which global position it has been consumed)
  - `past_rounds: list[int]` and `past_summaries: Tensor` (`[n_past * K, width]`, at most 64 × 128 × 4B = **32 KB / match**; beyond `max_rounds` deals, drop the `K` vectors of the earliest deal FIFO)
  - `past_decoder_kv: Tensor | None` (when `--rollout-decoder-kv-cache` or `--rollout-snapshot-decoder-kv-cache` is on, stores the projected `[decoder_layers, 2, heads, n_past * K, depth]` of the past summaries, **projected only once when each deal ends**!)
- **Incremental update flow (`encode(..., decision_rounds=...)`)**:
  1. For each active match, check whether the `stream` contains a new event with `round > entry.active_round`, or whether the match's current `decision_round > entry.active_round`.
  2. If a deal change occurs (handled in a loop, compatible with one step crossing ≥1 deals or a cold-start recovery):
     - First append incrementally the remaining tokens belonging to `entry.active_round` into the current deal's KV cache (reusing the existing `_append` / `_merged_append`!);
     - Collect all entries that just finished a deal in this step and **call `RoundSummarizer` once in a batch** (for old-checkpoint seats use `SnapshotHeads`'s `merged_summarize`) to produce `Z_r`;
     - Concatenate `Z_r` into `entry.past_summaries` (if the decoder KV cache is on, also do one `kv_proj`/`k_norm` on these `K` new summary vectors and concatenate into `entry.past_decoder_kv`);
     - **Immediately release all KV pages held by `entry.active_round` (`KVPagePool` reclaimed into `free`)**, reset the current deal's KV cache to empty (only `BOS`), `active_round += 1`, and update `round_start_token`.
  3. For the new tokens now in `active_round`, take one existing incremental append as usual (the length is always only a single deal, `0..~120`, taking just **1-2 pages** per match, a great release of GPU memory compared with the original 10-15 pages!).
  4. Assemble the compact context batch returned to `PrivateCrossDecoder` / `_merged_decode_states`:
     - `memory_ctx`: `[BOS, past_summaries, current_round_memory[1:]]`
     - `pos_seat_ctx`, `pos_round_ctx`, `decoder_kv_ctx` (if enabled)
     - The effective prefix of each decision `eff_prefix = len(past_rounds) * K + (global_prefix - entry.round_start_token)`.

### 6.2 `SnapshotHeads` and merged snapshot inference (`train/history_snapshot_batch.py`)
- `SnapshotHeads.validate_actor` allows `round_summary_tokens > 0` (requiring all old checkpoints in the same pool to have the same architecture).
- If `round_summary_tokens > 0`, `SnapshotHeads` additionally stacks the parameters of `round_summarizer` (very small, about 0.4M parameters per checkpoint for 2 layers at width=128), and provides `merged_summarize(...)` so that `merged_encode` can summarize in one batch when old-checkpoint seats change deal.
- `_merged_decode_states` only needs to sync the one place of §3.3, the dedicated `step_bucket` for `is_summary`; `frozen_interval()` and `--rollout-snapshot-decoder-kv-cache` become compatible automatically!

### 6.3 Item-by-item list of the other parallel implementations and callers (`train/README.md` rule 7)

| Module | Handling |
|---|---|
| `train/history_round_summary.py` (new file) | `RoundSummarizer`, deal-slicing tools, compact-context assembly, reference forward and batched-summary helpers |
| `train/history_model.py` | New fields of `HistoryPolicyConfig` and `config_record`, `HistoryActor` mounting `round_summarizer`, `_decode_decision_states` routing to the Route A compact context |
| `train/history_decoder.py` | When `round_summary_tokens > 0`, `step_buckets = 40` + `is_summary = valid_event & (pos_round <= my_round)` mapped to bucket `39`; `pos_round` 1-based with upper limit `254` (clamped to `max_rounds` only inside `round_bucket`) |
| `train/history_config.py` | `HistoryPPOConfig` fields, `build_parser` flags, mutual-exclusion validation, `policy_config()` pass-through |
| `train/history_ppo.py` | In `minibatch_loss`, `next_head` acts on the raw encoded positions of the active deal under Route A; confirm `DecisionInputs.round_index` is always passed |
| `train/history_rollout.py` | `HistoryCollector` passes `decision_rounds` to the cache and uses the `eff_prefix` returned by the cache; confirm `training_batch` / `_infer_group` pass `round_index` |
| `train/history_inference.py` | `BatchedHistoryCache` supports deal-level switching + `past_summaries` + releasing old-deal KV |
| `train/history_paged_cache.py` | `PagedHistoryCache` + `merged_encode` support deal-level switching, page reclamation, and the `decoder_kv` cache of the summary region (including both the learner and snapshot decoder KV caches) |
| `train/history_snapshot_batch.py` | `SnapshotHeads` stacks `round_summarizer` weights, `merged_summarize`, `_merged_decode_states` syncs the `is_summary` bucket |
| `train/history_population.py` | The behavior-probe `DecisionInputs` already serializes `round_index`; check that multi-deal probes run the Route A reference forward correctly |
| `train/history_cuda_graphs.py` / `history_decision_graphs.py` / `history_triton_cache.py` | Explicitly reject `round_summary_tokens > 0` in `__init__` and config validation (fail closed) |
| `eval/danlm/batched_arena.py` | `DecisionInputs` explicitly passes all-0 `round_index`; `SlabHistoryCache` is naturally equivalent for single-deal deal 0 (if `round_index > 0` and `round_summary_tokens > 0` are encountered, raise an explicit error) |
| `eval/history_policy.py` / `eval/batched.py` | Check that `round_index` is passed through throughout, supporting a full 16-deal duplicate evaluation |
| `eval/botzone/numpy_actor.py` | Explicitly reject `round_summary_tokens > 0` in `validate_architecture` (the NumPy sync implementation to be added when Botzone is needed in the future) |
| `bench/round_summary_probe.py` (new file) | Post-training cross-deal probe: top-choice flip rate and TV for swapping in same-index summaries vs zeroed summaries vs true summaries, and the attention-mass share of `PrivateCrossDecoder` falling on BOS / past summaries / the current deal's raw stream |

---

## 7. Acceptance tests and gates (must all be green within the PR)

### 7.1 New `tests/test_history_round_summary.py` (CPU + CUDA parameterized)
1. **Zero effect when off by default**: with `round_summary_tokens=0`, `config_record`, parameter names, initial weights at the same seed and forward logits are bit-identical.
2. **Strict causal isolation**:
   - Changing any token after the current deal's `prefix` leaves the logits difference at `0.0` (bit-exact).
   - Changing any token of deal `r+1` leaves the logits difference of deal `r` at `0.0` (bit-exact).
   - **Play-0 boundary of a new deal**: when deal 1 has no events of its own yet (`prefix == L_0, round_index == 1`), verify that deal 0 has been summarized (not passed through raw), and that changing the events of deal 0 truly affects deal 1's logits.
3. **4-seat cyclic equivariance**: cyclically shifting the seats of all events of one deal by `(s + k) % 4` makes the `RoundSummarizer` output summaries shift cyclically in sync along the seat dimension, with error `< 1e-6`.
4. **Multi-deal full-path equivalence (across at least 4 whole deals, including play 0 after a deal change, a minibatch with one match straddling two deals, and a match reset)**:
   - Reference forward vs `BatchedHistoryCache` vs `PagedHistoryCache` (covering `page_span`, `rollout_triton_paged_attention`, `rollout_decoder_kv_cache`, `rollout_snapshot_decoder_kv_cache`, `batch_snapshot_encoder`, `batch_snapshot_policies`, and the `router4` combination).
   - Bit-identical on CPU; on CUDA, following the repo convention (`test_history_paged_cache.py`), use `float_atol=2e-6` with the `strict_fp32` fixture.
5. **Proof of paged-memory reclamation**: run a full 6-deal match, and assert that `KVPagePool.used_pages` always stays at the single-deal scale (not growing linearly with the number of deals), and that after a deal change the old deal's pages are truly released and reused.
6. **End-to-end gradient flow**: backpropagate a scalar loss taken only at deal 2, and assert that all parameters of `round_summarizer`, and the public-event embeddings of deal 0 and deal 1, have finite nonzero gradients.
7. **One training step + checkpoint resume + rejection boundaries**:
   - `HistoryTrainer` runs 2 full updates (including `router4` + `aux_heads=next,belief,outcome,lead` + `tf32`), saves and resumes;
   - trying `--resume-set` to change `round_summary_tokens` is rejected;
   - `eval/botzone/numpy_actor.validate_architecture`, `history_cuda_graphs`, `history_decision_graphs`, `history_triton_cache` all explicitly reject `round_summary_tokens > 0`;
   - the DanLM single-deal deal-0 evaluation path (`SlabHistoryCache`) agrees with the reference forward.
8. **Probe smoke test**: `bench/round_summary_probe.py` runs through on a small CPU model and outputs valid JSON.

### 7.2 Modal 2× L40S measured gates after the PR merges (run by the main agent)
1. Run the full CUDA cases of `tests/test_history_round_summary.py` on L40S (0 failures).
2. Run `bench/history_steady_breakdown.py --fresh --tf32` to verify that the `private_decoder` + `stream_encoder` time drops greatly at long-history steady state.
3. On the same 2× L40S machine, run a 45-full-update comparison (`router4 + Route A + --rollout-snapshot-decoder-kv-cache + --tf32` against today's `pr16_snapkv_tf32` baseline of `8.515s`), and once the full-step time, peak GPU memory and 0 non-finite values are verified, 23810 can be formally stopped and the new main line started from scratch.
