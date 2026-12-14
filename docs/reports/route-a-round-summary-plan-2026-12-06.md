**中文** | [English](route-a-round-summary-plan-2026-12-06.en.md)

# 计划（定稿）：路线 A — 本局完整原流 + 过往局按座位高维摘要（2026-12-06）

> **标签**：〔计划·未执行〕 · **状态**：架构与工程设计定稿，供实现与审阅；不含实测强度或训练收益。
> **基线代码**：`main` @ `7da728d`（含 PR #16 全部提速：`--tf32`、`--rollout-snapshot-decoder-kv-cache`、`SnapshotHeads.frozen_interval`）。
> **研究边界**：完全遵守 [DESIGN.md](../DESIGN.md) 与 `AGENTS.md`——纯本血统自博弈、不引入外部先验、公开历史与摘要绝不含任何私有信息、**不改 `cpp/` 规则引擎（engine digest 保持不变）**、不改 `TOKEN_SCHEMA_VERSION`。

---

## 1. 为什么做路线 A（给牌主看的一页摘要）

今天（2026-12-06）我们在作业 23810 的真实存档 `u2108` 上补齐了**长历史稳态拆解**（`mean_prefix ≈ 617`）：打开 `--tf32` 后，双 L40S 整步已压到 **8.52 秒**（[速度专题](../topics/speed.md)），但学习前反向里仍有 **44.9%** 的算力花在重读跨局原始流水账上：

| 子模块（`u2108` 长历史稳态，开 `--tf32`） | 前向 + 反向耗时 | 占比 |
|---|---:|---:|
| `candidate_router`（4 轮军师） | 117.4 ms | 47.8% |
| **`private_decoder`（按手牌读历史）** | **78.3 ms** | **31.9%** |
| **`stream_encoder`（读公共历史）** | **31.9 ms** | **13.0%** |
| `critic` + `action_tower` | 5.6 ms | 2.3% |

同时，从建模能力看：让 3 层交叉注意力每次决策都去 600～900 手横跨前 6～10 局的原始出牌流里“大海捞针”地归纳对手打法，既慢又难学。

**路线 A 的核心做法**非常简单直接：
- **本局牌（Current Round）**：保留 **100% 完整的原始公开出牌序列**（约 70～130 手），一字不丢，保证记牌、算牌和本局连贯推理零损失。
- **过往局（Completed Past Rounds `0 .. r-1`）**：每打完一局，立刻由一个**座位等变（seat-equivariant）的 `RoundSummarizer`** 把该局全部公开出牌提炼成 **4 个高维座位摘要向量**（每家 1 个，宽度 `width = 128`，可选每家 2 个共 8 个）。之后原始过往局的 KV 缓存立刻释放，只保留极轻量的摘要向量。
- **进入 `PrivateCrossDecoder` 的历史长度**：从原来的 **600～900** 直接降到 **`1 + 4·r + L_r ≈ 90～160`**（即使打到第 16 局收官也最多约 160）。

**预期收益（推断，待实现后在 Modal 2× L40S 实测）**：
1. **更利于跨局读人**：每个过往局被明确提炼成“上家 / 搭档 / 下家 / 自己那一局怎么打”的高维表征，直接对齐 `PrivateCrossDecoder` 已有的相对座位与相对局差偏置，更易读出激进/保守/爱拆炸/保队友等打法。
2. **速度与显存双降**：`private_decoder` 序列缩短约 5～6 倍、`stream_encoder` 单次注意力长度缩短约 6 倍、采样分页缓存与旧存档显存大降；叠加 PR #16（8.52 秒），双 L40S 整步有望进一步压到 **6 秒量级**，无需手写复杂的长序列 `private_decoder` 反向 Triton 内核。
3. **无痛兼容现有单局评测**：DanLM 4,000 副复式评测全为第 0 局（`round_index == 0`），无过往局摘要，与单局完整历史模型完全同构。
4. **需要从头训练**：属于历史表征的结构性升级，不迁移旧权重，作为新血统配合 4 轮军师 + PR #16 提速包从头训练。

---

## 2. 配置契约与兼容性（`HistoryPolicyConfig` / `HistoryPPOConfig`）

严格遵守 [train/README.md](../../train/README.md) 的三条契约（默认关闭、旧存档加载零变化、不改旧 seed 的模块构造与初始化顺序）：

### 2.1 新增配置字段

| 字段（`HistoryPolicyConfig` & `HistoryPPOConfig`） | CLI 参数 | 默认值 | 说明 |
|---|---|---:|---|
| `round_summary_tokens` | `--round-summary-tokens` | `0` | `0` = 关闭（现行全历史）；开启时必须为 4 的正倍数（如 `4` = 每家 1 槽，`8` = 每家 2 槽）。主推配方 **`4`**。 |
| `round_summary_layers` | `--round-summary-layers` | `2` | `RoundSummarizer` 内部 Pre-LN 层数（仅 `round_summary_tokens > 0` 时生效，须 `>= 1`）。 |

### 2.2 校验与存储规则
- `config_record(config)`（`train/history_model.py`）：当 `round_summary_tokens == 0` 时，**省略** `round_summary_tokens` 与 `round_summary_layers`，旧存档结构记录保持逐字不变。
- `HistoryActor.__init__`：仅当 `round_summary_tokens > 0` 时才构造 `self.round_summarizer`（并放到 `fork_rng` 独立种子流或模块尾部，确保关闭时既有配置初始权重逐位不变）；`PrivateCrossDecoder` 的 `rel_step` 桶数仅在 `round_summary_tokens > 0` 时从 `39` 扩到 `40`（见 §3.3）。
- **校验（`HistoryPolicyConfig.__post_init__` 与 `HistoryPPOConfig.__post_init__`）**：
  - `round_summary_tokens < 0` 或（`round_summary_tokens > 0` 且 `round_summary_tokens % 4 != 0`）→ `ValueError`。
  - `round_summary_tokens > 0` 时要求：
    - `private_decoder_layers >= 1`（路线 A 接入 `PrivateCrossDecoder`，不支持已废弃的单层 reader）；
    - `window == 0`；
    - `round_summary_layers >= 1`；
    - 与 `--rollout-private-graphs`、`--rollout-decision-graphs`、`--rollout-triton-cache` 互斥（直接报错拒绝）。
- **不进入 `RESUME_OVERRIDES`**：结构参数不可在续训中途开关；旧存档缺省加载为 `0`。
- **绝不修改 `cpp/` 与 `TOKEN_SCHEMA_VERSION`**：`PublicStream` 继续按原样保存整场原始公开事件（`tokens`, `rounds`, `phases`），不引入任何私有信息。

---

## 3. 架构与数学规格（新建 `train/history_round_summary.py`）

记 `K = round_summary_tokens`，每席槽位数 `S_p = K // 4`（主推 `K = 4, S_p = 1`），`width = config.width`（128），`heads = config.heads`（8），`depth = width // heads`（16）。

### 3.1 局内因果编码（Per-Round Causal Encoding）

对任意一局 `k` 的公开事件切片 `E_k = (tokens_k, rounds_k, phases_k)`（长度 `L_k >= 0`）：
- 直接复用现有的 **`HistoryActor.encode_stream(tokens_k, rounds_k, phases_k, lengths_k)`**！
- 输出 `H_k` 形状 `[L_k + 1, width]`：位置 `0` 为 `BOS`，位置 `1 .. L_k` 为该局的因果编码输出。
- **关键性质**：
  1. 正弦位置编码 `sinusoidal(L_k + 1, width)` **每局从 0 重新起算**（表达局内步序），而 `round_embedding(k)` 与 `phase_embedding(phase)` 仍照常加入（让编码器知道当前是第几局与打牌/贡牌阶段）。
  2. 局内严格因果：`H_k[t]` 仅依赖本局前 `t` 手公开出牌，不泄露本局后续出牌。
  3. 第 0 局（`r = 0`）时，编码结果与现行 `encode_stream` **数学完全等价**。

### 3.2 座位等变的 `RoundSummarizer`（压缩已完成局 `k`）

输入为已完成局 `k` 的编码结果 `H_k`（`[B_r, 1 + L_max, width]`，含位置 0 的 `BOS`）、局内事件长度 `lengths_k`（`[B_r]`）、每位置 1-based 座位 `pos_seat_k`（`[B_r, 1 + L_max]`，`0` 为 BOS/padding，`1..4` 为座位 0..3）以及该局编号 `round_ids`（`[B_r]`，0-based）。

1. **初始查询 `Q^{(0)} ∈ R^{B_r × K × width}`**（索引顺序 `q = seat * S_p + slot`，`seat ∈ {0,1,2,3}`, `slot ∈ {0..S_p-1}`）：
   - `Q^{(0)}[:, seat, slot] = slot_embed[slot] + round_embed(round_ids.clamp(0, max_rounds - 1))`
   - **刻意不加绝对座位嵌入**！座位区分完全由下面的相对座位注意力偏置给出，从而保证严格**4 席循环等变性**（将所有事件的座位编号整体循环移位 `+1 mod 4`，输出摘要 `Z_k` 恰好循环移位 1 个席位，最大化样本共享、杜绝席位过拟合）。
   - `slot_embed` 形状 `[S_p, width]`（`S_p = 1` 时即 1 个共享基准查询向量，正态小初始化 `std = 0.02`）；`round_embed` 形状 `[max_rounds, width]`。

2. **每层 `RoundSummaryLayer`（共 `round_summary_layers` 层，默认 2 层，Pre-LN，激活与 `HistoryActor` 共享 `negative_slope`）**：
   - **子层 1：跨局内公开流的交叉注意力（带 QK-norm + 相对座位偏置 + 局内阶段偏置）**
     - `q_normed = LN_q(Q)` → 线性投影 `q_proj` → reshape `[B_r, K, heads, depth]` → **逐头 `LayerNorm(depth)`（Q-norm）**。
     - `kv_src = LN_kv(H_k)` → 线性投影 `kv_proj` → `k, v` → **逐头 `LayerNorm(depth)`（K-norm）**（防止历史上出现过的注意力卡死）。
     - 加性注意力偏置 `bias ∈ R^{B_r × heads × K × (1 + L_max)}`：
       - **相对座位偏置** `rel_seat_bias[heads, 5]`：`0` = BOS/padding，`1..4` = `((pos_seat_k - 1 - q_seat) % 4) + 1`（`1` = 本席、`2` = 下家、`3` = 搭档、`4` = 上家）。
       - **局内相对进度偏置** `rel_prog_bias[heads, 5]`：`0` = BOS/padding，`1..4` = 将有效事件位置 `1..L_k` 按 `floor(4 * (pos - 1) / max(L_k, 1)) + 1` 分为 4 段（开局 / 中盘 / 后盘 / 收尾），让摘要器清晰区分开局试探与残局走完/炸弹。
       - 屏蔽 padding：`pos > lengths_k` 置为 `-inf`；位置 `0`（BOS）永远可见，避免空局（`L_k == 0` 的极端测试）出现 NaN。
     - 调用 `private_sdpa(q, k, v, attn_mask=bias)`（走项目统一的 L40S 稳定反向路径！）→ `out_proj` → 残差加回 `Q`。
   - **子层 2：局内 `K` 个座位摘要之间的跨席自注意力（`K = 4` 或 `8`，耗时微秒级）**
     - Pre-LN + QK-norm 多头自注意力，带相对座位偏置 `self_seat_bias[heads, 4]`（`((other_seat - q_seat) % 4)`），若 `S_p > 1` 另加 `self_slot_bias[heads, S_p, S_p]`。
     - 作用：让 4 家的摘要在落定前互相参照（谁拿头游、谁压制谁、搭档是否接风）。
     - 残差加回 `Q`。
   - **子层 3：Pre-LN FFN**
     - `LN` → `Linear(width, 4 * width)` → `activate(..., negative_slope)` → `Linear(4 * width, width)` → 残差加回 `Q`。

3. **输出与元数据标注**：
   - 经最终 `self.output_norm = nn.LayerNorm(width)` + 加上可学习的 `summary_kind_bias`（`[width]`）后输出 **`Z_k ∈ R^{B_r × K × width}`**。
   - 每个摘要 token `q = seat * S_p + slot` 的元数据标注与 `PrivateCrossDecoder` **完全统一**：
     - `pos_seat = seat + 1`（`1..4`）
     - `pos_round = min(k, 253) + 1`（1-based，见 §3.3 关于 `max_rounds` 以上长比赛的处理）

### 3.3 统一送入 `PrivateCrossDecoder`（改动极小、零冗余张量）

对任意处于第 `r` 局（`r = decision_round`）、本局内已见公开事件数 `p_local`（`0 <= p_local <= L_r`）的决策：

1. **记忆序列 `M` 的布局**：
   - 保留最近最多 **`max_summary_rounds = config.max_rounds`**（16）个已完成局的摘要（令 `r_start = max(0, r - max_summary_rounds)`，`n_past = r - r_start`，摘要总 token 数 `M_sum = n_past * K <= 64`）：
     - 位置 `0`：`BOS`（来自当前局 `H_r[0]`，`pos_seat = 0, pos_round = 0`）
     - 位置 `1 .. M_sum`：拼接过往已完成局的摘要 `[Z_{r_start}, ..., Z_{r-1}]`（`pos_seat = seat + 1`, `pos_round = k + 1`）
     - 位置 `M_sum + 1 .. M_sum + L_r`：当前局 `r` 的原始编码事件 `H_r[1 .. L_r]`（`pos_seat = ev_seat + 1`, `pos_round = r + 1`）
   - **有效前缀 `eff_prefix = M_sum + p_local`**！
   - 因果可见条件仍是 **`pos <= eff_prefix`**（与现行 `PrivateCrossDecoder` 完全一致！）：
     - `p_local = 0`（新局第一手决策，例如进还贡或首领出）时，`eff_prefix = M_sum`，能看到 `BOS` 和所有已完成局 `r_start .. r-1` 的摘要，看不到任何本局未来事件！
     - 本局每推进 1 手，`eff_prefix` 加 1，逐手解锁 `H_r[1 .. p_local]`。

2. **`PrivateCrossDecoder` 的 1 处精准扩展（`train/history_decoder.py`）**：
   - **保持 `pos_round` 在超过 `max_rounds` 时仍可区分“过往局 vs 当前局”**：
     - 在路线 A 模式下，`pos_round` 存 1-based 真实局号（`uint8`，上限 `254`，一局掼蛋比赛远不会超 250 局）；仅在算 `round_bucket = (my_round - (pos_round - 1)).clamp(0, max_rounds - 1) + 1` 时截断到 `max_rounds`。
     - 由此得到**零额外张量的精确判别式**：
       ```python
       is_summary = valid_event & (pos_round <= my_round)   # 当且仅当 round_summary_tokens > 0
       ```
       （因 `pos_round` 为 1-based：过往局 `k < my_round` 满足 `pos_round = k + 1 <= my_round`；当前局所有原始事件满足 `pos_round = my_round + 1 > my_round`；`BOS` 满足 `valid_event == False`。）
   - **专用摘要步差桶（`SUMMARY_STEP_BUCKET`）**：
     - 当 `round_summary_tokens == 0`：`step_buckets = REL_STEP_BUCKETS`（39），与现行完全逐位一致。
     - 当 `round_summary_tokens > 0`：`step_buckets = REL_STEP_BUCKETS + 1`（40），在 `_compute_rel_buckets` 中对 `is_summary` 位置令 `step_bucket = REL_STEP_BUCKETS`（第 39 号专用摘要桶）。
     - 这样 `PrivateCrossDecoder` 的每个 query-slot 和每个注意力头都天然拥有查询条件化的 **`rel_step[..., 39]` 门控**，可以按当前手牌自由决定“多看本局原始出牌”还是“多看某家过往局摘要”，不会把过往局摘要错当成“几步前的原始出牌”。

---

## 4. 关键边界条件（必须显式处理与单测）

1. **新局第 0 手（`p_local == 0, r >= 1`）**：
   - 此时 `PublicStream` 末尾仍是第 `r - 1` 局的最后一条事件，**尚未出现任何 `round == r` 的事件**！
   - 切分依据**必须同时使用 `decision_round = inputs.round_index[i]`**：
     - 所有 `token_round < decision_round` 的事件属于已完成局 → 压缩为摘要；
     - 所有 `token_round == decision_round` 的事件属于当前局 → 保留原始流；
     - 断言不存在 `token_round > decision_round`（否则立即抛 `ValueError`）。
   - 若调用者（如旧工具）在 `round_summary_tokens > 0` 时传了 `inputs.round_index is None`，**显式报错**（绝不静默从最后一个 token 猜局号，因为新局第 0 手会猜错成 `r - 1`！）。检查 `eval/danlm/batched_arena.py`、`eval/batched.py`、`eval/back_return_trial.py` 等所有 `DecisionInputs` 构造点，确保都传入了 `round_index`（单局 DanLM 传全 0）。
2. **一局极短或空过往局（单测/极端情况）**：
   - 如果 `r_start .. r-1` 中某局 `k` 在公开流里恰好 0 条事件（真实掼蛋不会发生，但合成测试可能出现），`H_k` 只有 `[BOS]`（`lengths_k = 0`），`RoundSummarizer` 仍输出有限的 `Z_k`（不产生 NaN）。
3. **同一场比赛在一个学习小批里横跨两局（Round `r` 和 Round `r+1`）**：
   - 学习端按唯一的 **`(match_id, round_id)` 上下文** 组织 `PrivateCrossDecoder` 批次（见 §5.1）：
     - Round `r` 的决策只读 `[BOS, Z_{..r-1}, H_r]`；
     - Round `r+1` 的决策只读 `[BOS, Z_{..r}, H_{r+1}]`；
     - 严格防止 Round `r` 看到 `Z_r` 或 `H_{r+1}`！
4. **单局长比赛（`r >= max_rounds`）**：
   - 超过 `max_rounds`（16）局时，仅保留最近 `max_rounds` 个已完成局的摘要（`r_start = r - max_rounds`），保证摘要区长度严格有界（`<= K * max_rounds`）。

---

## 5. 训练端实现规格（Reference + Learner `minibatch_loss`）

### 5.1 参考前向与学习端合批（`train/history_model.py` + `train/history_round_summary.py`）

给定一个 `DecisionInputs`（无论 1 条决策还是整个 PPO 小批 8 场比赛 ~600 条决策）：
1. **收集唯一局切片**：
   - 对本批涉及的每个 `(match m, round r)`（一个 8 场小批里通常只有 8～14 个活跃 `(m, r)` 上下文）：
     - 确定需要编码的过往已完成局 `k ∈ [max(0, r - max_summary_rounds), r - 1]`（全长）以及当前活跃局 `r`（只需编码到该 `(m, r)` 中所有决策的最大局内前缀 `max_p_local`！）。
     - 若同一场比赛跨 `r` 与 `r+1`，局 `r` 只需编码 **一次**（长度取 `L_r` 完整局长），既作为 `r` 上下文的当前局原始流，又作为 `r+1` 上下文的摘要输入！
2. **一次合批编码所有需要的局**：
   - 把本批全部去重后的局（约 40～60 个短局，长度多在 70～130）打包为 `[B_rounds, L_max, TOKEN_DIM]`，调用 **一次** `self.encode_stream(...)`（可选按 `length_groups` 分 2 组减少少量极短未完局的 padding，但大部分已完成局长度均匀）。
3. **一次合批计算所有已完成局的摘要**：
   - 从上一步输出中索引出所有作为“过往局”的编码结果，调用 **一次** `self.round_summarizer(...)` 得到全部 `Z_{m, k}`。
   - **全程保留完整 autograd 计算图**：PPO 策略损失以及 `belief` / `outcome` / `lead` / `response` 辅助损失的梯度直接端到端反向传播穿过 `PrivateCrossDecoder` → `RoundSummarizer` → 过往局 `stream_encoder`！
4. **组装紧凑上下文并调用现有 `self.private_decoder`**：
   - 对每个活跃 `(m, r)` 上下文 `c`，拼接：
     - `memory_ctx[c] = [BOS_c, Z_{m, r_start..r-1}, H_{m, r}[1..max_p_local]]`（典型长度 `95～150`！）
     - `pos_seat_ctx[c]`、`pos_round_ctx[c]`
   - 将每条决策 `i` 重映射到 `(ctx_idx[i], eff_prefix[i] = M_sum(c) + p_local[i])`。
   - 调用现有 `self.private_decoder(...)` 得到 `base_state`。后续 `trunk` → `candidate_router` → `critic` **一行不改**！

### 5.2 辅助头 `next_head` 的处理（`train/history_ppo.py`）
- 当 `round_summary_tokens > 0` 且 `"next" in aux_heads` 时：
  - `next_head` 仅在**活跃 `(m, r)` 的当前局原始编码位置** `0 .. min(L_{m,r}, max_p_local) - 1` 上计算下一个公开事件损失（对齐该局的原始 token）。
  - 好处：避免在后面 10 局里把第 0 局的 `next_loss` 重复监督 10 遍，同时减少无谓计算。
- `belief`、`outcome`、`lead`、`response` 头完全不变。

---

## 6. 采样端缓存与快照合批规格（不退化 PR #16 全部提速）

### 6.1 `BatchedHistoryCache`（`train/history_inference.py`）与 `PagedHistoryCache`（`train/history_paged_cache.py`）

当 `actor.config.round_summary_tokens > 0` 时，每个缓存条目（key = `(env_id, match_id)`）改为**局级 KV 缓存 + 轻量过往摘要区**：
- 条目新增字段：
  - `active_round: int = 0`（当前 KV 缓存对应的局号）
  - `round_start_token: int = 0`（`active_round` 在 `PublicStream` 中的起始全局下标）
  - `encoded_global_tokens: int = 0`（已消化到全局哪个位置）
  - `past_rounds: list[int]` 与 `past_summaries: Tensor`（`[n_past * K, width]`，最多 64 × 128 × 4B = **32 KB / 场**；超过 `max_rounds` 局时按 FIFO 丢弃最早一局的 `K` 个向量）
  - `past_decoder_kv: Tensor | None`（当 `--rollout-decoder-kv-cache` 或 `--rollout-snapshot-decoder-kv-cache` 开启时，保存过往摘要投影好的 `[decoder_layers, 2, heads, n_past * K, depth]`，**每局结束时只投影一次**！）
- **增量更新流程（`encode(..., decision_rounds=...)`）**：
  1. 对每个活跃 match，检查 `stream` 中是否出现 `round > entry.active_round` 的新事件，或该 match 当前的 `decision_round > entry.active_round`。
  2. 若发生换局（循环处理，兼容单步跨越 ≥1 局或冷启动恢复）：
     - 先把属于 `entry.active_round` 的剩余 token 增量追加进当前局 KV 缓存（复用现有 `_append` / `_merged_append`！）；
     - 收集所有本步刚结束一局的条目，**合批调用一次 `RoundSummarizer`**（旧存档座位用 `SnapshotHeads` 的 `merged_summarize`）产出 `Z_r`；
     - 将 `Z_r` 拼入 `entry.past_summaries`（若开启解码器 KV 缓存，同时对这 `K` 个新摘要向量做一次 `kv_proj`/`k_norm` 拼入 `entry.past_decoder_kv`）；
     - **立刻释放 `entry.active_round` 占用的全部 KV 页（`KVPagePool` 回收至 `free`）**，将当前局 KV 缓存重置为空（仅 `BOS`），`active_round += 1`，更新 `round_start_token`。
  3. 对现在处于 `active_round` 的新增 token，照常走一次现有增量追加（长度永远只有单局 `0..~120`，每场仅占 **1～2 页**，相比原来的 10～15 页大幅释放显存！）。
  4. 拼装返回给 `PrivateCrossDecoder` / `_merged_decode_states` 的紧凑上下文批次：
     - `memory_ctx`：`[BOS, past_summaries, current_round_memory[1:]]`
     - `pos_seat_ctx`、`pos_round_ctx`、`decoder_kv_ctx`（若启用）
     - 每条决策的有效前缀 `eff_prefix = len(past_rounds) * K + (global_prefix - entry.round_start_token)`。

### 6.2 `SnapshotHeads` 与合并快照推理（`train/history_snapshot_batch.py`）
- `SnapshotHeads.validate_actor` 允许 `round_summary_tokens > 0`（要求同池内所有旧存档架构一致）。
- 若 `round_summary_tokens > 0`，`SnapshotHeads` 额外堆叠 `round_summarizer` 的参数（体积很小，2 层 width=128 约 0.4M 参数/存档），并提供 `merged_summarize(...)` 供 `merged_encode` 在旧存档座位换局时一次合批摘要。
- `_merged_decode_states` 只需同步 §3.3 的 1 处 `is_summary` 专用 `step_bucket` 逻辑；`frozen_interval()` 与 `--rollout-snapshot-decoder-kv-cache` 自动兼容生效！

### 6.3 其余并行实现与调用方逐项清单（`train/README.md` 规则 7）

| 模块 | 处理方式 |
|---|---|
| `train/history_round_summary.py`（新文件） | `RoundSummarizer`、局切片工具、紧凑上下文组装、参考前向与合批摘要 helper |
| `train/history_model.py` | `HistoryPolicyConfig` 新字段与 `config_record`、`HistoryActor` 挂载 `round_summarizer`、`_decode_decision_states` 路由到路线 A 紧凑上下文 |
| `train/history_decoder.py` | `round_summary_tokens > 0` 时 `step_buckets = 40` + `is_summary = valid_event & (pos_round <= my_round)` 映射至桶 `39`；`pos_round` 1-based 上限 `254`（仅在 `round_bucket` 内 clamp 到 `max_rounds`） |
| `train/history_config.py` | `HistoryPPOConfig` 字段、`build_parser` 参数、互斥校验、`policy_config()` 传递 |
| `train/history_ppo.py` | `minibatch_loss` 中 `next_head` 在路线 A 下作用于活跃局原始编码位置；确认 `DecisionInputs.round_index` 始终传入 |
| `train/history_rollout.py` | `HistoryCollector` 传入 `decision_rounds` 给缓存，使用缓存返回的 `eff_prefix`；确认 `training_batch` / `_infer_group` 传 `round_index` |
| `train/history_inference.py` | `BatchedHistoryCache` 支持局级切换 + `past_summaries` + 释放旧局 KV |
| `train/history_paged_cache.py` | `PagedHistoryCache` + `merged_encode` 支持局级切换、页回收、摘要区 `decoder_kv` 缓存（含 learner 与 snapshot 两套解码器 KV 缓存） |
| `train/history_snapshot_batch.py` | `SnapshotHeads` 堆叠 `round_summarizer` 权重、`merged_summarize`、`_merged_decode_states` 同步 `is_summary` 桶 |
| `train/history_population.py` | 行为探针 `DecisionInputs` 已序列化 `round_index`；核对多局探针走路线 A 参考前向无误 |
| `train/history_cuda_graphs.py` / `history_decision_graphs.py` / `history_triton_cache.py` | 在 `__init__` 与配置校验中显式拒绝 `round_summary_tokens > 0`（fail closed） |
| `eval/danlm/batched_arena.py` | `DecisionInputs` 显式传全 0 `round_index`；`SlabHistoryCache` 对单局第 0 局天然等价（若遇到 `round_index > 0` 且 `round_summary_tokens > 0` 则显式报错） |
| `eval/history_policy.py` / `eval/batched.py` | 核对 `round_index` 全程透传，支持完整 16 局复式对战评测 |
| `eval/botzone/numpy_actor.py` | 在 `validate_architecture` 中显式拒绝 `round_summary_tokens > 0`（待未来上 Botzone 时再补 NumPy 同步实现） |
| `bench/round_summary_probe.py`（新文件） | 训练后跨局探针：等局号换摘要 vs 置零摘要 vs 真实摘要的首选翻转率与 TV，以及 `PrivateCrossDecoder` 落在 BOS / 过往摘要 / 本局原流的注意力质量占比 |

---

## 7. 验收测试与门禁（必须在 PR 内全绿）

### 7.1 新增 `tests/test_history_round_summary.py`（CPU + CUDA 参数化）
1. **默认关闭零影响**：`round_summary_tokens=0` 时 `config_record`、参数名、同 seed 初始权重、前向 logits 逐位不变。
2. **严格因果隔离**：
   - 改动当前局 `prefix` 之后的任何 token，logits 差为 `0.0`（逐位）。
   - 改动第 `r+1` 局的任何 token，第 `r` 局 logits 差为 `0.0`（逐位）。
   - **新局第 0 手边界**：第 1 局尚无任何本局事件（`prefix == L_0, round_index == 1`）时，验证第 0 局已被摘要（而非原样直通），且改动第 0 局事件确实影响第 1 局 logits。
3. **4 席循环等变性**：对单局全部事件座位做 `(s + k) % 4` 循环移位，`RoundSummarizer` 输出摘要沿席位维同步循环移位，误差 `< 1e-6`。
4. **多局全路径等价（跨至少 4 整局，含换局第 0 手、同场跨两局小批、match 重置）**：
   - 参考前向 vs `BatchedHistoryCache` vs `PagedHistoryCache`（覆盖 `page_span`、`rollout_triton_paged_attention`、`rollout_decoder_kv_cache`、`rollout_snapshot_decoder_kv_cache`、`batch_snapshot_encoder`、`batch_snapshot_policies`、以及 `router4` 组合）。
   - CPU 逐位一致；CUDA 按仓库惯例（`test_history_paged_cache.py`）使用 `float_atol=2e-6` 并加上 `strict_fp32` fixture。
5. **分页显存回收证明**：跑满 6 局完整对局，断言 `KVPagePool.used_pages` 始终保持在单局量级（不随局数线性增长），换局后旧局页面确实释放复用。
6. **端到端梯度打通**：仅在第 2 局取标量损失反传，断言 `round_summarizer` 全部参数、以及第 0 局与第 1 局公开事件嵌入均有有限非零梯度。
7. **训练一步 + 存档续训 + 拒绝边界**：
   - `HistoryTrainer` 跑 2 次完整更新（含 `router4` + `aux_heads=next,belief,outcome,lead` + `tf32`），保存并续训；
   - 尝试 `--resume-set` 修改 `round_summary_tokens` 被拒绝；
   - `eval/botzone/numpy_actor.validate_architecture`、`history_cuda_graphs`、`history_decision_graphs`、`history_triton_cache` 均显式拒绝 `round_summary_tokens > 0`；
   - DanLM 单局第 0 局评估路径（`SlabHistoryCache`）与参考前向一致。
8. **探针冒烟测试**：`bench/round_summary_probe.py` 在 CPU 小模型上跑通并输出合法 JSON。

### 7.2 PR 合并后的 Modal 2× L40S 实测门禁（由主代理执行）
1. 在 L40S 上跑 `tests/test_history_round_summary.py` 全套 CUDA 用例（0 失败）。
2. 跑 `bench/history_steady_breakdown.py --fresh --tf32` 核实长历史稳态下 `private_decoder` + `stream_encoder` 耗时大降。
3. 同机 2× L40S 跑 45 次完整更新对照（`router4 + Route A + --rollout-snapshot-decoder-kv-cache + --tf32` 对比今日 `8.515s` 的 `pr16_snapkv_tf32` 基线），核实整步耗时、峰值显存与 0 非有限值后，即可正式停掉 23810 从头开跑新主线。
