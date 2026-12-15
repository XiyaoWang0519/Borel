**中文** | [English](rank-field-frontend-plan-2026-12-06.en.md)

# 计划（v2 定稿，对齐 B 档 Scale-up）：面向掼蛋的 15 点数结构化前端 + 候选直读点数抽屉（2026-12-06）

> **状态：`〔现行〕`（已于 2026-12-07 以一步到位 B+ 方案合入 `main` 提交 `cf3b254`，并通过 Modal 2× L40S 终审验收后在集群作业 23881 开训，见 [B+ 启动记录](bplus-run-2026-12-07.md)）。**
>
> **实现补充（2026-12-07）**：按 Claude/GPT 二轮双审意见，`cand_rank_norm` 输出后显式乘 `has_cards` 确保 `Pass` 贡献严格为 0；开启直读但缺少点数抽屉时直接报错；学习端每次从活参数 `B_power_rel` 现算双序偏置以保留梯度；最终实测参数量 Actor 33,068,451 + Critic 10,195,969 = 43,264,420（前端 5,056,832 + 直读 75,264）。牌主最终拍板不拆两步、直接合体上集群无上限长跑。
>
> 本文件是面向下一代架构升级的工程与实验定稿规格，**不是**实验结果，也**不构成**启动长训、停止在跑作业或租用算力的授权。所有新开关默认关闭，不修改 `cpp/` 规则引擎。
>
> **v1 → v2 修订摘要（2026-12-06 / 2026-12-07）**：
> 1. **按牌主拍板采纳 Claude 完整结构建议**：(a) 取消 4 槽池化，16 个抽屉直接拼平过 `Linear(16×D → state_width)` 避免信息瓶颈；(b) **加上“候选直读点数抽屉”**（每个候选按所出各点数张数比例，从最多 5 个涉及点数抽屉直接取数汇入 `CandidateBoardRouter` 的 `cand_0`，使点数推理直通选牌打分）；(c) 显式派生 **27 位逢人配标记**（红桃槽 × `is_round_level`）并为**大小王设独立小投影**；(d) 顺子序偏置改为每层静态可学 `[H, 16, 16]` 表，去掉 `K-A-2` 假环绕；(e) 不做 8 槽交叉注意力初始化、不做历史回注、不动 Critic、不给 `DecisionInputs` 加新字段。
> 2. **修正实测现状与对齐 B 档 Scale-up 基线**：23810 / 23854 已于 12 月 6 日 17:42 停在 `u7123`；17:43 起集群运行的是 **23860**（A 档：路线 A + 4 轮军师 + 不遮挡，Modal 测速 8.25～8.88 秒）；同时 **B 档（4,213 万总参数 = Actor 3,193 万 + Critic 1,020 万，提交 `baed63f`）** 已在 Modal 2× L40S 通过 154 项 CUDA 单测与 75 步满陪练压测（24 陪练显存峰值 **31.1～31.4 GiB**，稳态单步 **10.12 秒 `[10.00, 10.25]`**，集群折算 12.5～13.1 秒）。本方案原生适配 A 档（`state_width=512, router_width=256`）与 **B 档（`state_width=1024, router_width=384`）**，B 档下替换原有 `1849→1024×3`（399 万参数）MLP 前端后净参数增幅极小、且有 ~13 GiB 显存余量。
> 3. **修正口径与验收门槛（吸收 Claude & GPT 共识）**：删除未实测的“+3%～8% / 拿到 80% 收益”措辞，改为给出精确乘加量并以 45 步同机双卡实测秒数为准；通过线收紧为 **1.5 亿、3 亿、6 亿三个里程碑方向一致 + 终点 4,000 副直接对打 95% 区间整体在 0 以上（同显卡时间口径）**；明确对照与实验臂的算力来源需牌主批准；删去空测的“改暗牌不变”，改为“拆解仅读 `obs`/`cand` 且 1,849 维逐位可还原”。

---

## 1. 背景与已对齐的基线现状（截至 2026-12-07 00:47 多伦多时间）

| 基线档位 | 状态 | Actor / Critic 结构 | 总参数 | Modal 2× L40S 实测（TF32 + 路线 A + `ipc`） |
|---|---|---|---:|---|
| **A 档（作业 23860）** | 集群在跑（12 月 6 日 17:43 起，预计 12 月 7 日 21:00 到 6 亿决策） | `private 512×3`、`trunk 1024`、`action 128`、`router 256×4`、`critic 1024×3`、`stream 128×4` + 路线 A | 1,826 万（1,409 万 + 417 万） | 8.25～8.88 秒/步 |
| **B 档（提交 `baed63f`）** | 已过 154 项 CUDA 单测与 75 步满陪练压测，待牌主定时间接棒集群 | `private 1024×3`（399 万）、`trunk 2048`、`action 256`、`router 384×4`、`critic 1536×4`、`stream 128×4` + 路线 A | **4,213 万**（3,193 万 + 1,020 万） | **10.12 秒 `[10.00, 10.25]`**，24 陪练显存峰值 **31.1～31.4 GiB**（上限 44.4 GiB） |

**为什么先做选项 A（静态 15 点数前端 + 候选直读），暂缓选项 B（完整 16×64 时空 FTT）**：
- 选项 A 与选项 B 检验的是两个不同问题：选项 A 检验“当前牌面按 15 点数共享权重推理 + 候选直读对应点数抽屉”的价值；选项 B 额外增加“每个点数独立回看 64 步动态时间线”，但与现有分页 KV 缓存、Triton 分页注意力及刚验证通过的路线 A 不兼容，且成本放大一个数量级。
- 若选项 A 在同算力下胜出，可直接作为 B 档的升级版（**B+ 档**）；若选项 A 持平，也不能由此否定选项 B，两者结论分开记录。

---

## 2. 详细架构规格（v2 唯一写法）

### 2.1 `obs`（1,849 维）的 100% 无损拆解 + 显式逢人配位 + 大小王独立投影

经 Claude 与 GPT 逐位对照 [cpp/include/gd/cards.h](../../cpp/include/gd/cards.h)、[cpp/include/gd/encoder.h](../../cpp/include/gd/encoder.h) 与 [cpp/src/encoder.cpp](../../cpp/src/encoder.cpp) 核实：
- `card_of(rank, suit) = rank * 4 + suit`（`rank ∈ 0..12` 对应 2..A，`suit ∈ 0..3` 对应 `S, H, C, D`，`kHearts = 1`；小王 `52`，大王 `53`）；
- `obs` 包含 **27 个 54 维牌面平面**（合计 `27 × 54 = 1,458` 维）与 **391 维非牌面全局特征**，`1,458 + 391 = 1,849 == gd.OBS_DIM`，每位恰好出现一次，100% 无损。

全部拆解在显卡上由 `obs` 现算（不给 `DecisionInputs` 加新字段，先经 `mask_public_obs` 再拆解，兼容全部 `private_obs_mode`）：

1. **13 个自然点数抽屉（`r = 0..12`，2..A，共享同一投影 `nat_in_proj`）**：
   - 27 个牌面平面在该点数 4 花色上的切片：`27 × 4 = 108` 维（固定 `(S, H, C, D)` 顺序，保留同花顺花色对齐）；
   - **显式逢人配派生位（27 维，纯派生、无损）**：取上述 27 个平面里红桃槽（`suit = 1`）的值，逐元素乘以该点数的 `is_round_level[r]`（读自 `obs[:, 748:761]`）——于是只有在当前级牌的抽屉上，这 27 位才非零，直接标明“手牌/未见/四家已出/当前墩/各家上一手/贡牌/已知持牌中，该点数的红桃即逢人配”；
   - 角色位（3 维）：`is_round_level`、`is_own_team_level`、`is_opp_team_level`（读自 `kObsLevels`）；
   - **合计 `108 + 27 + 3 = 138` 维/自然点数** → `nat_in_proj: Linear(138, D)`。
2. **2 个大小王抽屉（`r = 13` 小王、`r = 14` 大王，各自独立小投影，不与黑桃共用权重）**：
   - 取 27 个牌面平面在 `card 52`（小王）或 `card 53`（大王）上的值（`27` 维）→ `bj_in_proj: Linear(27, D)`、`rj_in_proj: Linear(27, D)`。
3. **1 个全局抽屉（索引 `15`）**：
   - 收入 `obs` 中全部 391 维非牌面切片（`kObsCardsLeft` 84 + `kObsFinishStatus` 16 + `kObsLevels` 39 + `kObsWildHeld` 3 + `kObsWildUnseen` 3 + `kObsWildFlags` 12 + `kObsTrickTop[108:154]` 46 + `kObsTrickHolder/Passes/Leading` 9 + `kObsLastAction[0..2][108:154]` 138 + `kObsPhase` 3 + `kObsRoles` 6 + `kObsTribute[0..3][54:62]` 32 = `391` 维）→ `global_in_proj: Linear(391, D)`。

### 2.2 掼蛋双序嵌入与 16×16 自注意力双序偏置

- **初始节点嵌入**：
  - 从 `obs[:, 748:761]` 零同步读取 `round_level = argmax(-1)`（`0..12`），通过常量表 `POWER_TABLE[13, 15]`（严格复现 `gd.power(r, level)`）查出 15 个点数的动态大小序 `power_id ∈ 0..14`；
  - 自然点数与大小王抽屉加上 `seq_emb[r]`（15 项）+ `power_emb[power_id]`（15 项）；全局抽屉加上 `global_emb`。
- **每层 16×16 自注意力双序偏置（Pre-LN + QK-Norm + 显式 FP32 16×16 softmax，不触发带掩码高效 SDPA）**：
  - **静态顺子/槽位偏置**：每层可学表 `B_seq: [H, 16, 16]`（**不写环形包裹**，避免把非法的 `K-A-2` 编成相邻）；
  - **动态大小序偏置**：每层可学桶表 `B_power_rel: [H, 30]`（`power(i, level) - power(j, level) ∈ [-14, +14]` 共 29 桶 + 涉及全局槽的第 30 桶），按 13 个级数预索引为 `[13, H, 16, 16]`，前向时一步取 `bias[round_level]`；
  - 其余结构与现行网络统一：FFN `D → 4D → D`，`LeakyReLU(0.01)`，末层加 `LayerNorm(D)` 输出 `tokens: [n, 16, D]`（前 15 个为 `rank_tokens: [n, 15, D]`）。

### 2.3 无瓶颈输出汇合（取代原 `self.private`）

- 取消 v1 的 4 槽池化：将 `tokens [n, 16, D]` 展平为 `[n, 16*D]`，经单层 `out_proj: Linear(16 * D, state_width)` + `LayerNorm(state_width)` + `LeakyReLU(0.01)` 输出 `private: [n, state_width]`（A 档 `512`，B 档 `1024`）；
- `private` 随后按原样进入 `query_proj` → `private_decoder`（含路线 A）→ `trunk` → `state [n, state_width]`，现有历史流、路线 A 与 `belief_head` / `outcome_head` 完全不动。

### 2.4 候选直读点数抽屉（`CandidateBoardRouter` 接入）

让每个合法候选在进入 4 轮军师交互前，直接读取自己所出牌涉及的点数抽屉（在显卡上由现有 `cand[:, :108]` 现算，零新字段、零 `[sum_C, 15, D]` 大张量分配）：

1. **按决策一次性投影（仅算 `n` 次，不按候选数放大）**：
   ```text
   R_cand = cand_rank_proj(rank_tokens)                 # [n, 15, D_router]
   ```
2. **每候选最多 5 个涉及点数的张数加权提取（纯设备端向量化，无循环、无同步）**：
   - 任何合法掼蛋出法（单张、对子、三张、三带二、顺子、连对、钢板、炸弹、同花顺、天王炸）最多涉及 **5 个不同点数**（过牌为 0 个）；
   - 从 `cand[:, :54] + cand[:, 54:108]` 按点数归并得每个候选在 15 个点数上的出牌张数 `rank_cnt: [sum_C, 15]`（`0..8`）；
   - 取每行张数最大的 5 个槽 `top_cnt, top_idx = rank_cnt.topk(5, dim=-1)`（`[sum_C, 5]`；非零点数 ≤ 5，故 `topk(5)` 精确囊括该候选全部涉及点数）；
   - 归一化张数权重 `w = top_cnt / top_cnt.sum(-1, keepdim=True).clamp_min(1.0)`（`Pass` 全部为 `0.0`；三带二 `888+55` 中 8 占 `3/5`、5 占 `2/5`，天然区别于 `555+88`）；
   - 汇聚点数表示：
     ```text
     cand_rank_ctx = (R_cand[rows[:, None], top_idx] * w[..., None]).sum(dim=1)  # [sum_C, D_router]
     ```
3. **受控门控汇入 `CandidateBoardRouter` 第 0 轮候选初值**：
   ```text
   cand_0 = cand_in_proj(action_tower(cand_raw)) + state_to_cand(state)[rows] + cand_rank_gate * cand_rank_norm(cand_rank_ctx)
   ```
   其中 `cand_rank_gate` 为可学习逐通道门控（初值 `0.1`，置零时严格退化为无直读版本，冷启动平滑）。

---

## 3. 参数量与计算量账本（精确估算，以 45 步双卡实测为准）

| 配置档位 | 替换前的 `self.private` MLP | 15 点数前端（含 `16D→state_width` 与候选直读） | 净参数变化（相对全模型） | 前端每次决策乘加量（相对原 MLP） |
|---|---|---:|---:|---:|
| **A 档 + `D=128, L=3`**（`state=512, router=256`） | 1.47M | ~1.71M（主干 0.60M + 汇合 1.05M + 输入/直读 0.06M） | +0.24M (+1.3%) | ~9.4M MACs（~6.4× 原 MLP） |
| **A 档 + `D=192, L=4`**（`state=512, router=256`） | 1.47M | ~3.51M（主干 1.77M + 汇合 1.57M + 输入/直读 0.17M） | +2.04M (+11.2%) | ~28.3M MACs（~19× 原 MLP） |
| **B 档 + `D=192, L=4`**（`state=1024, router=384`，**主力推荐**） | **3.99M** | **~5.11M**（主干 1.77M + 汇合 3.15M + 输入/直读 0.19M） | **+1.12M (+2.7%)** | ~28.3M MACs（~7.1× 原 B 档 MLP） |
| **B 档 + `D=256, L=4`**（`state=1024, router=384`，**高容备选**） | **3.99M** | **~7.58M**（主干 3.15M + 汇合 4.19M + 输入/直读 0.24M） | **+3.59M (+8.5%)** | ~50.3M MACs（~12.6× 原 B 档 MLP） |

*注：候选直读步每条候选仅做 5 次索引加权求和（约 `5 × 384 = 1,920` 次乘加），相比 B 档 4 轮 384 宽军师（每条候选约 710 万次乘加）可完全忽略。实际整步耗时增量由第 1 步 Modal 2× L40S 45 步测速给出实测数字，不提前猜百分比。*

---

## 4. 工程改动面、并行路径与单测门禁

严格遵循 [train/README.md](../../train/README.md#checklist-adding-a-model-input-or-changing-the-actor) 清单（默认关、零 `cpp/` 改动、不干扰在跑集群作业）：

| 文件 | 改动内容 |
|---|---|
| `cpp/`、`python/` | **零改动** |
| `train/history_rank_encoder.py`（新增） | 1,849 维无损拆解（含 27 位显式配子位与大小王独立槽）、`POWER_TABLE`、双序偏置、`RankFieldPrivateEncoder`、`extract_cand_rank_weights(cand)` 与旧存档堆叠前向（按 `(identity, round_level)` 查双序偏置） |
| `train/history_config.py` | 新增 `--private-rank-layers`（默认 `0` 关）、`--private-rank-width`（默认 `192`）、`--private-rank-heads`（默认 `8`）、`--candidate-rank-readout`（默认关）；校验依赖 `private_hidden > 0`（且开启 `--candidate-rank-readout` 须同时开启 `private_rank_layers > 0` 与 `candidate_router_rounds > 0`）；不入 `RESUME_OVERRIDES` |
| `train/history_model.py` | `HistoryPolicyConfig` 与 `config_record`（默认 0/False 时省略）；新模块放在 `round_summarizer` 之后、`lead_head` 之前，使用独立 `fork_rng` 种子初始化；`decision_states` 保留兼容签名，新增内部方法 `decision_states_with_ranks`（或返回可选 `rank_tokens`），`candidate_outputs` / `candidate_logits` 增加可选默认 `rank_tokens: Tensor | None = None` 并传递到所有调用方（`history_ppo.py`、`history_rollout.py`、`eval/batched.py`、`eval/danlm/batched_arena.py`、`eval/search.py`、`eval/history_policy.py`、`play/server.py`） |
| `train/history_candidate_router.py` | `CandidateBoardRouter.forward` 与堆叠函数前向增加可选 `rank_tokens: Tensor | None = None` 及 `cand_raw[:, :108]` 直读通路（默认 `None` 时行为逐位不变） |
| `train/history_snapshot_batch.py` | 补齐 `RankFieldPrivateEncoder` 与 `cand_rank_proj` 的按身份堆叠权重与合批前向（特别注意每个身份独立双序偏置表按 `(identity, round_level)` 取值） |
| `history_paged_cache.py` / `history_paged_attention*.py` / `history_round_summary.py` / `history_candidate_router_kernel.py` | **零改动** |
| `history_cuda_graphs.py`、`history_decision_graphs.py`、`eval/botzone/numpy_actor.py` | 显式拒绝 `private_rank_layers > 0` |

**必过单测门禁（本地 `./scripts/check.sh` + Modal CUDA 门禁全绿）**：
1. **默认关零回归**：`private_rank_layers=0` 时同种子初始化权重、前向打分与 2 次 PPO 更新逐位不变；
2. **1,849 维无损还原**：随机 `obs`（含 13 种级数、贡牌、双张、大小王）拆成 `13×138 + 2×27 + 391` 后能精确还原原始全部 1,849 维，且确认拆解函数仅读 `obs`（不接触任何暗牌或外部状态）；
3. **动态大小序与逢人配验证**：遍历全部 13 个级数，逐位核对 `POWER_TABLE` 等于 `gd.power(r, level)`，且 27 位配子特征仅在 `r == round_level` 时等于红桃槽、其余点数恒为 0；
4. **候选 ≤5 点数直读精确性**：覆盖全牌型（含过牌、单张、三带二 `888+55` vs `555+88`、同花顺、天王炸、双逢人配组合），验证 `topk(5)` 不遗漏任何非零点数、`Pass` 贡献严格为 0、`cand_rank_gate=0` 时严格退化为无直读版；
5. **多路径数值一致性**：标量 / `BatchedHistoryCache` / `PagedHistoryCache` + 路线 A / `history_snapshot_batch`（多身份不同级牌混批）/ `history_ppo` 学习端，全路径最大绝对误差 `<= 3e-5`；
6. **B 档 CUDA 门禁 + 梯度流检查**：验证 154+ 项 CUDA 测试全绿，且 `nat_in_proj`、`bj_in_proj`、`rj_in_proj`、`B_seq`、`B_power_rel`、`cand_rank_proj`、`cand_rank_gate` 全部收到非零策略梯度。

---

## 5. 分步验证、算力预算与上线节奏（不卡主集群长跑）

### 第 1 步：实现 + 单测 + Modal 2× L40S 45 步同机测速（极低花费，不干扰集群）
- 在独立分支实现上述代码并通过本地全套 `./scripts/check.sh`；
- 在 Modal 2× L40S（与 `baed63f` 同拓扑：TF32 + 路线 A + `ipc` + 24 陪练显存压测）跑 45 步测速，直接对比 **B 档基线（10.12 秒 / 31.4 GiB）** 与：
  - **B+（`D=192, L=4`）**
  - **B+（`D=256, L=4`）**
- 实测出真实整步秒数与峰值显存（门禁：24 陪练峰值显存 ≤ 36 GiB、相对 B 档整步耗时增量可接受）。

### 第 2 步：受控从头训练对照（需牌主单独批准算力位置与启动时机）
- **不耽误 B 档先跑**：建议按另一线程节奏先把已验证稳妥的 **B 档基线** 送上集群长跑（它同时天然成为后续对照的**基线臂**，零重复花费）；
- 若第 1 步测速过关且牌主批准启动 B+ 对照（约 6 亿决策 ≈ 9,150 更新，双卡 L40S 约 25～30 小时；使用免费集群空档还是 Modal 付费额度届时由牌主拍板）：
  - 同配方、同种子跑至 **6 亿决策**，在 **1.5 亿、3 亿、6 亿决策** 分别以 4,000 副标准牌测对 DanLM 净级差，并在终点（按同显卡时间与同决策量各取点）与 B 档基线做 **4,000 副直接换座复式对打**。
- **通过线（吸收 Claude 收紧建议）**：
  - **1.5 亿、3 亿、6 亿三个里程碑对 DanLM 同牌方向一致领先**，且**相同显卡时间下终点 4,000 副直接对打 95% 区间整体在 0 以上**，才将 B+ 晋升为下一代主力；只在单点小幅领先或同时间持平则不换主力。

---

## 6. 参考资料

- [MIT FTT 论文阅读与首级实测对照（2026-12-02）](field-time-transformer-paper-2026-12-02.md)
- [军师 4 轮候选交互网络计划（2026-12-04）](loop-transformer-plan-2026-12-04.md)
- [路线 A：本局原流 + 过往局按座位高维摘要计划（2026-12-06）](route-a-round-summary-plan-2026-12-06.md)
- [速度专题](../topics/speed.md) · [STATUS.md](../STATUS.md)
- 现行代码契约：[cpp/include/gd/cards.h](../../cpp/include/gd/cards.h) · [cpp/include/gd/encoder.h](../../cpp/include/gd/encoder.h) · [cpp/src/encoder.cpp](../../cpp/src/encoder.cpp) · [train/history_model.py](../../train/history_model.py) · [train/history_decoder.py](../../train/history_decoder.py) · [train/history_candidate_router.py](../../train/history_candidate_router.py) · [train/history_snapshot_batch.py](../../train/history_snapshot_batch.py) · [train/README.md](../../train/README.md)
