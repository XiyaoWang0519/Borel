# 计划（v1 草案，待审）：面向掼蛋的 15 点数结构化前端（FTT 思路融合 `router4` + 路线 A）（2026-12-06）

> **状态：`〔计划·未执行〕`（待 GPT 与 Claude 双审，以及牌主最终拍板；不打断正在运行的作业 23810）。**
>
> 本文件面向下一代架构探索，提出如何把 MIT *Field-Time Transformers*（FTT，见 [12 月 2 日论文对照](field-time-transformer-paper-2026-12-02.md)）中“按 15 个点数拆开建模”的核心思想，干净、低成本地接入我们现有的 **4 轮军师打分器（`router4`）** 与 **路线 A 跨局摘要**，并列出备选方案与重点评审问题。本文件**不是**实验结果，也**不构成**启动训练或租用算力的授权。

---

## 1. 牌主关注点与设计目标

1. **为什么考虑这项架构升级**：
   - 现行 `router4`（作业 23810）已将**后端候选打分器**升级为 4 轮 8 军师深度交互（[军师架构计划](loop-transformer-plan-2026-12-04.md)），并撤掉了公开信息遮挡（`--private-obs-mode full`）。
   - 但**前端看牌模块（`self.private`）**仍是一个普通的 3 层全连接网络（`1849 → 512 → 512 → 512`，约 147 万参数）：把 1,849 维观察摊平成一条长向量，不同点数各自使用独立权重，最后压进单一的 512 维瓶颈向量。
   - 掼蛋的核心牌理高度依赖**点数间共享规律**（防炸、凑炸、断张推断对 2～A 通用）以及**点数间双序关系**（**顺子序**决定顺子/连对/钢板/同花顺，**大小序**随本局级牌动态变化）。把前端改成 **15 个共享权重的点数抽屉 + 1 个全局抽屉**，直接补上前端的结构先验。
2. **硬约束（遵守 [DESIGN.md](../DESIGN.md) 与 [train/README.md](../../train/README.md)）**：
   - **纯血统自博弈 RL**：随机初始化，零外部模型、零真人数据、零手工出牌策略；
   - **零隐牌泄露**：Actor 仅读取当前公开信息与自身手牌，公共历史缓存零改动、无私有信息进入；
   - **零 C++ 引擎改动**：15 点数 + 1 全局的拆解完全在 Python/PyTorch 侧由现有 1,849 维 `obs` 无损重排完成，不动 `cpp/`、不改引擎指纹，不干扰在跑作业 23810；
   - **默认关闭、旧存档逐位兼容**：新配置字段默认 `0`，为 `0` 时不写入 `config_record`，模块构造顺序与初始化随机数完全不变。

---

## 2. 两条实现路线对比：为何首推选项 A（15 点数前端），暂缓选项 B（完整 FTT）

| 维度 | **选项 A（首推）：15 点数结构化前端 + 现有历史流/路线 A + 4 轮军师** | **选项 B（备选）：完整 FTT（16 场 × 64 步时空交替注意力）** |
|---|---|---|
| 改动位置 | **仅替换 `self.private`（可选直连 `belief_head` / `router`）** | 同时替换 `self.private`、`stream_encoder` 与 `private_decoder` |
| 保留 15 点数共享权重 + 15×15 牌面交互 | **是**（且显式注入掼蛋双序：顺子序 + 动态大小序） | 是 |
| 按点数独立回看 64 步动态时间线 | 否（仍由现有 4 层因果流 + 3 层解码器读本局时序，记牌累计与各家上一手已全在 15 点数输入内） | **是**（16 条并行时间流，每步回看 64 步） |
| 兼容现有分页 KV 缓存 / Triton 分页注意力 / 路线 A 跨局摘要 | **100% 原生兼容，零改动** | 全部不兼容，须重写 16 场滑窗缓存，且丢失跨局能力 |
| 预估训练速度代价 | **极低（预计约 +3%～+8%）**：仅按决策算 1 次 `16×16` 注意力，不按候选数（~46×）也不按历史长（~600×）放大 | **极高**：历史编码器与解码侧计算放大约 10×～16×，且需按步构造 64 步累计快照张量 |
| 实验变量干净度 | **极干净**：可与 `router4` + 路线 A 做严格的“单换前端”同配方对照 | 一次同时换掉前端、历史编码器、缓存与跨局机制，难以归因 |

**核心判断**：我们目前在 `u2108` 长历史稳态拆解（[STATUS.md](../STATUS.md)）里看到，`candidate_router` 占 47.8%、`private_decoder` 占 31.9%、`stream_encoder` 占 13.0%，而 **`self.private` 占比不到 5%**。选项 A 正好落在计算最便宜、却最缺结构先验的位置上，能以极小速度代价检验“15 点数结构”对掼蛋棋力的真实收益；只有当选项 A 证实显著有效、且我们仍想进一步挖单局动态时序时，才值得评估选项 B。

---

## 3. 选项 A 详细规格：1,849 维 `obs` 无损拆解与网络结构

### 3.1 1,849 维观察的 100% 无损拆解（逐位核对自 `cpp/include/gd/cards.h` 与 `cpp/include/gd/encoder.h`）

引擎牌面编号为 `card_of(rank, suit) = rank * 4 + suit`（`rank ∈ 0..12` 对应 2..A，`suit ∈ 0..3` 对应 `S=0, H=1, C=2, D=3`，`kHearts = 1`；小王 `52` 为 `rank=13`，大王 `53` 为 `rank=14`）。每个 `108` 维牌块由两个 `54` 维平面拼接（前 54 位表示 `>=1` 张，后 54 位表示 `==2` 张）。

将任意 54 维平面通过固定常量下标表映射到 `[15, 4]`（自然点数 `0..12` 对应 4 花色；小王 `13` 与大王 `14` 落入槽 0，槽 1..3 补 0）：

**（1）15 个点数抽屉（`r = 0..14`，每抽屉 113 维）：**

| 来源切片（[encoder.h](../../cpp/include/gd/encoder.h)） | 原始维度 | 拆到每个点数抽屉的维度 | 含义 |
|---|---:|---:|---|
| `kObsOwnHand` `[0, 108)` | 108 | 8 | 自己手牌（4 花色 × 2 张数位） |
| `kObsUnseen` `[108, 216)` | 108 | 8 | 记牌器未见牌（4 花色 × 2 张数位） |
| `kObsPlayed` `[216, 648)` | 432 | 32 | 下家/对家/上家/自己已出牌（4 家 × 8） |
| `kObsTrickTop[:108]` `[805, 913)` | 108 | 8 | 当前墩最大牌的牌面 |
| `kObsLastAction[0..2][:108]` | 324 | 24 | 下家/对家/上家各自上一手牌面（3 家 × 8） |
| `kObsTribute[0..3][:54]` | 216 | 16 | 4 个进贡/还贡槽的牌面（4 槽 × 4 花色） |
| `kObsKnownHoldings[0..2]` `[1687, 1849)` | 162 | 12 | 三家公开已知持牌（3 家 × 4 花色） |
| 派生点数角色位（读自 `kObsLevels`） | — | 5 | `is_round_level`、`is_own_team_level`、`is_opp_team_level`、`is_bj`、`is_rj` |
| **点数抽屉合计** | **1,458** | **113 / 抽屉** | 15 个点数共用同一组线性投影与 Transformer 层 |

*说明*：4 个花色槽保持 `(S, H, C, D)` 固定顺序，一方面保持同花顺跨点数的花色对齐，另一方面结合 `is_round_level` 位，网络直接识别“当 `is_round_level=1` 时槽 1（红桃）即为逢人配”。若启用旧的公开信息遮挡（`private_obs_mode != "full"`），`mask_public_obs` 仍在拆解前执行，被遮位置自动归零，完全兼容。

**（2）1 个全局抽屉（索引 15，共 391 维）：**

收入 `obs` 中全部非牌面切片：`kObsCardsLeft`（84）+ `kObsFinishStatus`（16）+ `kObsLevels`（39）+ `kObsWildHeld`（3）+ `kObsWildUnseen`（3）+ `kObsWildFlags`（12）+ `kObsTrickTop[108:154]`（46）+ `kObsTrickHolder/Passes/Leading`（9）+ `kObsLastAction[0..2][108:154]`（138）+ `kObsPhase`（3）+ `kObsRoles`（6）+ `kObsTribute[0..3][54:62]`（32）= **391 维**。

**无损核对**：`1,458 + 391 = 1,849 == gd.OBS_DIM`，原始观察的每一位信息均完整进入对应抽屉，无任何信息丢弃。

### 3.2 掼蛋双序嵌入与相对位置偏置（顺子序 + 动态大小序）

掼蛋同时存在两套排序（[RULES.md §4](../RULES.md)），这是普通 FTT 没有显式利用的领域核心结构：
1. **节点嵌入**：
   - 从 `kObsLevels` 前 13 位（`obs[:, 748:761]`）零同步提取本局级牌 `round_level ∈ [0, 12]`（通过固定查表 `[13, 15]` 得到 15 个点数的动态大小序 `power(r, level) ∈ [0, 14]`，其中级牌升至 `12`、小王 `13`、大王 `14`）；
   - 每个点数抽屉初始表示：
     $$X^{(0)}_r = \mathrm{Linear}_{113 \to D}(f_r) + E_{\text{seq}}[r] + E_{\text{power}}[\mathrm{power}(r, \ell)], \qquad r \in \{0, \dots, 14\}$$
   - 全局抽屉初始表示：
     $$X^{(0)}_{15} = \mathrm{Linear}_{391 \to D}(f_{\text{global}}) + E_{\text{global}}$$
2. **16×16 自注意力双序相对偏置**（每层、每头独立）：
   - **顺子序偏置** $B_{\text{seq}}[h, i, j]$：可学习的静态 `[H, 16, 16]` 偏置表（或按 `seq_diff` 含 `A-2-3-4-5` 环绕分桶），让相邻顺子/连对/钢板点数直接建立强连接；
   - **动态大小序偏置** $B_{\text{power}}[h, \mathrm{power\_rel}(i, j; \ell)]$：按 `power(i, level) - power(j, level) ∈ [-14, +14]`（外加涉及全局槽的专用桶）查表，按当前 `round_level` 预组装为 `[13, H, 16, 16]`（仅约 104 KB），前向时一步索引 `bias[round_level]`，零分支、零 CPU-GPU 同步。

### 3.3 主体层与输出汇合（`RankFieldPrivateEncoder`）

默认推荐规格：**宽度 `D = 192`（备选 `128`）、深度 `L = 4` 层（备选 `3`）、头数 `H = 8`（单头深 24 或 16）、FFN `4D`、Pre-LN + QK-Norm + `LeakyReLU(0.01)`**（全程显式 FP32 16×16 softmax，不触发带掩码 CUDA efficient SDPA 的 L40S 反向隐患）。

**参数量粗估（以 `D = 192, L = 4` 为例）**：
- 输入投影 + 嵌入：`(113×192 + 391×192) ≈ 0.10M`；
- 每层（注意力 `4D²` + FFN `8D²` = `12D²`）：`12 × 192² ≈ 0.44M`，4 层合计 **`~1.77M`**；
- 输出汇合到 `state_width = 512`：见下述 **子方案 A1 vs A2**，约 `0.25M～0.40M`；
- **总计约 2.1M**（替换掉原 1.47M 的 `self.private` MLP，净增仅约 **+0.6M 参数**，对比 13.6M 的 `router4` 总参数增加不到 5%）。

### 3.4 与后端（历史解码器、`CandidateBoardRouter`、辅助头）的两种接法

这里明确拆分 **子方案 A1（最小侵入）** 与 **子方案 A2（释放 15 抽屉完整信息，消除 512 维瓶颈）**，提请双审拍板：

- **子方案 A1（纯替换 `self.private`，保持 512 维接口不变）**：
  - 将 16 个输出抽屉 `X^(L) [n, 16, D]` 用 4 槽注意力池化（或 `[global_tok, mean_ranks, max_ranks, attn_pool]`）映射为 `private [n, 512]`；
  - 后续 `query_proj`、`private_decoder`、`trunk`、`CandidateBoardRouter`、`belief_head`、`outcome_head` 全部一行不改。
  - **优点**：改动极小、风险最低；**缺点**：15 个点数抽屉好不容易算出的细腻表示，在送给军师和猜牌头之前又被压回了一个 512 维向量。
- **子方案 A2（保留 16 抽屉直通后端，消除 512 维瓶颈——推荐重点评审）**：
  1. **历史回注到 16 抽屉**：前 `L-1` 层产出的池化向量去读 `private_decoder` 得到历史摘要 `readout [n, 128]`，再通过 `Linear(128, D)` 广播/门控注入全部 16 个抽屉，最后跑第 `L` 层 `16×16` 自注意力，让本局历史线索直接调制每个点数抽屉；
  2. **`CandidateBoardRouter` 军师初始化直读 16 抽屉**：原 `board_0 = board_in_proj(state).view(n, 8, D_r)` 改为用 8 个可学习军师查询对 16 个抽屉做一次轻量交叉注意力（或直接 `Linear(16*D, ...)` 不可取，用 8 槽交叉注意力参数少且保结构），让 8 位军师在进入 4 轮交互前直接从 15 个点数抽屉取数，不再挤过单个 512 维瓶颈；
  3. **`belief_head` 逐点数预测（可选）**：对 13 个自然点数抽屉 `[n, 13, D]` 共享一个 `Linear(D, 4*3)` 预测该点数 4 花色 × 3 家暗牌归属，2 个王抽屉各预测 `1*3`，正好拼成 `[n, 54, 3]`，与现行 `belief_head` 接口完全兼容，且天然共享点数猜牌规律！
  - *(注：若要更进一步，也可以在 `CandidateBoardRouter` 里让每个候选动作 `cand_0` 按自己涉及的点数加权读取对应点数抽屉——此项作为 A2+ 留待评审衡量是否值得增加每候选索引开销。)*

---

## 4. 工程改动面与并行路径清单（对照 `train/README.md`）

按 [train/README.md](../../train/README.md#checklist-adding-a-model-input-or-changing-the-actor) 逐项核对：

| 模块 | 改动说明 |
|---|---|
| `cpp/`、`python/` | **零改动**（引擎指纹不变） |
| `train/history_rank_encoder.py`（新增） | 无损 `obs → (rank_feats [n,15,113], global_feats [n,391], round_level [n])` 拆解、双序查表、`RankFieldPrivateEncoder` 模块与堆叠参数前向（供旧存档合批复用） |
| `train/history_config.py` | 新增 `--private-rank-layers`（默认 `0` 关闭）、`--private-rank-width`（默认 `192`）、`--private-rank-heads`（默认 `8`），校验需配合 `private_hidden > 0`；不加入 `RESUME_OVERRIDES`（属于从头训练的结构选项） |
| `train/history_model.py` | `HistoryPolicyConfig` 与 `config_record`（默认 0 时省略）；`HistoryActor.__init__` 与 `decision_states` 接入（从独立 fork RNG 初始化，默认关时逐位零变化） |
| `train/history_snapshot_batch.py` | 为 `RankFieldPrivateEncoder` 补齐按身份堆叠的并行前向（参考 `CandidateBoardRouter` 与 `RoundSummarizer` 现有写法） |
| `history_paged_cache.py` / `history_paged_attention*.py` / `history_round_summary.py` / `history_candidate_router_kernel.py` | **零改动**（100% 复用现有分页缓存、路线 A 与 Triton 军师核） |
| `history_cuda_graphs.py`、`history_decision_graphs.py`、`eval/botzone/numpy_actor.py` | 显式拒绝 `private_rank_layers > 0`（待新架构跑赢后再补 Botzone NumPy 实现） |

**必过单测门禁**：
1. 默认关零回归：同种子初始化权重、前向打分与 2 次 PPO 更新逐位一致；
2. 拆解无损性校验：1,849 维 `obs` 拆成 `15×108 + 391` 后能逐位还原全部 1,849 维（含随机级别、贡牌、双张、大小王边界）；
3. 零隐牌泄露：修改对手暗牌（保持本家 `obs` 与公开流不变）时，输出逐位不变；
4. 标量 / 缓存 / 路线 A / 堆叠旧存档合批 / 训练五路径数值一致（误差 `<= 3e-5`）；
5. 级牌动态大小序单测：验证打 2 与打 10 时 `power(r, level)` 查表严格匹配 `gd.power(r, level)`；
6. 完整通过 `./scripts/check.sh` 与 Modal CUDA 门禁。

---

## 5. 验证与判胜方案（先测速，再做短程同算力对照）

1. **第 1 步：双卡 45 次更新整步测速（Modal 2× L40S，开 `--tf32 --ddp-backend ipc` + 路线 A + `router4`）**
   - 同机同开关对比 `private_rank_layers=0`（现行 `router4` 基线）与 `private_rank_layers=4, D=192`（及 `D=128`），记录采样秒数、学习秒数、整步秒数与显存峰值，先确认速度开销确实落在可接受区间（预期 <10%）。
2. **第 2 步：受控从头训练短程对照（例如跑至 4～6 亿决策，同种子、同配方、同机器）**
   - 仅当第 1 步速度过关且牌主批准后执行：
     - **对照臂**：`router4` + 路线 A + `full` 不遮挡（现行 MLP 前端）；
     - **实验臂**：同上，仅将前端换为 15 点数结构化前端；
   - 在 **1.5 亿、3 亿、6 亿决策** 分别用 4,000 副标准牌测对 DanLM 净级差，并在终点做 **4,000 副直接换座复式对打**，同时比较**同决策量**与**同显卡时间**两条曲线。
   - **通过线**：相同显卡时间下实验臂直接对打显著胜出（95% 区间整体在 0 以上）且对 DanLM 同牌领先，再决定将其作为下一代长跑主力架构；若同时间持平或更慢，及时止损，不替换现行前端。

---

## 6. 专门提请 GPT 与 Claude 重点审阅的 6 个问题

1. **选项 A（静态 15 点数前端 + 现有历史流/路线 A）vs 选项 B（完整 16×64 时空 FTT）**：
   - 在我们已经有完整记牌器（不遮挡）+ 4 层事件流 + 3 层解码器 + 4 轮军师的前提下，选项 A 是否已经拿到了 FTT 最值钱的 80% 收益？还是说“按点数独立回看 64 步动态时间线”才是 FTT 在掼蛋上真正拉开差距的核心？
2. **子方案 A1（纯替换 `self.private` → 512 维）vs 子方案 A2（历史回注 16 抽屉 + 军师/猜牌头直读 16 抽屉）**：
   - 应该一步到位做 A2（消除 512 维信息瓶颈，让 `CandidateBoardRouter` 与 `belief_head` 直接受惠于 15 个点数抽屉），还是先做最简单的 A1 做最小变量验证？如果做 A2，军师初始化用“8 槽交叉注意力读 16 抽屉”还是“直接把 16 抽屉当作军师初始槽（跳过 8 槽）”更好？
3. **15 个点数抽屉的花色与逢人配表达**：
   - 固定 `(S, H, C, D)` 4 槽配合 `is_round_level` 位是否够用，还是需要显式把“本点数里红桃是不是逢人配”作为单独特征，甚至在点数内部做 4 花色对称处理？
4. **双序相对偏置会不会过度参数化或存在边界问题**：
   - 顺子序里的 `A-2-3-4-5` 环绕（A 既接 2 又接 K）以及大小王不属于顺子序，双序偏置表具体该怎么分桶最干净、最不容易写错？
5. **Critic 要不要同步换前端**：
   - 第一轮对照建议 Critic 保持现有 `1024×3` MLP 不变（严格隔离 Actor 结构变化）；还是 Critic 也应同步换成 15 点数结构（可看四家真手牌的点数分布）以给出更准的价值估计？
6. **宽度/深度选择与速度预期**：
   - `D=128, L=3` vs `D=192, L=4` 的真实 GPU 耗时和显存对 `router4` + `ipc` + `TF32` 的影响估计是否合理？有没有容易在 `history_snapshot_batch.py` 或 `history_decoder.py` 里踩坑的并行实现细节？

---

## 7. 参考资料

- [MIT FTT 论文阅读与首级实测对照（2026-12-02）](field-time-transformer-paper-2026-12-02.md)
- [军师 4 轮候选交互网络计划（2026-12-04）](loop-transformer-plan-2026-12-04.md)
- [路线 A：本局原流 + 过往局按座位高维摘要计划（2026-12-06）](route-a-round-summary-plan-2026-12-06.md)
- 现行代码契约：[cpp/include/gd/cards.h](../../cpp/include/gd/cards.h) · [cpp/include/gd/encoder.h](../../cpp/include/gd/encoder.h) · [cpp/src/encoder.cpp](../../cpp/src/encoder.cpp) · [train/history_model.py](../../train/history_model.py) · [train/history_decoder.py](../../train/history_decoder.py) · [train/history_candidate_router.py](../../train/history_candidate_router.py) · [train/README.md](../../train/README.md)
