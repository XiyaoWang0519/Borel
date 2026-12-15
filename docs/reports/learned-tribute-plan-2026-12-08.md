**中文** | [English](learned-tribute-plan-2026-12-08.en.md)

# 计划（定稿）：进贡与还贡并入主线自博弈训练，以及双贡/双还贡同时机制修复（2026-12-08）

写于 2026 年 12 月 8 日（多伦多时间）。状态：**〔计划·未执行〕——三方（Gemini 4 Neon、Claude Fable 5.2、GPT-6.2 Astra xhigh）评审定稿；全部工程代码（模块 A/B/C）与本机 CPU/C++ 全量验收已通过（待下一轮从头训练时开启 `--tribute-policy learned` 并在 CUDA 节点补跑显卡门禁）；不启动新训练，不触碰集群与 CloudRift 上在跑的 Borel 1 Lemma 与 Theorem。**

## 1. 一句话目标与决策

将**进贡与还贡**从固定规则 `tribute_bot` 迁入 Borel 1 主线自博弈 PPO，在**下一轮从头训练**时与出牌一起从零学习；同时从引擎到训练账本、评测与线上入口，**彻底修复双贡、双还贡的“同时性”规则实现**，消除同阶段先后泄漏与时间步伪序。

核心设计决策（三方共识）：
1. **时机与范围**：不动在跑的 Lemma 和 Theorem；所有新训练开关默认关闭，旧存档完全兼容；下一轮从头训练开启 `--tribute-policy learned`，进贡和还贡一起学。
2. **网络结构**：**100% 共用主模型参数与同一个最终打分头**，不拆专属换牌头（输入已含阶段位、角色位与 `Tribute=11`/`BackTribute=12` 动作类型位，4 轮军师有足够容量区分；避免侵入全部 5 套并行前向实现）。
3. **训练损失与信号**：**沿用原版 PPO / GAE，不加权、不单独标准化优势、不做开局全候选 Critic 挑牌**。换牌步位于整局第 0 步且信噪比最差，加权或单独归一化会放大噪声污染共用主干；改以**单独监控指标**跟踪学习状态。
4. **规则与训练同时性（强制硬要求）**：按掼蛋规则，双贡与双还贡均为**同时选择、同时亮牌**，不存在先后顺序。引擎、公开事件流、训练轨迹 GAE、DanLM 评测、Botzone 适配与牌桌网页必须全链路遵守同时性。
5. **零风险验收兜底**：发布前用**同一存档**比较“学到的换牌”与“切回固定规则”在 10,000～20,000 副带换牌复式牌上的净级差；若未胜出，发布时仍可一键切回规则，整轮训练不白费。

## 2. 已有证据基础

- **Sketch u36000 20,000 副对 DanLM 拆解**（2026-12-08，[数据](data/exchange-split-2026-12-08/summary.json)）：无换牌 11,123 副 `+0.218`，有换牌 8,877 副 `+0.177`，差 `−0.041 [−0.074, −0.009]`；队友之间进贡的 3,213 副在 5 个存档上均偏低（`−0.032` 到 `−0.061`）。（注：两组牌不同且无换牌组含抗贡，5 存档共用同一批牌，故作为优先级定位而非直接收益承诺。）
- **119 副实打初筛分裂复核**（2026-12-08，[原始数据](data/back-return-2026-11-29/raw-rounds.jsonl.gz) · [原报告](back-return-trial-2026-11-29.md)）：将 48 套暗牌拆成两半各挑第一名，两半选出同一张还牌仅 23/119 副（队友 12/55，对手 11/64）；交叉验分优势归零（队友 `−0.047 [−0.176, +0.085]`，对手 `−0.044 [−0.170, +0.092]`），解释了前两次离线/推演试学失败的根因。
- **架构核对结论**：`train/history_rank_encoder.py` 的 `extract_cand_rank_weights` 对 1 张牌的进贡/还贡候选天然给出权重 1 的单点数槽（含大小王 13/14 槽）；`train/history_candidates.py` 的 `afterstate_features` 对单张扣牌天然可用；候选末尾 8 位换牌标志（`146..154`）仅在演员私有输入可见，公开事件流中已清零。

## 3. 工程改动清单（按模块划分）

### 模块 A：C++ 规则引擎、Python 绑定与规则文档

目标文件：`cpp/include/gd/state.h`、`cpp/src/state.cpp`、`cpp/src/encoder.cpp`、`cpp/src/env.cpp`、`python/bindings.cpp`、`docs/RULES.md`、`cpp/tests/`、`tests/`。

1. **双还贡同时暂存结算（`cpp/include/gd/state.h`、`cpp/src/state.cpp`）**
   - `RoundState` 增加 `std::array<int16_t, 2> back_tribute_cards{{-1, -1}};`（保持 `std::is_trivially_copyable_v<RoundState>`，并纳入 `RoundState::hash()`）。
   - `Engine::apply_back_tribute` 改为与 `Engine::apply_tribute` 对称：暂存当前还牌者的 `back_tribute_cards[r.tribute_step]`；若双还贡尚有第二位未选，仅推进 `tribute_step` 与 `to_move`，**不移动手牌、不追加 `tribute_moves`**。
   - 待本阶段所有还牌者都选完后，**一次性**按固定顺序移除/加入手牌、追加全部 `TributeMove{..., back=true}`，再切入 `Phase::Play`。
   - 保持 `VecEnv` 每个环境每次向量步最多 1 个待决策行的契约（满足每局摘要 `one_decision_per_stream` 约束），但两位同时行动者看到的是完全一致的阶段前公开局面。
2. **公开事件流同时亮牌与 `cards_left` 越界防护（`cpp/src/env.cpp`、`python/bindings.cpp`）**
   - **禁止提前编码第一笔事件后再延后发送**：双还贡刚收完贡牌时手里为 28 张，提前编码会读到 `cards_left = 28`，而 `python/bindings.cpp` 的 `cards_left` 编码位宽仅容 `0..27`，直接写入会越界。
   - 正确做法：在 `VecEnv::Impl` 中暂存双进贡/双还贡的第一笔 `(seat, action, forced)`；直到整阶段结算移牌完成后，再从**结算后的 `RoundState`** 按固定公开座位顺序（`tribute_payers[0..1]` 或 `tribute_receivers[0..1]` 的规范座位顺序，须与双边约定一致且不依赖收件顺序）统一编码并推入两条 `PublicActionEvent`（此时双进贡两家均为 26 张、双还贡两家均为 27 张）。
   - 在 `python/bindings.cpp` 的公开事件写入处增加 `cards_left` 范围校验（`0..27`），越界直接抛错。
   - 同步确认 `eval/history_policy.py` 与其他独立事件记录器在单环境重放时也遵守“同阶段完结再广播”。
3. **补齐进贡阶段的 `to_partner` 标志（`cpp/src/encoder.cpp`）**
   - `cpp/src/encoder.cpp:200` 目前只遍历已写入的 `r.tribute_moves` 计算 `kObsRoles + 5`，导致 `Phase::Tribute` 时该位恒为 0，单局评测中末游无法区分头游是队友还是对手。
   - 修复：在 `Phase::Tribute` 阶段额外检查 `r.tribute_payers[k] == seat` 且 `r.tribute_receivers[k] == partner_of(seat)`（单贡时 `open_tribute` 已填好 `tribute_receivers[0] = banker`；双贡时两个收贡人均为对手，`tribute_receivers` 为 `-1`，该位保持 0）。出牌阶段语义不变。
4. **规则文档与引擎单测（`docs/RULES.md`、`cpp/tests/`、`tests/`）**
   - 在 `docs/RULES.md` §9.2 明确写出双贡与双还贡为**同时选择、选完统一公开**，并在 §12 增加测试向量。
   - 新增引擎与编码单测：固定双贡牌面，改变第一位扣下的进贡牌/还贡牌，断言第二位的 `obs`、`legal_actions`、公开事件流前缀**逐位不变**；断言 `Phase::Tribute` 单贡给队友时 `kObsRoles + 5 == 1`，双贡/对对手时为 `0`；断言 `cards_left` 合法且 `RoundState` 仍为 trivially copyable。

> **对在跑作业的隔离说明**：集群与 CloudRift 上的 Lemma、Theorem 运行在各自已打包的独立源码副本上，不受本仓库后续引擎提交影响；本地若有需要用新源码续训旧引擎存档的场景，使用 `--allow-engine-change` 仅适用于不改变出牌动态的补丁。

### 模块 B：训练管线、同时性 GAE 与监控

目标文件：`train/history_config.py`、`train/history_model.py`、`train/history_rollout.py`、`train/advantages.py`、`train/history_response.py`、`train/history_ppo.py`、`tests/test_history_*.py`。

1. **配置开关与存档元数据（`train/history_config.py`、`train/history_model.py`）**
   - `HistoryPPOConfig` 新增 `tribute_policy: str = "heuristic"`（CLI `--tribute-policy heuristic|learned`，默认 `"heuristic"`，保持所有旧脚本与旧存档零变化）。
   - `REWARD_SEMANTICS` / 运行清单与存档 `config["tribute_policy"]` 准确记录 `"heuristic"` 或 `"learned"`；`RESUME_OVERRIDES` **不允许**中途把 `heuristic` 切换为 `learned`（防止半路乱还毁掉训练）。
2. **采样器与强制单候选过滤（`train/history_rollout.py`）**
   - 当 `tribute_policy == "learned"` 时：
     - 学习者与冻结旧快照对手（`_read_rows` 的 `rows.acting` 与 `_plan` 的 `play` 掩码）同时对 `Phase::Tribute` 和 `Phase::BackTribute` 走策略前向。
     - **跳过单候选强制换牌**：`counts == 1` 的换牌行直接执行 `choice = 0`（进公开流），**不写入学习者策略训练行**（避免零梯度空行污染熵与样本统计，且与强制过牌语义一致）。
     - 同步处理旧快照合并前向（`history_snapshot_batch.py`）、KV 缓存与每局摘要路径，确认换牌行与出牌行混在一个向量步时无断言或切片冲突。
3. **双贡 / 双还贡同时性时间轴与 GAE（`train/history_rollout.py`、`train/advantages.py`）**
   - **关键修正**：双贡的两个人同队、双还贡的两个人也同队。如果两人都是学习者，不能按内部收件顺序串成轨迹的相邻两步（否则先收件者多乘一次 `gamma * lam`，还会用同时行动的队友的 `V` 当自己的下一步）。
   - **做法**：在 `SequenceRolloutBuffer` 中为每行记录时间槽（或 `sim_group`：同一 `(env, team, round, phase)` 下的 `Tribute` 或 `BackTribute` 行共享同一时间步索引 `t`）。
   - `compute_gae` / `finalize` 对共享同一时间步的两条同时行：
     - 下一个真实时间步 `next_t` 是**同一条队轨迹里该同时阶段之后的第一行**（若整局在同阶段后没有后续学习者行，则直接终止接终端奖励）；
     - 同一时间步的每个同时行动者各自保留自己的动作、概率和行动前价值基线 `V(s_i)`，以同一个 `next_t` 的价值与后续优势 `A_{next_t}` 计算各自的 TD 残差与 GAE：
       $$\delta_i = r_t + \gamma V(s_{\text{next\_t}}) - V(s_i), \qquad A_i = \delta_i + \gamma \lambda A_{\text{next\_t}}$$
       并令 `returns_i = A_i + V(s_i)`；
     - 若后续某步再往回看该同时步，它只看到 `t` 这一步（而在牌局里换牌始终在整局最开头，前面没有更早步骤；若出现双进贡后接双还贡且同一队两阶段均行动——实际上双下只有输方进贡、赢方还贡，同一队不会既双进贡又双还贡，但实现上仍通用支持任意连续同时步：将同时步的合并值/后续传递按平均或单点定义，保证颠倒收件顺序严格对称）。
   - **不变性**：颠倒双贡或双还贡两位同队学习者的内部收件顺序，每个座位得到的 `advantage` 与 `returns` **逐位相同**。
4. **辅助预测头严格筛除换牌行（`train/history_response.py`、`train/history_ppo.py`）**
   - `response` 和 `lead` 辅助头**在生成标签之前**先按 `phase == PLAY_PHASE` 筛出出牌行，仅对出牌行构造标签、计算损失与准确率；
   - 妥善处理极端小批量中出牌行数为 0 的情况（返回零标量损失且不报错、不产生 NaN）。
   - 核查 `belief`、`outcome`、`next` 三个辅助头对换牌行的行为：
     - `belief` / `outcome`：预测三家暗牌与本局终局结果，在换牌行上有明确定义（或确认是否仅在 `PLAY_PHASE` 算，需显式写明并有测试）；
     - `next`：作用于公开历史流 token 序列，不依赖决策行阶段，保持不变。
5. **换牌专属监控指标（`train/history_ppo.py`）**
   - 不改 PPO 损失，仅在更新指标中新增换牌观测项，按 4 组拆报（进贡-队友 / 进贡-对手 / 还贡-队友 / 还贡-对手），全部**只统计多候选（`counts > 1`）样本**：
     - 样本数；
     - 归一化策略熵 `H / ln(K)`；
     - 贪心首选与固定规则 `tribute_bot` 的一致率；
     - 优势均值与标准差。

### 模块 C：评测、Botzone 与牌桌网页适配

目标文件：`eval/history_policy.py`、`eval/policies.py`、`eval/batched.py`、`eval/tribute.py`、`eval/duplicate.py`、`eval/danlm/arena.py`、`eval/danlm/pure.py`、`eval/botzone/bot.py`、`eval/botzone/mirror.py`、`eval/botzone/pyengine.py`、`eval/botzone/numpy_actor.py`、`play/server.py` 及对应测试。

1. **统一评测开关与同存档 A/B 能力（`eval/history_policy.py`、`eval/policies.py`、`eval/batched.py`、`eval/tribute.py`）**
   - 加载历史存档时默认尊重 `config["tribute_policy"]`（`"learned"` 或 `"heuristic"`），同时提供显式覆盖参数（如 `tribute_policy="heuristic"` / `"learned"`），支持**同一存档自比：学到的换牌 vs 切回固定规则**。
   - 确保 `eval/tribute.py`（及对应 CLI）支持对 `HistoryPolicy`（不再局限于旧 MLP `ModelPolicy`）做带上局名次的复式配对评测，并输出：实际发生换牌副数、多候选决策数、与规则选择不同的副数、整体净级差及区间、**队友单贡子组**净级差及区间，以及无换牌局出牌强度核对。
2. **修复 DanLM 评测里的双还贡泄漏（`eval/danlm/arena.py`、`eval/danlm/pure.py`）**
   - 双贡与双还贡期间，两边都必须基于**同一份阶段开始前已公开的交换记录**做决定；禁止把第一张还牌先塞进历史记录再传给第二位还牌人。
   - 两套 DanLM 评测（`arena.py` 与 `pure.py`）均支持 `HistoryPolicy` 使用学到的进贡/还贡策略（含 `tribute_policy` 覆盖）。
3. **Botzone 适配与屏蔽（`eval/botzone/`）**
   - `bot.py` / `mirror.py` / `pyengine.py`：当平台裁判请求中包含同阶段另一笔已提交牌时主动屏蔽，不让其进入模型观测或公开历史流；`mirror.py` 为重放补全的牌不得进入演员输入。
   - `numpy_actor.py` / `pack.py`：存档带 `tribute_policy: learned` 时支持在换牌阶段调用模型选牌（保持现有架构门禁不变；4 轮军师 / 15 点数前端 / 每局摘要的 NumPy 导出仍单独跟踪，不强行混入本次）。
4. **浏览器牌桌网页（`play/server.py`）**
   - 直接读取引擎结算后的 `tribute_moves` 显示收付记录，不再靠前后手牌差猜测收家（消除两人还同一牌面时猜错收家的缺陷）；
   - 当加载的存档为 `tribute_policy == "learned"` 时，AI 座位和 AI 提示在换牌阶段走模型选择。

## 4. 开训前必须通过的两条硬门禁与验收标准

### 工程门禁（全部写入 pytest / C++ 单测，合入前必绿）
1. **看不见门禁（Simultaneous Invisibility Gate）**：双贡与双还贡场景下，改动同伴扣下的牌，另一位同时行动者的观测张量 `obs`、合法候选 `cand`、公开历史前缀与模型打分 logits（含缓存与无缓存路径）**逐位不变**。
2. **无先后门禁（Order-Invariance Gate）**：双贡与双还贡场景下，颠倒引擎内部两位同队学习者的收件顺序，两个座位算出的 `advantage` 与 `returns` **完全相同**。
3. **回归门禁**：`./scripts/check.sh` 全绿（C++ 单测、oracle 交叉核对、全量 pytest、fuzz、文档检查）；默认 `--tribute-policy heuristic` 下旧存档加载与前向行为完全不变。

### 下一轮训练后的棋力验收标准（待后续训练执行）
- **主验收**：同一存档在 10,000～20,000 副带换牌新复式牌上，`learned` vs `heuristic` 换牌配对净级差为正且 95% 区间下界 > 0；单列**队友单贡**子组。
- **防退步验收**：在无换牌局上对同一固定对手（DanLM）核对出牌强度未因共用主干退步。
- **发布兜底**：若 `learned` 未能稳定超过 `heuristic`，上线发布时通过 `tribute_policy="heuristic"` 切回固定规则，不浪费整轮出牌训练。
