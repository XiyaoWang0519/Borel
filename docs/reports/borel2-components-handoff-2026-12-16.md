# 交接清单：Borel 2 组件准备（2026-12-16）

〔现行〕按[云端任务说明](borel2-components-brief-2026-12-16.md)在 `borel2-components` 分支上写代码和测试。2026 年 12 月 16 日（多伦多时间）完成组件一到五；2026 年 12 月 17 日在同分支补完组件 6a（16 槽结构化 Critic + `eval/q_offline.py compare`）、组件 6b（VRPO 接入在线训练）以及训练期在线 `--critic-calibration`。至此全部组件做完，没有训练、没有评测牌力、没有租算力、没有连学校集群，也没有合并进 `main`。所有新开关默认关闭；全部关闭时与改动前（`bcc0c5b`）逐位相同（第 3 节）。

**回来后第一步：** 在显卡机上做第 5 节的短检查。

## 1. 各组件进度

| 顺序 | 组件 | 状态 | 提交 |
|---:|---|---|---|
| 1 | 重打工具 | 做完 | 见第 9 节 |
| 2 | 体检工具 | 做完 | 见第 9 节 |
| 3 | 张数和接牌预测 | 做完 | 见第 9 节 |
| 4 | 多候选学习 | 做完 | 见第 9 节 |
| 5 | 探索调度 | 做完 | 见第 9 节 |
| 6a | 新结构 Critic + `q_offline` 离线对比 | 做完（12 月 17 日补齐） | 见第 9 节 |
| 6b | VRPO 接入训练 + 在线 Critic 校准 | 做完（12 月 17 日补齐） | 见第 9 节 |

*注：12 月 16 日云端首轮先交付了组件一到五；12 月 17 日在本机补齐了 6a、6b 与在线 `--critic-calibration`，并在全部关闭状态下重新对照 `bcc0c5b` 验证逐位一致。*

### 组件一：重打工具（`eval/rerun.py`）

- 每个座位单独指定存档和出牌方式（按概率抽或取最高分）。同一存档只加载一次，同一模型的待决策局面合成一批算。
- 重打起点存下完整牌局状态、公开事件流、四席模型身份（路径和权重指纹）与出牌方式、局号、候选、概率、最高分候选和原选择，另存原局从这一手到本局结束的随机数和选择。能存盘，读回后能接着打。
- `expand`：每个候选只强制这一手，之后四家都取最高分（同分取第一个）打到本局结束。输出每个候选的本队净级数和相对最高分候选的差值，零也保留。字段名都以 `greedy_` 开头。
- `resample`：固定一手后按起点记录的出牌方式反复抽样，字段名以 `resample_` 开头，与上一类分开。
- 原 `eval/q_offline.py` 没有改动，子命令和输出格式照旧。

测试（`tests/test_rerun.py`，11 项全过）：用原随机数重打与原局逐手一致；分支顺序、单独算还是合批都不改变结果；起点的四家手牌、级牌、公开记录、座位和候选与原局相同；对调四席模型后身份跟着变；同一模型放四席时与旧 `Rerunner` 的选择和结果相同；覆盖第二局及以后、带进贡、已有人走完的起点；带每局摘要的模型在后面几局重打一致；存盘读回；命令行冒烟。

### 组件二：体检工具（`eval/exploration_audit.py`）

四个子命令各自单独跑，输出 JSON，里面记着存档身份（路径和权重指纹）、种子、命令参数和源码身份（提交号、是否有未提交改动、源码指纹）。区间一律按整副牌（一场比赛里的一局）重抽，同一局里的多次决策不当成独立样本。

- `distribution`（概率分布）：按首出还是跟牌、候选个数（2、3–5、6–10、11–30、31 以上）、自己剩几张（1–5、6–10、11–18、19–27）、有没有别家快出完分组，给出最高概率、前三名以外的概率总和，以及抽样座位实际抽中的是第几名。另给一份把“只差花色”的候选合并后的同样数字；当局的红桃级牌算单独一类，不和别的花色合并，因为用掉它不是换花色。
- `cost`（抽样的代价）：读组件一存下的起点，只看按概率抽的座位；抽中的那手和最高分那手各打一次，之后四家都取最高分打到本局结束，比较本队净级数。分三类单独报：犹豫（最高概率低于 0.6）、确定（最高概率至少 0.9）、随机抽样。
- `symmetry`（对称性）：四家整体转 1 到 3 个座位，黑桃、梅花、方块互换（红桃不动，因为它带逢人配）。整副牌和这一局的每一手一起变换后重放，在每个模型决策处把变换后的概率对回原候选，比总变差、最大差和最高分候选是否改变，转座位、换花色、两者都有分开报。变换先自检：变换后局面合法、每一步候选一一对应、逆变换能还原原局（最终局面和公开记录都一样）；自检不过就以退出码 1 结束。
- `critic`（Critic 准不准）：每个模型决策处 Critic 从行动方看的估值，对比本队这局最后的净级数（也就是 Critic 的训练目标），按自己剩几张分组，给平均偏差、均方误差和校准斜率（1 表示刚好）。

测试（`tests/test_exploration_audit.py`，13 项全过，约 7 秒）：手工数据核对按局重抽的区间、各统计量、分组和花色合并；变换的逆、变换后的牌局字段；包含双下进贡（两家同时进贡）的整局对称自检，23 种变换全过；故意弄坏重放时自检能报出来；Critic 的输入就是行动方视角；四个子命令各一个小模型冒烟测试。

### 组件三：张数和接牌预测（两个辅助预测头）

两个只在训练时用的预测头，跟原来的 `next`、`belief`、`outcome`、`lead` 一样，靠 `--aux-heads` 打开，共用 `--aux-coef` 和 `--aux-warmup-updates` 的权重。不打开就完全不存在。

- `rank_count`（张数）：从决策状态出发，猜另外三家每人手里 13 种点数各有几张（0–8）、大小王各有几张（0–2），以及当局红桃级牌有几张（0–2，它同时也算在自己的点数里）。答案来自训练数据里存着的别家手牌。公开信息能排除的张数（比这家剩的牌还多、比还没出现的还多、或者少到不可能）在算概率前就屏蔽掉。同时记一个“只按剩余张数瞎猜”的基准损失 `rank_count_baseline`，模型要比它好才算学到东西。
- `can_beat`（接牌）：对几张候选牌，分别猜另外三家（包括对家）如果这手牌压在桌上，各自是“接不住 / 只能用炸弹接 / 能用普通牌接”，以及“有没有一手出完的接法”。答案由规则引擎在那家真实手牌上生成合法出法得到（逢人配、同花顺、各种张数的炸弹都按引擎规则算），这部分写在 `python/bindings.cpp` 里，没碰引擎本身。已经出完的座位不算；“过”和进贡阶段不打标签。每个决策打标签的候选是实际出的那手加上概率最高的几手，总数 `--can-beat-candidates`，默认 4。基准是“总猜最常见的那一类”的比例 `can_beat_baseline`。
- 两个头在存快照和导出 Botzone 时都被剥掉，所以带这两个头的存档拿去评测、推理时出牌打分完全不变（有测试）。续训时可以加头；新头排在已有头后面，所以一条训练线只能加在 `AUX_HEADS` 顺序里更靠后的头（`next, belief, outcome, lead, rank_count, can_beat`），不能回头加前面的。

测试（`tests/test_history_borel2_heads.py`，16 项全过，约 20 秒）：接牌标签在随机手牌上与独立的 Python 规则实现（`oracle/`）逐一相同，另有逢人配、四大天王、同花顺、一手出完的专门用例；张数答案和可能范围、基准损失按手算核对；屏蔽正确；没有标签时损失为零但梯度图还在；候选挑选规则；关掉时模型、存档、配置记录、统计项都不多一个字段；在三种打分路径（旧路径、分解路径、路由器）上两个头都能学；不偷看：保持公开信息不变、把别家手里的牌互相调换，出牌概率和挑中的候选都不变，只有张数头的损失变；按长度分组、分微批、两进程 DDP 都能跑；从只有 `next,lead` 的存档续训时加上两个新头，原来的优化器状态保留，`--can-beat-candidates 2` 续训后保持。

接牌标签的耗时单独量过：云端 4 核 Linux CPU、随机初始化的小模型、每个决策 4 个候选，约每千次决策 11 毫秒（2831 个决策、7606 个带标签候选）。只是这台机器上的数，不能外推到显卡机器。

### 组件四：多候选学习（`train/history_branch.py`）

原局照常抽样、照常训练；每次更新另从学习者的出牌决策里挑几个点，每个点试几手不同的牌各打完这一局，用结果训练一个单独的输出头。

- **导出牌局。** 给 `VecEnv` 加了一个只读接口 `row_state(row)`，返回待决策行对应牌局的完整副本。测试里两个同种子环境一个每步都导出、一个不导出，150 步内的观察、候选、暗牌计数、公开事件和每局结果完全相同。
- **选点。** 只看学习者自己的抽牌概率。前两名概率差不超过 0.2 算“犹豫”，最高概率至少 0.9 算“自信”，其余不选。两类各自在整次采集里均匀抽样（蓄水池抽样），自信的占 `--branch-confident-share`（默认 0.2），总数 `--branch-points`。选中时当场复制牌局状态。选点用独立随机数（种子、进程号、更新号），不动采集的随机数。
- **选牌。** 采集完、更新前，用组件一的参考实现重算这个点的概率。候选依次是最高分那手、实际抽到那手、再按概率往下补，总数不超过 `--branch-candidates`（默认 4）；有 25% 的机会把最后一个名额换成名单外随机一手低概率的牌。
- **打完分支。** 直接调用组件一的 `expand`：每个候选只在起点强制一次，之后四家都用起点各自的模型（学习者用采集时的权重，历史版本用它自己的）取最高分打到本局结束。标签是本队净级数减去最高分那手的净级数。
- **学习。** 新输出头 `branch` 读取与策略头相同的局面和候选表示，给每个候选一个价值；让“候选价值减最高分那手的价值”去拟合标签，均方误差，系数 `--branch-coef`（默认 0.05），从开始分支那次更新起在 `--branch-warmup-updates`（默认 20）次更新内线性升满。分支结果不写进原局的奖励、优势、回报或 PPO 样本。标签跟着缓冲区里的原决策行走，跨更新保留的未完成局也带着标签。
- **不支持就报错。** `tribute_policy=learned` 和 `rollout_joint_learner`（学习者不单独调用模型）都明确报错；没有 `branch` 头却开了 `--branch-points` 也报错。分支只用参考实现，不接合并推理和分页缓存（说明里允许）。

测试（`tests/test_history_branch.py`，13 项全过，约 34 秒）：导出不改变环境；名额、分类、选牌规则；损失按手算；起点的观察、候选、暗牌、公开记录、实际出牌都与缓冲区里那一行相同，标签与“把起点存盘、读回、用组件一独立重打”的结果完全相同；系数为 0 时，三次更新里采集到的数据、优势、回报、PPO 各项损失、更新后的全部权重、两个随机数状态都与不开分支逐位相同；跨更新未完成局的标签跟着行号重排后仍对得上；没选到点、整批没有标签时损失为零但梯度图还在；带历史版本席时分支确实调用了历史版本自己的模型；参数非法时报错；存档续训后预热进度接着走，没有分支的训练线续训时可以加上分支；双进程训练权重一致；把别家暗牌换掉，选点结果不变。

**一个要注意的现象（不是新问题）：** 这台 4 核 CPU 上，多线程时连续两次完全不开分支的训练，在第一次更新后权重最后几位就已经不同；单线程加确定性算法时才逐位一致。所以“系数为 0 与关闭逐位相同”的测试是在单线程下做的。这是 CPU 多线程归约顺序造成的，原来就有，和分支无关。

**分支耗时（这台云端 4 核 CPU、随机初始化的小模型）：** 3 次更新共 39 个起点、122 个分支、5782 步续局决策，分支共 18.6 秒，而同样 3 次的采集一共 13.9 秒；约每个起点 0.48 秒、每千步续局 3.2 秒。慢的原因是参考实现每走一步都把整局公开记录重新编码一遍，没有缓存。显卡机上没有测过；阶段 0 建议起点数先取小（见第 2 节）。

### 组件五：探索调度（`train/history_exploration.py`）

按你定的原则：只调训练里“鼓励尝试”的力度（PPO 损失里的熵项），不改抽牌概率，所以存下的 `logp` 仍是实际抽中那手的概率，PPO 概率比不受影响。

- **按局面。** 每个决策用当前策略自己的概率（截断梯度，不看别家、不看历史版本）算一个熵权重：最高概率不超过 `--entropy-clear-low`（0.5）的犹豫局面保持 1；最高概率达到 `--entropy-clear-high`（0.9）的明显局面降到下限；中间线性过渡。下限 `--entropy-floor` 必须大于 0，等于 1 就是关闭。
- **按阶段。** 用存档里累计的决策数（多进程时已经是所有进程的总数）控制：`--entropy-tighten-start`（2 亿）之前完全不收紧，到 `--entropy-tighten-end`（10 亿）收紧到位。续训接着算，不从头来。
- **按牌桌。** `--solo-learner-share`：新开牌桌里，这个比例的牌桌只放一席当前模型、其余三席都是历史版本。为 0 时一个随机数都不多抽（测试里和改动前的分座代码逐座、逐个随机数状态对过）；还没有历史版本时照旧四席都是当前模型。这个比例是本次训练的设置，不写进种群存档。
- **周期性放宽。** `--entropy-relax-period N`（0 关闭）：每 N 次更新为一个周期，每个周期按（种子、进程号、周期号、牌桌号）抽出 `--entropy-relax-share`（0.2）的牌桌，这些牌桌的决策权重恢复为 1。
- **指标。** 打开时日志多出：加权后的熵、平均熵权重、被收紧的决策占比、当前阶段；开了单席牌桌时多出本次更新新开的牌桌数和其中单席学习牌桌的占比。每次更新的可训练样本数原来就有（`update_samples`）。

测试（`tests/test_history_exploration.py`，11 项全过，约 16 秒）：阶段和权重按手算；训练器里的加权熵和按手逐个候选算的一致；PPO 概率比、近似 KL、截断比例与权重无关（逐位相同）；权重全为 1 时两次更新的损失和全部权重与不开逐位相同（单线程）；分微批与整批的加权熵和梯度一致；放宽的牌桌由种子、周期、牌桌号决定，被放宽的行权重确实是 1；单席牌桌比例为 0 时与改动前分座逐位一致，为 1 时每桌恰好一席当前模型；存档续训后阶段值和连续训练相同；关闭时配置、存档、种群存档、日志都不多字段；非法参数报错；双进程的权重一致、阶段值按所有进程的总决策数算。

### 组件 6a：16 槽四家 15 点数结构化 Critic 与离线对比（`train/history_critic.py`、`eval/q_offline.py`）

- **结构化 Critic。** 参考 `train/history_rank_encoder.py`，把本家观察和另外三家暗牌（按每家 `>= 1`、`== 2` 两层二值平面无损编码为 6 个牌面）拆成 15 个点数槽（2 到 A 各 168 维、大小王各 33 维）加 1 个全局槽（391 维，开 `critic_seat_identity` 时拼入 6 维座位身份），经可调层数的 16 × 16 预归一化 QK-Norm 注意力层（复用 `RankFieldLayer`）输出局面特征，再接标量头。只在训练端运行，不进出牌推理、缓存、合并快照或 Botzone 导出。
- **约 450 万参数的建议配置（代码实测参数量）：** `--critic-rank-layers 4 --critic-rank-width 256 --critic-rank-heads 8`，含标量头共 **4,389,313** 参数（开 `critic_seat_identity`）或 **4,387,777** 参数（不开）。
- **兼容性。** 训练、存档、续训、`with_negative_slope`、`scripts/make_slim.py`、`train/q_critic.py`、`eval/q_offline.py` 和 `eval/exploration_audit.py critic` 全部打通。
- **离线对比（`eval/q_offline.py compare`）。** 保留原 `check`、`collect`、`fit`、`evaluate` 子命令；新增 `compare` 子命令在同一批续局数据上对比存档原 Critic（`checkpoint_v`）、同批重训的平铺 MLP Critic（`mlp_v`）和 16 槽结构化 Critic（`rank_v`），以及多个 GAE $\lambda$（默认 `0.5,0.8,0.9,0.95,1.0`）。报告后续抽样的组内方差（`within_state_var_v` / `within_state_var_q`）、扣噪均方误差、对重打均值的 OLS 回归斜率（防收缩假象）和 Spearman 排序相关性 / Pearson 相关性，按整局重抽给出 95% 区间。
- **训练期在线 Critic 校准（`--critic-calibration`）。** 默认关闭，支持 `--resume-set`。训练每次更新前按自己剩余手牌（20–27、10–19、4–9、1–3 张）记录 Critic 相对回报的均方误差和带符号偏差，多进程 DDP 自动跨进程汇总。

测试（`tests/test_history_critic_rank.py`，7 项全过）：建议配置参数量核对、参数校验与关闭时零新增字段、三家暗牌无损拆解且出牌网络不读暗牌、训练/续训/`make_slim.py`/`q_offline check`/`exploration_audit critic` 端到端、`q_offline compare` 及手算 Spearman/斜率核对、在线 `--critic-calibration` 单进程与双进程 DDP。

### 组件 6b：VRPO（Q-Boosting）接入在线训练（`train/history_model.py`、`train/history_rollout.py`、`train/history_ppo.py`）

- **架构与初始化。** `--vrpo` 在 `HistoryCritic`（平铺 MLP 或 16 槽结构化皆可）上增加候选 Q 头（`--vrpo-q-width`，默认 256），末层零初始化，保证初始时 $Q(s, c) \equiv V(s)$。仅限新开训练线，不影响出牌网络与快照/Botzone 导出。
- **采集与轨迹。** 采集时保存每个学习者决策的全候选行为概率（`cand_probs`，跨更新未完成局自动随行保留，且可与组件四分支学习共存共享概率表）。新增 `SequenceRolloutBuffer.finalize_vrpo`，完全不改现有 GAE 路径（`finalize`）；按局将两队学习者决策按时间先后串成一条轨迹，复用 `train/q_boost.py` 的 `q_boost_advantages`，对对手步自动翻符号并校对两队回报零和。
- **限制与指标。** 只支持 `--snapshot-greedy` 且 `--tribute-policy heuristic`，并拒绝 `--rollout-joint-learner`，其余组合明确报错。打开时额外记录 `vrpo_q_v_abs_diff`。

测试（`tests/test_history_vrpo.py`，10 项全过）：非法配置报错、平铺与结构化 Critic 上初始 $Q \equiv V$、Q 不随动作变化时 `finalize_vrpo` 与同轨迹 GAE 逐项一致、手算同队/对手/终局多步符号（$\lambda = 0$ 与 $\lambda = 1$）、非零和回报报错、概率存储与跨更新保留及与分支学习共存、平铺与结构化 Critic 端到端训练/续训/`make_slim.py`、双进程 DDP 参数同步。

## 2. 新开关一览

### 体检工具的命令行默认值（组件二）

这些只影响体检，不影响训练。都是我定的保守默认值，可以按需要改：

| 参数 | 默认值 | 含义和理由 |
|---|---|---|
| `distribution --near-finish` | 6 | 别家（还没出完的）剩几张以内算“快出完”。6 张以内基本还剩一两手。 |
| `cost --hesitant` | 0.6 | 最高概率低于它算犹豫。 |
| `cost --confident` | 0.9 | 最高概率至少它算确定。 |
| `cost --per-class` | 200 | 每类最多重打多少个起点（0 表示全部）。 |
| `symmetry --per-kind` | 2 | 每副牌每类变换（转座位、换花色、两者都有）各抽几种；0 表示全部 23 种。 |
| `symmetry --tribute-fraction` | 0.5 | 带进贡开局的牌局比例。 |
| 恒等重放的容差 | 1e-6 | 原局和恒等变换重放的概率允许差多少。批大小不同时 float32 最后几位会动，实测差 4e-8。 |

### 张数和接牌预测（组件三）

| 开关 | 作用 | 默认值 | 需要你定的 | 我的建议和理由 |
|---|---|---|---|---|
| `--aux-heads` 加 `rank_count` | 打开张数预测头 | 不加 | 要不要加 | 阶段 0 先加在短对照里看它能不能低于基准损失；它只读决策状态，不改出牌，风险小。 |
| `--aux-heads` 加 `can_beat` | 打开接牌预测头 | 不加 | 要不要加 | 同上。它让打分网络在候选上多学一件事，可能间接影响出牌，所以要和不加的对照比。 |
| `--can-beat-candidates` | 每个决策给几张候选打接牌标签（实际出的那手算一张，其余取概率最高的） | 4 | 数值 | 4 是说明里给的数；标签耗时和它大致成正比，显卡机上如果主机端变慢可以降到 2。可以续训时改。 |
| `--aux-coef`（已有） | 所有辅助头的共同权重 | 0.1（现行配方） | 新头要不要单独权重 | 没有给新头单独加权重，保持和现有头一致；如果看到新头的损失把总损失拉偏，再考虑拆开。 |

### 多候选学习（组件四）

| 开关 | 作用 | 默认值 | 需要你定的 | 我的建议和理由 |
|---|---|---|---|---|
| `--aux-heads` 加 `branch` | 建出 `branch` 输出头 | 不加 | 要不要加 | 只有要做分支学习时才加。 |
| `--branch-points` | 每次更新（每个进程）挑多少个起点；0 关闭 | 0 | 数值 | 阶段 0 先用 8 左右：在这台 CPU 上分支比采集还慢，起点多了会明显拖慢训练；先在显卡机上量出每个起点的耗时再加。打开时必须关掉 `rollout_joint_learner`（现行续训设置开着它，见第 4 节）。 |
| `--branch-candidates` | 每个起点最多试几手 | 4 | 数值 | 说明里给的数。少于 2 报错（至少要有最高分那手和另一手）。 |
| `--branch-confident-share` | 起点里“自信局面”占多少 | 0.2 | 数值 | 计划要“少量抽查高度自信的局面”。五分之一够看出被低估的好牌，又不挤占犹豫局面。随机初始化的模型几乎没有自信局面，这部分名额在早期会空着。 |
| `--branch-coef` | 分支损失的系数 | 0.05 | 数值 | 比现有辅助头的 0.1 再小一半：级数差的平方误差起步约 1 到 4，乘 0.05 后和其他辅助损失同一量级。设为 0 时照样打分支、记指标，但不学。 |
| `--branch-warmup-updates` | 系数从 0 升满用几次更新 | 20 | 数值 | 新头刚开始预测很差，先让它少影响共享表示。 |
| 犹豫的门槛（代码常数 `HESITANT_MARGIN`） | 前两名概率差不超过它算犹豫 | 0.2 | 要不要改成开关 | 先写成常数，免得开关太多；要调再改成开关。 |
| 自信的门槛（`CONFIDENT_TOP`） | 最高概率至少它算自信 | 0.9 | 同上 | 和体检工具“确定”的 0.9 一致，方便对照。 |
| 低概率候选的机会（`RARE_PROBABILITY`） | 最后一个名额换成名单外随机一手的概率 | 0.25 | 同上 | “偶尔抽查一个低概率合法动作”，四个起点里大约一个。 |

### 探索调度（组件五）

| 开关 | 作用 | 默认值 | 需要你定的 | 我的建议和理由 |
|---|---|---|---|---|
| `--entropy-floor` | 明显局面在收紧到位后的熵权重下限；1 为关闭 | 1（关） | 数值 | 阶段 0 先试 0.5：只把明显局面的鼓励减半，不至于一下子把探索收死。必须大于 0。 |
| `--entropy-clear-low` | 最高概率不超过它的局面权重保持 1 | 0.5 | 数值 | 一半以上的概率压在一手牌上才开始算“有首选”。 |
| `--entropy-clear-high` | 最高概率达到它的局面降到下限 | 0.9 | 数值 | 和体检工具的“确定”同一个门槛，方便对照体检结果。 |
| `--entropy-tighten-start` | 累计决策数到这里才开始收紧 | 2 亿 | 数值 | 按现行配方每次更新 65,536 个决策，约第 3,000 次更新；早期保持原强度。短对照实验要按实际长度改小。 |
| `--entropy-tighten-end` | 累计决策数到这里收紧到位 | 10 亿 | 数值 | 约第 15,000 次更新。同上。 |
| `--solo-learner-share` | 只有一席当前模型的新牌桌比例 | 0（关） | 数值 | 先不开；体检工具看到“对历史版本的打法过拟合自己人”的迹象再开，起步 0.1。 |
| `--entropy-relax-period` | 周期性放宽的周期（更新次数）；0 关闭 | 0（关） | 要不要开 | 先不开。要开的话必须同时把 `--entropy-floor` 设到 1 以下，否则报错。 |
| `--entropy-relax-share` | 每个周期放宽的牌桌比例 | 0.2 | 数值 | 五分之一的牌桌保持原强度，足够让被收紧的打法偶尔被重新尝试。 |

### 结构化 Critic、在线校准与 VRPO（组件 6a、6b）

| 开关 | 作用 | 默认值 | 需要你定的 | 我的建议和理由 |
|---|---|---|---|---|
| `--critic-rank-layers` | 16 槽四家 15 点数结构化 Critic 的层数；0 为关闭（沿用平铺 MLP） | 0（关） | 要不要开、层数 | 阶段 0 先用 `eval/q_offline.py compare` 离线对比，过线后再进新线；建议 4 层。 |
| `--critic-rank-width` | 结构化 Critic 每个槽的宽度 | 256 | 数值 | 4 层 × 256 宽 × 8 头约 439 万参数，刚好落在约 450 万参数目标区间。 |
| `--critic-rank-heads` | 结构化 Critic 的注意力头数 | 8 | 数值 | 256 / 8 = 32 维每头，与出牌网络 15 级前端一致。 |
| `--critic-calibration` | 训练每次更新前按剩余手牌分桶记录 Critic 误差（可续训切换） | 关 | 要不要开 | 建议 Borel 2 从第一天就打开，几乎零开销，便于持续观察半残局估值准度。 |
| `--vrpo` | 在线 VRPO（Q-Boosting），加候选 Q 头并按局跨队串链；仅支持 `--snapshot-greedy` 与固定进贡 | 关 | 要不要开 | 先看阶段 0 离线排序相关性与回归斜率，离线过线再开；接好代码不代表默认启用。 |
| `--vrpo-q-width` | VRPO 候选 Q 头的投影宽度 | 256 | 数值 | 保持轻量，避免在数百候选上拖慢学习步。 |

## 3. 实际跑过的检查

开工基线（未改代码，`origin/main` 的 `bcc0c5b`，云端 4 核 Linux，Python 3.13，PyTorch 2.15 CPU 运行）：

- C++：85 个用例全过。
- pytest：1241 通过，272 跳过，4 失败。4 个失败都是 `tests/test_history_candidate_router.py` 的 Triton 显卡用例：PyPI 装的是带显卡支持的 PyTorch，顺带装了 Triton，而这台机器没有显卡驱动。跳过条件只查了 Triton 在不在，没查显卡能不能用。卸掉 Triton（与 CI 用的 CPU 版 PyTorch 一致）后这 4 项变成跳过，其余不变。这是环境问题，代码未改。

组件一之后的完整检查（卸掉 Triton 后）：C++ 全过；pytest 1251 通过，276 跳过，1 失败。失败的是 `tests/test_history_negative_slope.py` 里一个先存档再续训的用例，报“源码身份不一致”：检查跑到一半时我改了 `eval/rerun.py`，源码身份在存档和续训之间变了。改完后单独重跑这个文件和 `tests/test_rerun.py`，全过（20 通过，1 跳过）。

组件二之后的完整检查：全部通过。C++ 全过；pytest 1265 通过，276 跳过，0 失败（比基线多出的通过数是组件一、二的新测试）。

组件三之后的完整检查：全部通过。C++ 85 个用例全过；pytest 1281 通过，276 跳过，0 失败；文档检查 0 个问题。`tests/test_history_config.py` 里固定的续训参数清单加了一个单独的集合 `BOREL2_RESUME_KEYS`（`can_beat_candidates`），原有清单一项没删。

组件四之后的完整检查：全部通过。C++ 85 个用例全过（其中引擎测试覆盖新加的 `row_state` 所在文件）；pytest 1294 通过，276 跳过，0 失败；模糊测试 2 万局 0 失败；文档检查 0 个问题。`BOREL2_RESUME_KEYS` 加了五个分支参数。

组件五之后的完整检查：全部通过。C++ 85 个用例全过；pytest 1305 通过，276 跳过，0 失败；文档检查 0 个问题。`BOREL2_RESUME_KEYS` 又加了八个探索调度参数。

**全部关闭时与改动前逐位相同（直接对照改动前的代码）。** 收尾时写了对照脚本 `scripts/borel2_off_equivalence.py`（测试 `tests/test_borel2_off_equivalence.py`）。把改动前的提交 `bcc0c5b` 单独放在一个目录、编译它自己的引擎扩展，和本分支各跑一次同一个脚本，再比较两份结果。三套小配置，各从头训练 3 次更新，单线程、确定性算法、CPU：

- `tiny`：最简单的模型；
- `live_like`：现行配方的辅助头（`next`、`belief`、`outcome`、`lead`）、回应预测、私有解码器、采集缓存、候选路由器、Critic 的座位身份、分微批、历史版本对手；
- `live_full`：在 `live_like` 上再加每局摘要、私有主干、15 级前端和候选点数读出、按出牌后的手牌打分、历史版本取最高分。

比较的内容：初始和更新后的全部权重（出牌网络和 Critic）；每次更新采集到的观察、候选、实际出牌、概率、暗牌、座位、牌桌号、比赛号、优势和回报；日志里所有不是计时的项；存档里的配置、模型配置、进度、对手池和存档的字段名；两个随机数状态。存下的决策行数 `tiny` 1263、`live_like` 1290、`live_full` 1261，**差异 0 项，最大差值 0**。脚本只排除计时和源码身份类字段，这些每次运行都不同，和训练无关。

**全部打开时在 CPU 上能跑通。** 用 `live_full` 同样的小模型从头训练 3 次更新，张数、接牌、多候选、探索调度（含单席牌桌和周期性放宽）全部打开：正常结束，新指标都在日志里。随机初始化的模型没有自信局面，每次只选到 3 个犹豫起点（4 个名额里留给自信局面的 1 个空着），和设计一致。

**收尾时的完整检查（12 月 16 日，包含组件一到五）：全部通过。** C++ 85 个用例全过（14 组）；pytest 1306 通过，276 跳过，0 失败；两种模糊测试各 2 万局，0 失败；文档检查 0 个问题。和开工基线比：多出的 65 项通过都是新测试；跳过数从 272 变成 276，是卸掉 Triton 后那 4 项 Triton 显卡用例从失败变成跳过（第 8 节第一条），不是新代码跳过了什么。没有跳过、放宽或删除任何已有测试。

**2026 年 12 月 17 日补齐 6a、6b 与在线 `--critic-calibration` 后的完整检查（本机 macOS ARM64，Python 3.12）：**

- **全部关闭逐位对照（对照改动前 `bcc0c5b`）：** 重新用 `scripts/borel2_off_equivalence.py` 对照 `tiny`（1263 行）、`live_like`（1290 行）、`live_full`（1261 行），**差异 0 项，最大差值 0**。
- **全部打开冒烟：** 用 `live_full` 小模型把张数、接牌、多候选、探索调度、16 槽结构化 Critic、在线 VRPO 和在线 `--critic-calibration` 同时全部打开跑 3 次更新，正常结束，所有新指标均为有限值。
- **完整 `./scripts/check.sh`：** C++ 85 个用例全过（0 失败）；独立 Python 规则实现 14 组全过；pytest **1347 通过，253 跳过，0 失败**（含新增的 `test_history_critic_rank.py` 7 项与 `test_history_vrpo.py` 10 项）；两种模糊测试各 2 万局 0 失败；文档检查 285 个 Markdown 文件、247 份报告，0 个问题。`BOREL2_RESUME_KEYS` 新增 `critic_calibration`（`critic_rank_*` 与 `vrpo*` 属架构项，仅新线可用，不进续训改参白名单）。

## 4. 没有验证的路径

云端没有显卡，也没有 `.work/` 和任何真实存档。下面这些都没有跑过：

- **显卡（CUDA）。** 所有新测试只在 CPU 上跑过。云端的 PyTorch 当 CPU 版用（卸掉了 Triton），pytest 里需要显卡或 macOS 的 276 项都跳过了。
- **Triton。** 候选路由器和分页缓存的 Triton 注意力。新辅助头读的是这些路径算出的表示，没在 Triton 下验证。
- **合并推理和分页缓存的显卡路径**（`--batch-snapshot-policies`、`--batch-snapshot-encoder`、`--rollout-paged-cache`、`--rollout-grouped-router`、解码器 KV 缓存、`--rollout-prefill-learner-cache`）。组件三、五不改采集。组件四开着时，学习者那次调用要多取出两个最高概率，这一段在显卡分页缓存下没跑过。分支续局本身只走参考实现，不碰这些路径。
- **`--rollout-joint-learner`。** 现行续训设置开着它。多候选学习（`--branch-points`）与在线 VRPO（`--vrpo`）均明确拒绝它（学习者没有单独的调用，拿不到自己的概率表），所以开其中任一项时必须关掉它。关掉它会让采集慢多少没量过。张数、接牌预测、探索调度、16 槽结构化 Critic 与在线 `--critic-calibration` 可以和它一起开（配置检查通过）。
- **学习阶段的 CUDA 图（`--learner-cuda-graphs`，现行配方没开）。** 它只把 15 级前端和每局摘要两块录成图，新加的头在图外照常计算，没验证。
- **融合 Adam（`--fused-adam`）加上续训时新加的头。** 显卡上的相关测试（`test_history_fused_adam.py`）在云端跳过。
- **`ipc` 多进程后端。** 新功能的双进程测试都用 `gloo`；现行配方用 `ipc`。
- **TF32。** 逐位对照都是 FP32，没在 `--tf32` 下对照过。
- **真实存档。** 组件一、二的工具和组件三到五的续训只在随机初始化的小模型上测过，没加载过 Lemma 或 Theorem 的存档。小模型覆盖了这些结构（每局摘要、15 级前端、路由器等），但没覆盖真实尺寸下的内存和耗时。
- **训练速度。** 接牌标签和分支的耗时只在云端 4 核 CPU 上量过（第 1 节），显卡机上的额外耗时、对每小时有效训练量的影响都不知道。分支续局用参考实现，每走一步都把整局公开记录重新编码一遍，没有缓存，很可能是最大的开销。

## 5. 回来后第一次显卡短检查

在一台有显卡的 Linux 机器上做；Mac 上没有 CUDA 路径。三步都是检查代码，不训练有用的模型；第 2、3 步要占用显卡，用已经批准的机器。下面 `$PY` 是那台机器的 Python，`$OUT` 是一个空目录的绝对路径。

**第 1 步：取分支、编译、跑完整检查。**

```sh
git fetch origin borel2-components && git checkout borel2-components
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$PY
cmake --build build -j
PY=$PY ./scripts/check.sh
```

要看到：全部通过，跳过的项数比云端的 276 少（显卡用例这次会跑）。重点看 `test_history_fused_adam.py`、`test_history_shared_reduce.py`、`test_history_candidate_router.py`，以及这次新加的 `test_rerun.py`、`test_exploration_audit.py`、`test_history_borel2_heads.py`、`test_history_branch.py`、`test_history_exploration.py`、`test_history_critic_rank.py`、`test_history_vrpo.py`、`test_borel2_off_equivalence.py`。

**第 2 步：显卡上全部关闭时与改动前对照。** 改动前的提交 `bcc0c5b` 放在另一个目录，编译它自己的扩展；两边都用本分支的对照脚本。`tiny` 配置没有路由器，不能加这些显卡选项，所以只跑另外两套。

```sh
git worktree add ../borel-base bcc0c5b
(cd ../borel-base && cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$PY && cmake --build build -j)
EQ=$PWD/scripts/borel2_off_equivalence.py
GPU=(--configs live_like,live_full --device cuda
  --set causal_sdpa=true --set rollout_paged_cache=true --set rollout_page_span=true
  --set rollout_batched_attention=true --set rollout_wide_projection=true
  --set batch_snapshot_policies=true --set batch_snapshot_encoder=true
  --set learner_batched_attention=true --set learner_length_groups=2
  --set rollout_triton_paged_attention=true --set rollout_decoder_kv_cache=true
  --set rollout_compact_snapshot_kv=true --set rollout_snapshot_decoder_kv_cache=true
  --set candidate_router_triton=true --set rollout_joint_learner=true
  --set rollout_grouped_router=true --set rollout_prefill_learner_cache=true
  --set fused_adam=true --set tf32=true)
(cd ../borel-base && PYTHONPATH=python:oracle:. $PY $EQ dump $OUT/old.pkl --run-dir $OUT/runs-old "${GPU[@]}")
PYTHONPATH=python:oracle:. $PY $EQ dump $OUT/new.pkl --run-dir $OUT/runs-new "${GPU[@]}"
PYTHONPATH=python:oracle:. $PY $EQ dump $OUT/new2.pkl --run-dir $OUT/runs-new2 "${GPU[@]}"
$PY $EQ compare $OUT/new.pkl $OUT/new2.pkl
$PY $EQ compare $OUT/old.pkl $OUT/new.pkl
```

怎么看：第一个 `compare` 是同一份代码跑两次。它的 `differences` 为空，说明这些显卡路径可以逐位复现；这时第二个 `compare`（改动前对本分支）也必须为空，不为空就说明本分支在全部关闭时改变了显卡上的行为，先不要用这个分支续训。若第一个已经不为空（有的显卡算子不保证逐位相同），就看两次输出的 `largest_gaps`：第二个的最大差应与第一个在同一量级。若脚本因为某个算子没有确定性实现而停下，去掉相关的 `--set` 再跑，记下去掉了哪项。这组显卡选项在云端只过了配置检查。

**第 3 步：新开关在显卡上的冒烟。** 同样的小模型从头训练 3 次更新，一次全部新开关关闭、一次全部打开，其余选项和现行配方一样（只把 `rollout_joint_learner` 去掉，因为多候选学习不支持它）。参数已在云端 CPU 上验证过能跑通（不含显卡选项）。

```sh
SMOKE=(--device cuda --updates 3 --seed 7 --width 32 --layers 1 --heads 4 --num-envs 4
  --steps-per-update 90 --epochs 2 --minibatch-matches 2 --microbatch-matches 1 --snapshot-updates 1
  --aux-coef 0.1 --response-mode auxiliary --response-coef 0.1 --private-decoder-layers 1
  --round-summary-tokens 4 --round-summary-layers 1 --private-obs-mode full
  --private-hidden 64 --private-layers 1 --trunk-hidden 64
  --private-rank-layers 1 --private-rank-width 32 --private-rank-heads 4 --candidate-rank-readout
  --negative-slope 0.01 --hidden-norm --candidate-afterstate --critic-seat-identity
  --candidate-router-rounds 1 --candidate-router-width 32 --candidate-router-heads 4
  --candidate-router-slots 4 --learner-chosen-response --snapshot-greedy --rollout-kv-cache
  --causal-sdpa --rollout-paged-cache --rollout-page-span --rollout-batched-attention
  --rollout-wide-projection --batch-snapshot-policies --batch-snapshot-encoder
  --learner-batched-attention --learner-length-groups 2 --rollout-triton-paged-attention
  --rollout-decoder-kv-cache --rollout-compact-snapshot-kv --rollout-snapshot-decoder-kv-cache
  --candidate-router-triton --rollout-grouped-router --rollout-prefill-learner-cache
  --fused-adam --tf32)
NEW=(--aux-heads next,belief,outcome,lead,rank_count,can_beat,branch --can-beat-candidates 4
  --branch-points 4 --branch-warmup-updates 1
  --entropy-floor 0.5 --entropy-tighten-start 0 --entropy-tighten-end 1000
  --entropy-relax-period 2 --solo-learner-share 0.1
  --critic-rank-layers 1 --critic-rank-width 32 --critic-rank-heads 4
  --vrpo --vrpo-q-width 32 --critic-calibration)
PYTHONPATH=python:oracle:. $PY -m train.history_ppo --output $OUT/smoke-off "${SMOKE[@]}" --aux-heads next,belief,outcome,lead
PYTHONPATH=python:oracle:. $PY -m train.history_ppo --output $OUT/smoke-on "${SMOKE[@]}" "${NEW[@]}"
```

要看到：两次都正常结束。`smoke-on/metrics.jsonl` 里有 `rank_count_*`、`can_beat_*`、`branch_*`、`entropy_weighted`、`entropy_stage`、`vrpo_q_v_abs_diff`、`critic_calibration`，以及每次更新的 `branch`（起点数、分支数、续局步数、秒数）。耗时对比看两次的 `collect_seconds`、`learn_seconds` 和 `branch.seconds`；这么小的模型只能说明路径通不通，不能代表真实尺寸的开销。

接着做一次真实尺寸的耗时测量，再决定阶段 0 的短对照怎么开（第 6 节第 7 步）。这需要占用训练显卡，要你另外批准。

## 6. 阶段 0 的建议顺序和命令

〔计划·未执行〕顺序按 [12 月 14 日的优先级](borel2-exploration-2026-12-14.md)：先在已有存档上体检，再存重打起点、比较两类续局，最后才是短对照训练。下面的命令一条都没有执行过；存档路径是占位，耗时没有写，因为没有在真实存档上量过。“续局”指从某个起点打到本局结束的一次重打。

第 1 到 6 步只读存档、不训练。先在 Mac 上把每条命令的场数改小（例如 `--matches 4`、`--deals 4`）各跑一次，确认能读存档、输出正常；正式数量放到批准的算力上跑。Mac 上用 `--device cpu --threads 2`，并且遵守 2 个 CPU 进程加 1 个 MPS 进程的总上限。第 7 步是训练，要你另外批准算力。

```sh
export PY=<Python> PYTHONPATH=python:oracle:.
LEMMA_EARLY=<早期 Lemma 精简存档>    # 用 scripts/make_slim.py 做的精简副本，保留了 Critic
LEMMA_MID=<中期 Lemma 精简存档>
LEMMA_LATE=<最新 Lemma 精简存档>
OUT=<输出目录>
DEV=(--device cuda --threads 2)     # Mac 上改成 --device cpu --threads 2
```

**第 1 步：概率分布，早、中、晚三个存档。** 不续局。每个存档最多 600 局（200 场，每场最多 3 局）。

```sh
for pair in early:$LEMMA_EARLY mid:$LEMMA_MID late:$LEMMA_LATE; do
  tag=${pair%%:*}; ckpt=${pair#*:}
  $PY -m eval.exploration_audit distribution "${DEV[@]}" --output $OUT/distribution-$tag.json \
    --seat $ckpt:sample --seat $ckpt:sample --seat $ckpt:sample --seat $ckpt:sample \
    --matches 200 --max-rounds 3
done
```

**第 2 步：对称性，最新存档。** 不续局。64 副牌，每副 1 次原局、1 次恒等重放、6 种变换重放，共 512 局整局重放。退出码 1 表示变换自检没过，这时先查原因，不看结果。

```sh
$PY -m eval.exploration_audit symmetry "${DEV[@]}" --checkpoint $LEMMA_LATE --deals 64 \
  --output $OUT/symmetry-late.json
```

**第 3 步：Critic 准不准，早、中、晚三个存档。** 不续局。每个存档最多 600 局。

```sh
for pair in early:$LEMMA_EARLY mid:$LEMMA_MID late:$LEMMA_LATE; do
  tag=${pair%%:*}; ckpt=${pair#*:}
  $PY -m eval.exploration_audit critic "${DEV[@]}" --checkpoint $ckpt --matches 200 --max-rounds 3 \
    --output $OUT/critic-$tag.json
done
```

**第 4 步：存重打起点。** 按训练时的座位规则：当前模型按概率抽，历史版本取最高分；这里让 0、2 座是最新存档，1、3 座是中期存档。目标约 2,000 个起点。起点数约等于 `--point-rate` 乘以模型决策数；先跑 4 场，看输出里的 `points`，再按比例定正式场数 `M`。`record` 只打原局，不续局；`check` 把每个起点用原来的随机数重打到本局结束，核对和原局一致，约 2,000 次续局，退出码 1 表示有起点对不上。

```sh
SEATS=(--seat $LEMMA_LATE:sample --seat $LEMMA_MID:greedy --seat $LEMMA_LATE:sample --seat $LEMMA_MID:greedy)
$PY -m eval.rerun record "${DEV[@]}" "${SEATS[@]}" --matches 4 --max-rounds 3 --output $OUT/points-probe.pkl
$PY -m eval.rerun record "${DEV[@]}" "${SEATS[@]}" --matches M --max-rounds 3 --output $OUT/points.pkl
$PY -m eval.rerun check "${DEV[@]}" --points $OUT/points.pkl --output $OUT/points-check.json
```

**第 5 步：抽样的代价。** 犹豫、确定、随机三类各最多 200 个起点（只取按概率抽的座位），每个起点抽中那手和最高分那手各打一次，两手相同时只打一次：最多 1,200 次续局。

```sh
$PY -m eval.exploration_audit cost "${DEV[@]}" --points $OUT/points.pkl --output $OUT/cost.json
```

**第 6 步：两类续局，分开存。**

- 换几种出法、各确定性打完一次（字段以 `greedy_` 开头）：2,000 个起点，每个最多 4 手，最多 8,000 次续局。
- 固定一手、按原座位规则反复抽样（字段以 `resample_` 开头）：另存一份约 500 个起点的文件（换个种子，场数按第 4 步的比例取四分之一，记作 `M4`），实际出的那手和最高分那手各重打 16 次，共 16,000 次续局。

```sh
$PY -m eval.rerun expand "${DEV[@]}" --points $OUT/points.pkl --candidates 4 --output $OUT/expand.json
$PY -m eval.rerun record "${DEV[@]}" "${SEATS[@]}" --matches M4 --max-rounds 3 --seed 20261217 \
  --output $OUT/points-resample.pkl
$PY -m eval.rerun resample "${DEV[@]}" --points $OUT/points-resample.pkl --choice chosen --reruns 16 \
  --output $OUT/resample-chosen.json
$PY -m eval.rerun resample "${DEV[@]}" --points $OUT/points-resample.pkl --choice top --reruns 16 \
  --output $OUT/resample-top.json
```

第 1 到 6 步合计：约 2,000 + 1,200 + 8,000 + 16,000 = 27,200 次续局，另外第 1、3 步各打最多 1,800 局原局，第 2 步 512 局整局重放，这些都不是续局。

**第 6b 步：离线对比新旧 Critic 与不同 GAE λ（组件 6a）。** 用 `eval/q_offline.py collect` 采集训练/验证/带重打真值的测试集（`--greedy-probability 0.5` 对应现行训练座位规则），再在同一批数据上用 `compare` 同时对比存档原 Critic、重训平铺 MLP 和 16 槽结构化 Critic（4 层 × 256 宽 × 8 头，约 439 万参数）以及不同 GAE λ，核对组内方差、对重打均值的回归斜率和 Spearman 排序相关性：

```sh
$PY -m eval.q_offline collect "${DEV[@]}" --checkpoint $LEMMA_LATE --split train \
  --greedy-probability 0.5 --rounds 4000 --point-rate 0.0 --output $OUT/q-train.pkl
$PY -m eval.q_offline collect "${DEV[@]}" --checkpoint $LEMMA_LATE --split val \
  --greedy-probability 0.5 --rounds 400 --point-rate 0.0 --output $OUT/q-val.pkl
$PY -m eval.q_offline collect "${DEV[@]}" --checkpoint $LEMMA_LATE --split test \
  --greedy-probability 0.5 --rounds 400 --point-rate 0.1 --truth-rollouts 48 --output $OUT/q-test.pkl
$PY -m eval.q_offline compare --train $OUT/q-train.pkl --val $OUT/q-val.pkl --test $OUT/q-test.pkl \
  --lambdas 0.5,0.8,0.9,0.95,1.0 --critic-rank-layers 4 --critic-rank-width 256 --critic-rank-heads 8 \
  --output $OUT/critic-compare.json
```

**第 7 步：短对照训练（要你另外批准算力）。** 从 Lemma 完整存档的一份副本续训到新目录，不碰正在训练的目录。每条臂都在现有续训启动参数（[TRAINING.md](../TRAINING.md#continuation-settings-from-december-12) 的 `resume_speed`）后面加下列参数。`N` 是短对照的更新次数，由你定。

```sh
LEMMA_FULL=<Lemma 完整存档副本>
U0=<该存档的更新号>
D0=$($PY -c "import sys; from train.ckpt import load_checkpoint; print(load_checkpoint(sys.argv[1], 'cpu')['progress']['decisions'])" $LEMMA_FULL)
BASE=(--resume $LEMMA_FULL --allow-engine-change --updates $((U0 + N)))
arm0=("${BASE[@]}" --output <新目录>/arm0)                      # 对照：不开新开关
armA=("${BASE[@]}" --output <新目录>/armA                       # 张数和接牌预测
  --resume-set aux_heads=next,belief,outcome,lead,rank_count,can_beat)
armB=("${BASE[@]}" --output <新目录>/armB                       # 多候选学习
  --resume-set aux_heads=next,belief,outcome,lead,branch
  --resume-set branch_points=8 --resume-set rollout_joint_learner=false)
armC=("${BASE[@]}" --output <新目录>/armC                       # 探索调度：N 次更新内从不收紧到收紧到位
  --resume-set entropy_floor=0.5
  --resume-set entropy_tighten_start=$D0 --resume-set entropy_tighten_end=$((D0 + N * 65536)))
```

注意：

- 只有臂 B 产生续局：每次更新 8 个进程各 8 个起点、每点最多 4 手，最多 256 次续局，`N` 次更新最多 `256 × N` 次。
- 臂 B 同时关掉了 `rollout_joint_learner`，比速度时要把这一项算进去；需要分开的话，再加一条只关它的对照臂。
- 臂 C 必须像上面那样按存档里已有的决策数设收紧区间。Lemma 已经训练了二十多亿个决策，超过默认的 10 亿，不改的话从第一次更新起就收紧到位。
- 新头只能按 `next, belief, outcome, lead, rank_count, can_beat, branch` 的顺序往后加。臂 B 跳过了张数和接牌两个头，那条线以后就不能再加它们，所以短对照只用副本。
- 阶段 0 用什么门槛判断能不能进下一步，12 月 14 日的计划没有定，这里也没有编。

## 7. 引擎指纹

**引擎指纹变了。** 组件四在 `cpp/include/gd/env.h` 和 `cpp/src/env.cpp` 里给 `VecEnv` 加了只读接口 `row_state`（返回待决策牌局的副本），这两个文件在引擎指纹里，所以从这个分支起引擎指纹和 Borel 1 存档记录的不同。组件一到三没有改引擎文件；组件三的接牌标签写在 `python/bindings.cpp`，它不在引擎指纹里，只改源码身份。

**续训 Borel 1 的存档要加：** `--allow-engine-change`。引擎指纹不同要它；它已经包含 `--allow-source-change`，源码身份不同也一并放行，不用再写一遍。续训后的存档会记下这次放行（`engine_changed`）。只读存档的评测和第 6 节的体检工具不需要这个参数。

**为什么规则没变：** 新接口只读，返回一份拷贝，不改任何牌局状态、随机数或缓冲区；出牌、进贡、计分、发牌的代码一行没动。验证：C++ 引擎测试、与独立 Python 规则实现的交叉检查都通过；`tests/test_history_branch.py` 里同种子的两个环境一个每步都导出、一个不导出，150 步内观察、候选、暗牌、公开事件和每局结果完全相同。

## 8. 发现的现有缺陷

- Triton 测试的跳过条件只看 Triton 是否已安装，不看显卡是否可用（见第 3 节）。没有改，只记录。
- CPU 多线程训练不能逐位复现。这台 4 核 CPU 上，同一份代码、同一种子连跑两次，第一次更新后权重的最后几位就不同；单线程加确定性算法才逐位一致。原因是多线程归约的先后顺序，改动前就这样，和本分支无关。所有逐位测试和第 3 节的对照都在单线程下做；显卡上能不能逐位复现，要先用第 5 节第 2 步的同代码对照确认。没有改。
- `MatchState.serialize()` 是把整个结构体按字节拷出来，结构体里的填充字节也带上了。两个内容完全相同的局面，序列化出来的字节可能在填充处不同（组件二实测碰到过）。现有测试只拿同一个对象前后比，不受影响；体检工具改成逐项比较（局面指纹、手牌、已出的牌、名次、进贡记录）。引擎没有改。

## 9. 提交记录

| 组件 | 提交 | 说明 |
|---|---|---|
| 一 | `ed32cf0` | 重打工具；CI 通过 |
| 二 | `46e6f6a` | 体检工具；CI 通过 |
| 三 | `ecba824` | 张数和接牌预测；CI 通过 |
| 四 | `345e8ae` | 多候选学习；CI 通过 |
| 五 | `eec1cf9` | 探索调度；CI 通过 |
| 收尾（12 月 16 日） | `5e3ed86`、`7b2edff` | 全部关闭的逐位对照脚本、组件一到五交接清单；CI 通过 |
| 6a、6b 与在线校准（12 月 17 日） | 本次提交 | 16 槽结构化 Critic + `q_offline compare`、在线 VRPO、在线 `--critic-calibration`、测试与文档更新 |

CI 结果都在 GitHub 的 Actions 页面（分支 `borel2-components`）。
