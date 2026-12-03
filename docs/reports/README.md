# 实验报告索引

这里是每次实验、测量、故障和计划的记录，一篇报告一个 Markdown 文件，按写作当时的样子保存。本索引按问题分节，每节新的在前，每篇只出现一次。叫法不懂的查 [术语对照表](../GLOSSARY.md)，项目现状看 [STATUS](../STATUS.md)。整理于 2026-11-29（多伦多时间）。

## 先看这几篇

| 想知道 | 看哪篇 |
|---|---|
| 现在多强 | [u16740 最新评测](greedy-fresh-u16740-2026-12-03.md) · [棋力汇总](strength-summary-2026-11-29.md) |
| 现在在跑什么 | [带着 11 月 30 日的改动从头训练](greedy-fresh-run-2026-11-30.md)（启动记录），上一轮是[完整出法那轮](full-actions-run-2026-11-29.md)，配方来自[新配方](from-scratch-run-2026-11-27.md) |
| 和 DanLM 差在哪 | [五项检查](gap-diagnostics-2026-11-27.md)、[读牌局加单步重打](decision-replay-review-2026-11-29.md) |

## 标签是什么意思

| 标签 | 意思 |
|---|---|
| 〔现行〕 | 关于这个问题，目前仍以它为准 |
| 〔历史〕 | 写的时候成立，后来情况变了或有了更新的数字，没有被推翻 |
| 〔负结果〕 | 试过或测过，没有帮助，或没有建立预期的收益；保留，避免重做 |
| 〔已被取代 → 某篇〕 | 看箭头指的那篇；计划执行完、被推翻或被更好的测量替换都算 |
| 〔计划·未执行〕 | 没有跑完，不是结果 |

**注意**：计划不是结果，也不是启动许可；有日期的报告证明不了今天的代码或正在跑的作业；9–10 月多数报告提到的 `.work/` 产物在这台机器上已经没有了，11 月 29 日删掉的脚本用 `git show 767f7f9:<path>` 看。

## 1. 棋力与牌局复盘

从 [2026-11-29 棋力汇总](strength-summary-2026-11-29.md) 开始；48 亿决策以前的点和搜索增益看 [10 月汇总](strength-summary-2026-10-04.md)。分数都是每局净级差，正数表示我们赢；不同牌集的分数只能粗略比较。

### 12 月：当前训练线

- 2026-12-03 · [第一顺、开局和新旧存档的同牌选择](first-straight-and-checkpoints-2026-12-03.md) · 〔现行〕 — 面对第一顺，有炸时 DanLM 比 u16740 多炸 1.0 个百分点，区间跨零；旧主线替选 160 个后半局领出，平均多赢 0.150 级 [0.019, 0.291]。

- 2026-12-03 · [u16740 对 DanLM：顺子该不该领，下家第一拍值多少](u16740-straight-leads-2026-12-03.md) · 〔现行〕 — 160 个后半局领出重打 960 次。换领法有 18 手改变赢家；只换下家第一拍，有 3 手反转哪种领法更好。跨局识别收益待测。

- 2026-12-03 · [u16740 与旧主线 u195450 直接对打](h2h-u16740-u195450-2026-12-03.md) · 〔现行〕 — 4,000 副复式、不进贡，旧主线用它训练时的出法：u16740 每局多赢 0.145 级 [0.109, 0.181]；旧主线被迫用今天出法时为 +0.338。
- 2026-12-03 · [11 月 30 日训练线第二段 u16740 棋力评测](greedy-fresh-u16740-2026-12-03.md) · 〔现行〕 — 10.97 亿决策，对 DanLM 每局 −0.056 级 [−0.091, −0.018]，胜率 48.64%；较同线 u8809 多赢 0.163 级 [0.118, 0.212]。第二段 23525 运行正常。
- 2026-12-02 · [11 月 30 日训练线第一段终点 u8809 棋力评测](greedy-fresh-u8809-2026-12-02.md) · 〔历史〕 — 5.77 亿决策，对 DanLM 每局 −0.219 级，胜率 46.05%；较同线 u5332 多赢 0.129 级 [0.081, 0.176]。首段正常结束，23525 已自动续交。

### 11 月 17–29 日：三条训练线的比较，差距在哪里

- 2026-11-29 · [对最强公开模型的棋力汇总（2026-11-29，README 图的数据）](strength-summary-2026-11-29.md) · 〔现行〕 — 对 DanLM：旧主线最好 −0.131（u195450），加宽版（旧报告里叫“大模型”）−0.476（u35588），新配方 −0.276（u7316，4.8 亿决策）；新配方达到同样棋力约只用旧主线十分之一的决策数。
- 2026-11-29 · [约 3 亿训练决策时，新配方与旧主线同牌评测](main-new-efficiency-2026-11-29.md) · 〔现行〕 — 约 3 亿决策时同打 384 副：新配方 −0.490，旧主线 −1.990，逐副差 +1.50 级 [+1.34, +1.66]。
- 2026-11-29 · [三个模型最强存档：读牌局，再用“只改一步重打”检验（2026-11-29）](decision-replay-review-2026-11-29.md) · 〔现行〕 — 约 4.7 万次“只换一手重打”：三个模型共同的弱点是后半局领出时选哪种牌型（每次 +0.107 级），照 DanLM 的炸法改没有好处。
- 2026-11-29 · [三条 Transformer 训练线的实战复盘（2026-11-29）](checkpoint-game-review-2026-11-29.md) · 〔现行〕 — 重打 575 局与历史评测吻合，复盘三个具体失误；另用 384 副牌检验“能走就走”，三个模型都没有变好（−0.007 到 −0.012 级）。
- 2026-11-27 · [对 DanLM 的差距出在哪里：五项检查和一次三方讨论（2026-11-27）](gap-diagnostics-2026-11-27.md) · 〔现行〕 — 评测做法合计最多造成 0.06 级偏差；差距是整体牌力，前半局和收尾各丢 0.2–0.3 级；训练里按概率出牌的旧存档比取最高分时弱 0.33–0.37 级。
- 2026-11-27 · [旧主线为什么不再变强：两项诊断（2026-11-27）](plateau-diagnostics-2026-11-27.md) · 〔现行〕 — 旧主线停滞不是因为“学僵”或“兜圈子”；加宽版打分最后一层 1,024 个单元约 980 个从不响应（新配方已修好，见 from-scratch-run 第 10.1 节）。
- 2026-11-27 · [大模型 23.3 亿决策的对比（2026-11-27）](large-vs-old-2332M-2026-11-27.md) · 〔现行〕 — 加宽版 u35588（23.3 亿决策）为 −0.476：比同决策量的旧主线高 0.391 级，按同样显卡时间高 0.239 级；终点 u36000 没有评测。
- 2026-11-25 · [大模型 17.3 亿决策的加测（2026-11-25）](large-vs-old-1734M-2026-11-25.md) · 〔历史〕 — 加宽版 17.3 亿决策为 −0.766，比差不多同决策量的旧主线高 0.43–0.46 级。
- 2026-11-23 · [大模型 13 亿决策对旧主线的第一次对比评测（2026-11-23）](large-vs-old-1300M-2026-11-23.md) · 〔历史〕 — 加宽版第一次对比：13 亿决策为 −1.009，比同决策量旧主线高 0.36–0.38 级；换掉前几局，出牌概率变化约为旧主线的 8 倍，是否更强不知道。
- 2026-11-17 · [主线 u234993 对 DanLM 的配对评测（2026-11-17）](main-u234993-danlm-2026-11-17.md) · 〔现行〕 — 旧主线最新存档 u234993 为 −0.154，比 u195450 低 0.023 级：多练 26 亿决策没有进步。

### 10 月 30 日–11 月 12 日：旧主线从进步到停滞

- 2026-11-12 · [Main u195450 versus u184140 on 20,000 reused DanLM deals — November 12, 2026](main-u195450-danlm-2026-11-12.md) · 〔现行〕 — 旧主线 u195450 为 −0.131（20,000 副），比 u184140 高 0.072 级，是本项目测过的最强存档。
- 2026-11-10 · [Main u184140 versus DanLM — November 10, 2026](main-u184140-danlm-2026-11-10.md) · 〔已被取代 → [2 万副新牌复测](main-danlm-fresh-20000-2026-11-10.md)〕 — 重复使用的 4,000 副牌上，u184140 比 u155248 高 0.021 级，分不出。
- 2026-11-10 · [Main u184140 versus u155248 on 20,000 fresh DanLM deals — November 10, 2026](main-danlm-fresh-20000-2026-11-10.md) · 〔历史〕 — 2 万副新牌上 u184140 与 u155248 持平（差 +0.003 级），两者都约 −0.205。
- 2026-11-08 · [Main strength curve — November 8, 2026](main-curve-2026-11-08.md) · 〔历史〕 — 四个存档打同一批牌：u111202 到 u130076 进步 0.068 级，u130076 到 u155248（多练 16.5 亿决策）没有可测进步。
- 2026-11-08 · [Main u155248 versus DanLM — November 8, 2026](main-u155248-danlm-2026-11-08.md) · 〔历史〕 — u155248 为 −0.196 [−0.232, −0.159]，比 u111202 强。
- 2026-11-04 · [Main and league endpoints versus DanLM — November 4, 2026](main-league-danlm-2026-11-04.md) · 〔历史〕 — 旧主线 u111202 为 −0.256；两种对手池的终点为 −0.283 和 −0.253，三者互相分不出。
- 2026-11-04 · [League u130000 paired evaluation — November 4, 2026](league-u130000-paired-2026-11-04.md) · 〔历史〕 — u130000 时两种对手池直接对打：筛选池净多 0.045 级 [−0.006, +0.096]，区间跨零，分不出（表里的 +0.090 是同一差距算了两遍）。
- 2026-10-30 · [Main-lineage u99200 versus DanLM (October 30, 2026)](u99200-danlm-eval-2026-10-30.md) · 〔历史〕 — u99200 为 −0.257，比 u86800 高 0.091 级。

### 10 月 3–20 日：早期棋力、评测工具、打法观察

- 2026-10-20 · [Shared eval baseline: m7, u86800, avg4 (October 20, 2026)](eval-baseline-avg4-2026-10-20.md) · 〔现行〕 — 把 u86800 附近四个存档的权重取平均，在新牌上确认 +0.096 级 [+0.051, +0.140]；只用于评测，不能拿来续训。
- 2026-10-20 · [DanLM on Linux / Velocity: feasibility (October 20, 2026)](danlm-linux-velocity-2026-10-20.md) · 〔现行〕 — DanLM 只有 Mac 版程序，作者不提供 Linux 版，所以对 DanLM 的评测只能在 Mac 上跑。
- 2026-10-18 · [Paired DanLM rerun: u86800, m7 and a four-checkpoint average (October 18, 2026)](paired-eval-mac-2026-10-18.md) · 〔历史〕 — 四存档平均比 u86800 高 0.097 级；u86800 与 m7 分不出。
- 2026-10-18 · [Paired per-deal evaluation, exclusion audit and checkpoint averaging (October 18, 2026)](paired-eval-checkpoint-average-2026-10-18.md) · 〔历史〕 — 做好逐副记录、逐副配对比较和权重平均三个工具；只在随机权重上测试，没有棋力数字。
- 2026-10-06 · [对 DanLM 的对局复盘：主线学到了什么、还差什么（2026-10-06）](danlm-game-review-2026-10-06.md) · 〔历史〕 — 看 m3 的牌局：炸弹时机已接近 DanLM；短板是手牌结构、残局和固定的进贡规则。
- 2026-10-06 · [主线 Transformer 打法演变（2026-10-06）](style-evolution-2026-10-06.md) · 〔历史〕 — 从 u675 到 m2 对 B11 由 −0.49 到 +1.58 级：学会把炸弹留到残局、给快走完的队友让路。
- 2026-10-04 · [Strength against DanLM, summary (October 4, 2026, updated with u20264, the October 5 search curve, m1 and m2 on October 6, m3 and m4 on October 8, m5 to m7 on October 12)](strength-summary-2026-10-04.md) · 〔现行〕 — 到 m7（−0.334）为止的全部对 DanLM 数字、搜索增益和参数量对比；之后的点看 11 月 29 日汇总。
- 2026-10-03 · [OpenGuanDan ladder: u9989 against the 1st competition bots](ogd-ladder-u9989-2026-10-03.md) · 〔历史〕 — u9989 打 16 个比赛机器人：输给 1 个（25%），对 3 个略占上风（55–60%），明显胜过其余 12 个（84–100%）。
- 2026-09-29 · [主线终点怎么打牌：u2623 对 B11 与 u0844 的打法统计（2026-09-29）](history-play-style-2026-09-29.md) · 〔历史〕 — u2623 与 B11 的打法差别：领更大的单张、更省炸弹，炸队友的比例 0.3% 对 1.2%。

## 2. 训练运行与配方

现在在跑什么看 [11 月 30 日的从头训练](greedy-fresh-run-2026-11-30.md)，配方从哪来看 [新配方](from-scratch-run-2026-11-27.md)；实时状态以 [STATUS](../STATUS.md) 和服务器为准。

### 11 月：新配方、加宽版、旧主线收尾

- 2026-11-30 · [带着 11 月 30 日的改动从头训练（2026-11-30 启动记录）](greedy-fresh-run-2026-11-30.md) · 〔现行〕 — 启动记录，还没有评测结果：配置同完整出法那轮，从第一步起多开两个开关（旧存档座位出最高分的牌、新的打分方式）；作业 23470 在 11 月 30 日 23:31 开跑，每次更新 9.6 秒；12 月 1 日第一次评测 u5208（3.41 亿决策）：对 DanLM 每局 −0.359 级 [−0.396, −0.321]，4,000 副；当天同步卡过一次 20 分钟，作业没有停。
- 2026-11-29 · [用完整出法集合从头训练（2026-11-29 启动记录）](full-actions-run-2026-11-29.md) · 〔历史〕 — 启动记录，还没有评测结果：配置同 11 月 27 日那轮，换成全部合法出法；11 月 30 日改为“下一墩谁领出”的预测从第一步就带，作业 23393 顶替 23390 排队，牌主定为崭新的开始，不再和以前的存档比；11 月 30 日 01:21 启动，08:04 因向主目录同步卡住停下，保住 2,334 次更新（1.53 亿决策），原因查到是同节点别的用户的作业拖慢了“打开主目录文件”，不是我们的改动；改了同步后 13:56 重新提交为作业 23440，排队中；当晚牌主决定带着当天的改动从头再练，23440 取消，这一轮停在 2,334 次更新，没有评测，存档保留。
- 2026-11-27 · [新一次从头训练：修掉不响应的单元，并把需要训练才能验证的改动一起放进去（2026-11-27）](from-scratch-run-2026-11-27.md) · 〔现行〕 — 六个开关一起从头训：3 亿决策 −0.440，4.8 亿 −0.276；打分层不响应的单元基本修好，读公共历史的三层没有改善。第二段因存储同步卡住而中断，续跑已取消，存档 u7316 保留。
- 2026-11-18 · [大模型新血统：加宽决策路径的实现方案（2026-11-18）](large-decision-trunk-plan-2026-11-18.md) · 〔历史〕 — 658 万参数加宽版的方案和运行记录；文首“棋力未测”已过时，11 月 26 日训完（u36000），结果见第 1 节；提速调查也在此收尾（不做大改动）。
- 2026-11-17 · [多层序列解码器、记牌器输入裁剪与最近邻对对手池实现及预检（2026-11-17）](sequence-decoder-nearest-pair-2026-11-17.md) · 〔计划·未执行〕 — 多层历史解码器和“合并最近邻”对手池已写好并通过检查，但没有训练：11 月 20 日放弃，改做加宽版。
- 2026-11-08 · [Main next-on / filtered continuation — November 8, 2026](main-filtered-next-on-2026-11-08.md) · 〔历史〕 — 旧主线从 u155773 起换成按强度和打法筛选的对手池；之后到 u195450 有进步，再往后停滞。
- 2026-11-04 · [Main bounded resume — November 4, 2026](main-bounded-resume-2026-11-04.md) · 〔历史〕 — 旧主线从 u111202 在 Velocity 上恢复训练，并改成每 12 小时一段自动续跑。
- 2026-11-04 · [Next-coefficient endpoint evaluation — November 4, 2026](next-coef-paired-2026-11-04.md) · 〔历史〕 — 四种“预测下一手”任务的权重：只有完全关掉的那组区间整体高于起点（+0.089 级 [+0.038, +0.139]），四组互相分不出。
- 2026-11-03 · [Velocity league continuation — November 3, 2026](league-resume-2026-11-03.md) · 〔历史〕 — 两种对手池的对比实验恢复并训到 u130000；比较结果见第 1 节两篇 11 月 4 日报告。

### 10 月：辅助任务、学习率、集群运行

- 2026-10-25 · [Velocity NFS relief: node-local env and GPU allocation (October 25–26, 2026)](velocity-nfs-staging-2026-10-25.md) · 〔现行〕 — Velocity 的 /home 读小文件很慢（import numpy 要 18 秒），作业必须从节点本地内存盘运行。
- 2026-10-20 · [Train-time `next_coef` knob (2026-10-20)](next-coef-knob-2026-10-20.md) · 〔历史〕 — 给“预测下一手”任务单独加了权重开关；训练结果见 11 月 4 日报告。
- 2026-10-20 · [Aux-loss balance screen: next vs PPO on real minibatches (2026-10-20)](aux-loss-balance-screen-2026-10-20.md) · 〔历史〕 — 四批真实数据上，“预测下一手”对读历史部分的梯度是出牌目标的 25–119 倍，四批里三批方向相反。
- 2026-10-06 · [主线长跑指标复核（2026-10-06）](training-review-2026-10-06.md) · 〔历史〕 — 主线 21.8 亿决策时的快照：训练稳定、仍在进步。
- 2026-10-04 · [Learning-rate decay and weight averaging (October 3-4, 2026)](lr-decay-weight-avg-2026-10-04.md) · 〔历史〕 — 多练一晚 u20264 到 −1.356；降学习率内部 +0.05、对 DanLM 几乎没差，权重平均收益小。
- 2026-10-02 · [Auxiliary heads on the history encoder (October 2, 2026)](aux-heads-2026-10-02.md) · 〔历史〕 — 加三个辅助任务后 u15094 为 −1.558，比对照高 0.077 级（只有一个种子），予以保留。

### 9 月 27–29 日：第一代 Transformer 的长跑与筛查

- 2026-09-29 · [主线续训 8 小时（快照合批 + 显存修剪）与 256 副牌评估（2026-09-29）](history-longrun-batched-2026-09-29.md) · 〔历史〕 — 主线练到 1.72 亿决策（u2623），与 B11 打平或略强。
- 2026-09-28 · [大模型通宵训练：1,024 桌 × 7.3 小时（2026-09-28）](history-overnight-large-2026-09-28.md) · 〔历史〕 — 这里的“大模型”是旧主线最开头的第一次长跑（4,420 万决策），不是 11 月的加宽版：对 B11 −0.36、对 M1 +0.87，当时最强的 Transformer。
- 2026-09-27 · [T7 results: shared versus explicit opponent-response connection](history-response-results-2026-09-27.md) · 〔历史〕 — 把“预测对手如何应对”当辅助任务约 +0.3 级；把预测直接喂给出牌打分没有更好。
- 2026-09-27 · [容量 × 对手池 2×2（熵系数 0.03 配方）](history-factorial-2026-09-27.md) · 〔负结果〕 — 只练 420 万决策时，加大网络、加宽对手池都没有好处。
- 2026-09-27 · [固定预算探索筛查与 B 谱系续训：结果](history-budget-results-2026-09-27.md) · 〔历史〕 — 熵系数 0.03 为 +0.17 级（三个种子都为正，但未过门槛）；随机出牌 2% 没有收益且训练不稳。
- 2026-09-27 · [固定预算探索筛查与 B 谱系续训：源码核对与冻结方案](history-budget-protocol-2026-09-27.md) · 〔已被取代 → [结果](history-budget-results-2026-09-27.md)〕 — 上一条实验的冻结方案，已执行。

### 9 月 26 日：试跑与五次配方试验

- 2026-09-26 · [T4 remote pilot: prelaunch contract](history-t4-readiness-2026-09-26.md) · 〔已被取代 → [试跑结果](history-t4-pilot-2026-09-26.md)〕 — 第一次 Transformer 显卡试跑的启动前约定，已执行。
- 2026-09-26 · [T4: completed bounded cold-start Transformer pilot](history-t4-pilot-2026-09-26.md) · 〔历史〕 — 第一次 Transformer 显卡试跑走通全流程；分数比初始高，但远弱于旧 MLP。
- 2026-09-26 · [T7: shared representation versus explicit response input](history-response-plan-2026-09-26.md) · 〔已被取代 → [结果](history-response-results-2026-09-27.md)〕 — “预测对手应对”三组对比的方案，已执行。
- 2026-09-26 · [History Transformer recipe campaign: summary, September 26, 2026 UTC](history-recipe-summary-2026-09-26.md) · 〔历史〕 — 五次配方试验的总结：每批数据学两遍可靠地 +0.37 级；纯自博弈和多进程采样能抬高早期曲线。
- 2026-09-26 · [Recipe run 5: continuing the best lineages across pods, September 26, 2026 UTC](history-recipe5-2026-09-26.md) · 〔历史〕 — 续跑最好的两条线：停在对 B11 −1.0 到 −1.3，是更高的平台，没有继续上升。
- 2026-09-26 · [Recipe run 4: two epochs as the reference, one addition per arm, September 26, 2026 UTC](history-recipe4-2026-09-26.md) · 〔历史〕 — 在“学两遍”上，多进程采样和纯自博弈早期各加约 0.25–0.30 级；λ=1 和更大的评价网络学习率更差。
- 2026-09-26 · [Recipe run 3: replicating two PPO epochs and testing optimizer-step variants, September 26, 2026 UTC](history-recipe3-2026-09-26.md) · 〔历史〕 — “学两遍”再次复现（+0.26）；学四遍和 16 个旧快照的对手池变差。
- 2026-09-26 · [Recipe run 2: data-parallel collection versus two in-pod controls, September 26, 2026 UTC](history-recipe2-2026-09-26.md) · 〔历史〕 — 六进程吞吐 5.3 倍，但五倍数据只多 0.1–0.2 级：数据量不是主要瓶颈。
- 2026-09-26 · [Recipe run 1: five one-variable arms on CPU, September 26, 2026 UTC](history-recipe1-2026-09-26.md) · 〔历史〕 — 五组单项改动里只有“学两遍”有效；−2.1 到 −2.4 的平台就是贪心规则的水平。
- 2026-09-26 · [Batch-size recipe test: bounded RTX 4090 run, September 26, 2026 UTC](history-batch-2026-09-26.md) · 〔负结果〕 — 每次更新的数据加到四倍，平台不动（−2.1 到 −2.4）。
- 2026-09-26 · [Exploration floor for learner seats (2026-09-26)](exploration-floor-2026-09-26.md) · 〔历史〕 — 加了出牌温度和随机出牌两个开关，只有代码和测试；训练结果见 history-budget-results。

## 3. 模型用不用历史

先读专题页 [模型用不用历史](../topics/history-use.md)；想看报告原文，读 [10 月总报告](history-utilization-investigation-summary-2026-10-17.md)、[机制诊断](history-root-cause-2026-11-12.md) 和 [11 月 15 日的识别诊断](history-identification-2026-11-15.md)。11 月 12–15 日及更早的报告测的都是旧主线；加宽版的换历史检查见第 1 节 large-vs-old-1300M；当前这轮 u16740 的换历史检查写在 12 月的计划里。

### 12 月：当前训练线与对手风格

- 2026-12-03 · [计划：让对手各有打法，教模型从前几局读出对手（2026-12-03）](opponent-styles-plan-2026-12-03.md) · 〔计划·未执行〕 — u16740 换掉前几局出牌只变 1.65%，原因是陪练没有个人习惯；计划先从基础模型分出"搏双上""防双下"两个只改算分的分支，重打检验摸清它们能不能多赢，值钱再训练读人；不用人工标注和真人牌局。

### 11 月 12–15 日：信息在哪一步丢了

- 2026-11-15 · [u195450 / filtered：历史可识别性、逐层读取与条件行为诊断](history-identification-2026-11-15.md) · 〔现行〕 — 公开历史确实能认出对手：看 3 局能拿到 79% 的预测收益；但学出来的探针仍没有稳定收益，问题更像“怎么提取”，而不是没有信息。
- 2026-11-15 · [u195450 / filtered 池：同手牌策略差异与隐藏手牌平均后的身份收益](filtered-identity-oracle-2026-11-15.md) · 〔历史〕 — 池里对手确有差别（同手牌首选 7.8% 不同），但知道是谁只让预测误差降约 0.4%。
- 2026-11-14 · [u195450 历史读取：诊断头、query、定位与汇聚 — 2026-11-14](history-reader-mechanism-2026-11-14.md) · 〔历史〕 — 先逐条处理历史再取最大值，可恢复 94.7% 的历史事实（先平均只有 64%）；瓶颈在定位和汇总。
- 2026-11-14 · [u195450 下一步出牌预测：读取结构 × 容量 — 2026-11-14](history-next-prediction-2026-11-14.md) · 〔负结果〕 — 换更大或改进的读取结构，仍学不会用历史预测对手下一手。
- 2026-11-14 · [u195450 历史事实解码与读取模块可学习性 — 2026-11-14](history-answer-learnability-2026-11-14.md) · 〔历史〕 — 历史编码里能解出 95% 的事实，但原来的读取部分只有约 50%（等于瞎猜）。
- 2026-11-13 · [u195450 / 当前 filtered 池：历史信息与分层利用诊断 — 2026-11-13](filtered-history-diagnosis-2026-11-13.md) · 〔负结果〕 — 当时的对手池 1,280 场：没有建立“历史对了就多赢”的证据，读历史的输出几乎不变。
- 2026-11-12 · [u195450 matched versus shuffled opponent history — November 12, 2026](main-matched-history-2026-11-12.md) · 〔负结果〕 — 给对的对手历史不比打乱的历史赢得多（整场胜率 −3.1 个百分点，区间跨零）。
- 2026-11-12 · [Main u184140 versus u195450 cross-round history swap — November 12, 2026](main-kv-swap-2026-11-12.md) · 〔负结果〕 — 换掉前几局后 u195450 只有 3/707 的选择改变，比 u184140 还少。
- 2026-11-12 · [u184140 / u195450 历史利用根因诊断 — 2026-11-12](history-root-cause-2026-11-12.md) · 〔现行〕 — 直接机制：读历史的注意力卡死在固定位置，输出近似常数，所以很少影响出牌；训练中为什么会这样没有唯一定位。

### 10 月 18 日：注意力复查与跨局价值

- 2026-10-18 · [Private cross-attention on m7 and u86800 (October 18, 2026)](private-attention-audit-checkpoints-2026-10-18.md) · 〔历史〕 — m7 和 u86800 上几乎所有注意力头都卡死；归一化（QK-norm）能解开，但查询方向仍几乎相同。
- 2026-10-18 · [Private cross-attention: multi-batch audit tooling and Q/K-norm prototype (2026-10-18)](private-attention-audit-2026-10-18.md) · 〔历史〕 — 写好注意力检查工具和归一化原型，只在随机权重上测过。
- 2026-10-18 · [第 0b 阶段：跨局历史的决策价值（2026-10-18）](habit-crossround-value-2026-10-18.md) · 〔负结果〕 — 记住前几局，对两种弱习惯几乎不值钱（−0.57 和 0.00 个百分点，各 700 场）。
- 2026-10-18 · [Split private fusion and the pass b=4 habit A/B (October 18, 2026)](fusion-split-habit-2026-10-18.md) · 〔历史〕 — 分开融合的强习惯对比：六个训练 10 月 19 日起在 Velocity 上跑，10 月 20 日完成四个；本文没有评测结果，仓库里也没找到。

### 10 月 17 日：知道对手是谁值多少

- 2026-10-17 · [两端点不同融合方式的离线对照（2026-10-17）](qknorm-fusion-variants-2026-10-17.md) · 〔负结果〕 — 不训练、只改融合方式，能放大历史对出牌的影响，但不会让预测更准。
- 2026-10-17 · [GuanZero 跨局历史利用调查：QK-norm、融合机制与训练经历完整报告](history-utilization-investigation-summary-2026-10-17.md) · 〔现行〕 — 10 月调查总报告：公开历史有少量可预测信息，编码里也读得出，但对出牌影响很弱，没证明能多赢。
- 2026-10-17 · [历史训练经历、收益信号与故障期 checkpoint 审计（2026-10-17）](history-training-audit-2026-10-17.md) · 〔历史〕 — 历史和出牌收益的梯度都能传到读历史部分；用得弱在数值故障之前就有，不能全怪那次故障。
- 2026-10-17 · [更需要针对对手调整打法的中后盘筛查（2026-10-17）](history-opponent-sensitive-tasks-2026-10-17.md) · 〔负结果〕 — 换成中后盘：知道对手是谁反而 −0.68 个百分点，没过门槛，后续停止。
- 2026-10-17 · [身份方案为何变差：Q 噪声与对手应对差异诊断（2026-10-17）](history-identity-diagnosis-2026-10-17.md) · 〔历史〕 — 上一条变差是因为估值样本太少选错招；匹配打法有 +0.3 个百分点，但总收益 +0.17 的区间仍跨零。
- 2026-10-17 · [植入习惯的"作弊版"决策价值（2026-10-17）](history-habit-value-2026-10-17.md) · 〔负结果〕 — 直接告知对手的植入习惯，单步决策几乎不值钱（+0.02 到 +0.27 个百分点）。
- 2026-10-17 · [植入习惯：残局整段针对的价值（2026-10-17）](history-habit-round-2026-10-17.md) · 〔历史〕 — 残局每步都针对“爱过牌”的极强习惯可多赢 9 个百分点 [+2, +16]；9 月测的那种习惯分不出。
- 2026-10-17 · [公开历史的局部决策价值 CPU 筛查](history-decision-value-2026-10-17.md) · 〔已被取代 → [千副复验](history-decision-precision-2026-10-17.md)〕 — 第一次小样本筛查：知道对手是谁没有测出好处。
- 2026-10-17 · [扩大配牌样本后的 Q 稳定性与决策价值](history-decision-stability-2026-10-17.md) · 〔已被取代 → [千副复验](history-decision-precision-2026-10-17.md)〕 — 样本加大后噪声变小，排序仍不稳，收益 +0.035 的区间跨零。
- 2026-10-17 · [千副配牌下的 Q 稳定性与局部决策价值](history-decision-precision-2026-10-17.md) · 〔负结果〕 — 每个选择试打 1,024 副：知道对手是谁相对更强的基准为 −0.0008，没有收益。
- 2026-10-17 · [第 0a 阶段：理想观察者多快能认出风格（2026-10-17）](habit-identifiability-2026-10-17.md) · 〔历史〕 — 算出理想观察者多快认出各种习惯；强习惯一局内就暴露，弱习惯 pass b=1、bomb b=2 适合测跨局记忆。
- 2026-10-17 · [计划：先验证利用，再用条件习惯检验跨局读取（2026-10-17；10-18 修订）](habit-attention-ab-plan-2026-10-17.md) · 〔计划·未执行〕 — 改成三步检验；前置测量已做，第一步即 fusion-split-habit，后两步（条件习惯、三组跨局对比）没做。

### 10 月 15–16 日：注意力卡死与归一化（QK-norm）

- 2026-10-16 · [Q/K 范数 16：隔离短程完整 PPO A/B（2026-10-16）](qknorm-short-ppo-2026-10-16.md) · 〔负结果〕 — 把注意力权重缩到 16 再练 120 次更新：数值稳定，但没有更会用历史。
- 2026-10-16 · [Q/K 范数调整：离线可塑性与 Adam 状态验证（2026-10-16）](qknorm-plasticity-2026-10-16.md) · 〔历史〕 — 缩小注意力权重基本不改出牌，同样学习率下调整幅度更大；只是离线检查。
- 2026-10-16 · [QK-norm 三臂 500M 产物核验与机制探针（2026-10-16）](qknorm-mechanism-2026-10-16.md) · 〔历史〕 — 带归一化训了 5.04 亿决策：注意力不再卡死，但查询方向仍几乎一样，没学会跨局利用。
- 2026-10-16 · [Q/K 两臂端点：完整比赛 FULL／ROUND 消融（2026-10-16）](qknorm-match-ablation-2026-10-16.md) · 〔负结果〕 — 看全部历史与只看本局打 2,048 场，两个模型都没有明显胜率差。
- 2026-10-16 · [两端点等长跨局公开历史替换（2026-10-16）](qknorm-history-swap-2026-10-16.md) · 〔负结果〕 — 同局面只换前几局内容，约 350 个决策里各只有 2 个首选改变。
- 2026-10-16 · [冻结历史编码、读取与出牌状态的分层诊断（2026-10-16）](qknorm-history-stages-2026-10-16.md) · 〔历史〕 — 历史被编码也被读到，但和手牌信息融合后可读性明显变弱。
- 2026-10-16 · [手牌融合与归一化分离验证（2026-10-16）](qknorm-fusion-isolation-2026-10-16.md) · 〔历史〕 — 手牌信息的变化先盖过了历史信号，归一化里减均值再削弱一层。
- 2026-10-16 · [差异旧对手池：两端点完整比赛 FULL／ROUND 消融（2026-10-16）](qknorm-diverse-match-2026-10-16.md) · 〔负结果〕 — 对差别更大的旧模型，看历史多赢 3.9 个百分点，但没过事先门槛。
- 2026-10-16 · [Q/K 范数 16：隔离 CUDA 与完整 actor loss 验证（2026-10-16）](qknorm-cuda-gate-2026-10-16.md) · 〔历史〕 — “缩到 16”的改法通过 CPU 和显卡数值检查。
- 2026-10-16 · [前三局公开出牌能否预测后续行为（2026-10-16）](public-history-predictability-2026-10-16.md) · 〔负结果〕 — 对几乎相同的对手，前三局的简单统计不能让预测更准。
- 2026-10-16 · [更大打法差异的冻结旧模型：公开历史预测复查（2026-10-16）](public-history-diverse-2026-10-16.md) · 〔历史〕 — 换成打法差别更大的对手，前三局记录有小幅预测收益。
- 2026-10-15 · [私有注意力归一化（query_norm / qk_norm）A/B 计划（2026-10-15）](qknorm-ab-plan-2026-10-15.md) · 〔已被取代 → [训练后的机制结果](qknorm-mechanism-2026-10-16.md)〕 — 归一化三组对比的方案，10 月 15–16 日已执行；没有另写棋力报告。
- 2026-10-15 · [主线私有注意力诊断：饱和、落点、历史敏感性与分模块学习（2026-10-15）](private-attention-diagnosis-2026-10-15.md) · 〔历史〕 — 第一次发现：从 m5 起读历史的注意力固定在每场的同一位置，出牌对前几局不敏感（只有一批数据）。

### 9 月：第一次检查与植入习惯

- 2026-09-30 · [植入习惯诊断，第 1a 阶段：ORACLE 与 ROUND（2026-09-30）](history-habit-phase1a-2026-09-30.md) · 〔负结果〕 — 直接告诉模型对手习惯，反而不如只看本局（−0.084 级 [−0.125, −0.039]）。
- 2026-09-30 · [植入习惯诊断，第 0 阶段：校准（2026-09-30）](history-habit-phase0-2026-09-30.md) · 〔历史〕 — 植入的习惯能从前几局认出来：理想观察者只看本局 0.69，加上前几局 0.94（pass 强度 0.5）。
- 2026-09-29 · [Cross-round habit diagnostic: plan](history-habit-diagnostic-plan-2026-09-29.md) · 〔已被取代 → [10 月修订计划](habit-attention-ab-plan-2026-10-17.md)〕 — 植入习惯诊断的原计划，第 0 和 1a 阶段已执行。
- 2026-09-29 · [主线终点是否在用历史流：输入消融（2026-09-29）](history-ablation-2026-09-29.md) · 〔负结果〕 — u2623 关掉历史没有变弱（−0.037，区间跨零），换掉前几局只改 0.08% 的选择。
- 2026-09-25 · [离线行为探针：管线检查与小规模诊断（2026-09-25）](behaviour-probe-2026-09-25.md) · 〔历史〕 — 离线预测行为的工具跑通；另发现“被迫过牌”标志会泄露对手压不住，必须挡在模型之外。

## 4. 出法、进贡与 Botzone

先读专题页 [出法集合与 Botzone](../topics/action-set-and-botzone.md)。11 月 29 日五篇 play-* 依次纠正，**以 play-support-review 为准**；线上部署的版本看 [Botzone 搜索部署记录](botzone-search-2026-10-04.md)。

- 2026-11-29 · [复查后补上的四处：配子降报、抗贡亮王、不分哪一副牌、三带二对子只算一手（2026-11-29）](play-support-review-2026-11-29.md) · 〔现行〕 — 当天最后一版：配子单出或成对可报小、抗贡亮王可见、Botzone 一手牌只有一行、三带二配子对子去重；棋力未测，评旧权重要关掉配子报小（`pure_wild_declarations`）。
- 2026-11-29 · [出牌约简、公开信息与原裁判复验](play-information-2026-11-29.md) · 〔已被取代 → [当天最后一版](play-support-review-2026-11-29.md)〕 — 哪些出法可合并、哪些信息公开；650 手与全部出法一致。其中“Botzone 按编号分行”“配子对子 12 种都留”“house 不许配子报小”已被推翻。
- 2026-11-29 · [从 Botzone 原裁判反查训练和出牌候选（2026-11-29）](play-support-followup-2026-11-29.md) · 〔已被取代 → [当天最后一版](play-support-review-2026-11-29.md)〕 — 用 Botzone 原裁判反查，发现训练少了纯配子报小，也少了自然对子的不同花色；两者后来都补上。
- 2026-11-29 · [同牌多报修复与实际入口复验（2026-11-29）](play-support-fixes-2026-11-29.md) · 〔已被取代 → [当天最后一版](play-support-review-2026-11-29.md)〕 — 第一轮修复：同一手牌的各种报法都保留，贡牌花色误判改正；当时仍合并花色，后改为全部保留。
- 2026-11-29 · [合法出法从引擎到出牌端的审计（2026-11-29）](play-support-audit-2026-11-29.md) · 〔已被取代 → [当天最后一版](play-support-review-2026-11-29.md)〕 — 起点：候选删减会丢掉救队友的低报（例局 +3 变 +1），另有同花顺误判和三个 Botzone 问题；当天都已修。
- 2026-11-29 · [换一张还牌能多赢多少（2026-11-29）](back-return-trial-2026-11-29.md) · 〔负结果〕 — 进贡问题的最新结论：用试打选还牌不优于规则（还队友 +0.011、还对手 −0.050，都没过门槛），还牌继续用规则。
- 2026-10-22 · [Botzone 计分与动作合法性复核（2026-10-22）](botzone-legality-audit-2026-10-22.md) · 〔历史〕 — 60 局线上记录和 24.4 万个候选全部合法；异常兜底有一个可复现的漏洞。
- 2026-10-22 · [Botzone 异常兜底修复（2026-10-22）](botzone-fallback-fix-2026-10-22.md) · 〔历史〕 — 上述兜底漏洞在本地修好，用裁判测过；当时没有部署。
- 2026-10-06 · [进贡/还贡怎么学：给外部顾问的问题说明（2026-10-06）](tribute-learning-brief-2026-10-06.md) · 〔历史〕 — 给外部顾问的问题说明：还贡选择和 DanLM 差很多，但进贡局看不出明显吃亏；不是实验。
- 2026-10-04 · [Botzone search deployment — October 4, 2026](botzone-search-2026-10-04.md) · 〔现行〕 — 线上部署记录：v5（u20264）、v6（m2）到 10 月 13 日的 v7（m7 u73780），都带搜索、每步 6 秒内；看不出搜索在线上的增益。
- 2026-10-03 · [Botzone bot, steps 1 to 4 (October 3, 2026)](botzone-bot-2026-10-03.md) · 〔历史〕 — 纯 Python/NumPy 的机器人和本地裁判做好；上传在次日。
- 2026-09-21 · [Stage A2: learned tribute feasibility](M2-A2.md) · 〔负结果〕 — 学出来的进贡在三个种子上都输给固定规则（−0.06 到 −0.09 级），保留规则。

## 5. 搜索（出牌时临时推演）

最新数字在 [10 月棋力汇总](strength-summary-2026-10-04.md)：早期存档 +0.3 级左右，m3 +0.13，m7 +0.083（区间含零）；之后的存档和新配方没有测过。

- 2026-11-30 · [暗牌什么时候是确定的，以及残局精确搜索值多少（2026-11-30）](endgame-coverage-2026-11-30.md) · 〔现行〕 — 暗牌完全确定几乎只在只剩两人时出现；这一段我们和 DanLM 都会把能赢的局面打输（各约 3%）。把“只剩两人精确求解、还剩三人抽样求解”接到出牌上和 DanLM 重打，三个模型合计每局多赢 0.043 级 [0.035, 0.052]，不用训练；三人的搜索只覆盖了约三成局面。后半局领出的丢分约九成在四家都有牌的时候，这套搜索够不着。另见第 5 节：旧主线和加宽版在今天的规则下比原记录差 0.16 和 0.27 级，新配方不变；原因是它们会选没学过的新出法（旧主线把配子报小，加宽版乱换花色、把配子白搭进炸弹），评测程序没有问题。评旧存档要用 11 月 29 日的出法设置。
- 2026-10-20 · [Branch B: avg4 residual-shuffle search (2026-10-20)](search-avg4-residual-2026-10-20.md) · 〔负结果〕 — 四存档平均模型上的搜索自对打只有 +0.018 级，换两种设置也没有可靠收益，不拿来教网络。
- 2026-10-18 · [设计：C++ 批量环境 + GPU 批量推理的搜索 rollout（2026-10-18）](batched-rollout-design-2026-10-18.md) · 〔历史〕 — 批量显卡推演已实现，参考模式与原版逐位一致；实际任务约 1,900 场/小时，Mac CPU 为 68 场（约 28 倍）；测速代码 11 月 29 日已删。
- 2026-10-06 · [Search distillation: plan (October 6, 2026)](search-distillation-plan-2026-10-06.md) · 〔计划·未执行〕 — 把搜索的收益教给网络的计划，等用户决定。
- 2026-10-05 · [Fused test-time search: design (October 5, 2026)](fused-search-design-2026-10-05.md) · 〔计划·未执行〕 — 更便宜的搜索设计，没有实现。
- 2026-09-24 · [C3 residual-shuffle endgame search v0 — bounded CPU probe](stage-c-search-v0.md) · 〔历史〕 — 第一版残局搜索（旧 MLP）：自对打 +0.05 级。
- 2026-09-24 · [Residual-shuffle search: scoring audit and DanLM transfer probe](stage-c-search-transfer-2026-09-24.md) · 〔历史〕 — 同一搜索对 DanLM 4,000 副：+0.016 级，很小但可靠。
- 2026-09-24 · [五小时模型叠加残局搜索：限时独立复验](main-search-confirmation-2026-09-24.md) · 〔历史〕 — 五小时 MLP 加搜索对 DanLM：+0.012 级 [+0.003, +0.020]，胜率分不出。

## 6. 训练速度

先读专题页 [训练速度](../topics/speed.md)（采用了什么、拒绝了什么）。加宽版的提速调查结论在 [加宽版方案](large-decision-trunk-plan-2026-11-18.md) 末尾。

### 12 月：门槛取消以后

- 2026-12-02 · [提速对照测试：TF32、合并小步骤、梯度分工相加（2026-12-02）](speed-arms-2026-12-02.md) · 〔计划·未执行〕 — 第三段开头自动跑四组（FP32、TF32、torch.compile、FP32）各 45 次更新，外加共享内存分工相加的 CPU 测试；正式训练不受影响。

### 10 月 18 日–11 月 18 日：分页注意力和采样开关

- 2026-11-18 · [Velocity 三层解码器训练提速调查（2026-11-18）](velocity-sequence-throughput-2026-11-18.md) · 〔历史〕 — 找出三层解码器慢在哪：先复用历史的中间结果、再试分页注意力；分析用的作业没有跑。
- 2026-11-18 · [Velocity 三项采样优化的实现与验证（2026-11-18）](velocity-rollout-optimizations-2026-11-18.md) · 〔现行〕 — 三个采样开关，其中两个合开 CPU 采样 +19%；本文没有完整训练的显卡数字，但 11 月 29 日的作业脚本三个都开着。
- 2026-11-03 · [League page-span validation and adoption — November 3, 2026](league-page-span-2026-11-03.md) · 〔现行〕 — 分页缓存的 page-span 开关让完整训练快 8.9%，数值一致，已采用并沿用至今。
- 2026-10-18 · [Training throughput refactor — October 18, 2026](training-throughput-refactor-2026-10-18.md) · 〔历史〕 — 单项最高快 5.6 倍，但完整 CPU 更新只快 1–3%，显卡没测。
- 2026-10-18 · [Training speed pass without a GPU (October 18, 2026)](training-speed-cpu-2026-10-18.md) · 〔历史〕 — 只在 CPU 上做的提速，分支没有合并，留作记录。
- 2026-10-18 · [Opt-in FP32 paged rollout-attention prototype — October 18, 2026](paged-attention-prototype-2026-10-18.md) · 〔现行〕 — 分页注意力在一张 L40S 上让完整训练快 1.39–1.40 倍；默认关闭，但 11 月 29 日的作业脚本里开着。

### 10 月 1–14 日：集群上的剖析与小改动

- 2026-10-14 · [公共历史编码与 rank 等待诊断（2026-10-14）](training-encode-wait-2026-10-14.md) · 〔历史〕 — 拆分读历史编码和进程互等的时间，只做诊断。
- 2026-10-14 · [Rollout 缓存分项与调用内索引复用（2026-10-14）](training-cache-reuse-2026-10-14.md) · 〔负结果〕 — 复用缓存行索引反而慢 0.4%，不采用。
- 2026-10-14 · [修复基线上的公共历史缓存与归约对照（2026-10-14）](training-cache-reduce-2026-10-14.md) · 〔历史〕 — 换一种缓存取行方式快 1.2%，保留；固定内存的梯度归约没有更好。
- 2026-10-14 · [Append 内部分项诊断（2026-10-14）](training-append-detail-2026-10-14.md) · 〔负结果〕 — 注意力最耗时，但没有可去掉的部分，停止继续找。
- 2026-10-13 · [Page-span 基线上的投影优化（2026-10-13）](training-stack-next-2026-10-13.md) · 〔负结果〕 — 下一种投影写法通过数值检查，但训练因梯度异常中断，没有提速结论。
- 2026-10-13 · [Training stack：profile、learner rollout 投影与 page-span（2026-10-13）](training-stack-ab-2026-10-13.md) · 〔历史〕 — page-span 在两张 L40S 上快 10.3%；另一种投影写法数值没过关。
- 2026-10-09 · [256 宽 × 4 层：完整 PPO 更新吞吐与显存（2026-10-09）](capacity-throughput-2026-10-09.md) · 〔历史〕 — 网络加宽一倍，吞吐降 28%，48 GB 的卡几乎用满；没测棋力。
- 2026-10-01 · [Training stack optimization — October 1, 2026](training-stack-2026-10-01.md) · 〔历史〕 — 减少 PPO 外围的主机工作，CPU 结果完全一致；显卡收益没测。
- 2026-10-01 · [Training speed deep dive — October 1, 2026](speed-deep-dive-2026-10-01.md) · 〔历史〕 — 一次 12.55 秒的更新：采样 57%、学习 41%；列出的提速幅度都是估计。

### 9 月 26–30 日：第一代 Transformer 提速

- 2026-09-30 · [Learner CUDA benchmark — September 30, 2026](history-learner-cuda-2026-09-30.md) · 〔负结果〕 — 学习阶段的改动在 4090 上没有可靠的整体提速（−1% 到 +1.5%）。
- 2026-09-29 · [History trainer refactor and speed options — September 29, 2026](training-stack-refactor-2026-09-29.md) · 〔历史〕 — 训练器重构并加可选提速开关：CPU 每次更新快 1.71 倍。
- 2026-09-28 · [采集提速：快照合并推理与显存回收（2026-09-28）](history-snapshot-batching-2026-09-28.md) · 〔历史〕 — 把多个旧快照对手一起算，快约 1.35 倍；旧快照调用原占采样时间 69%。
- 2026-09-28 · [History rollout：RTX 4090 吞吐优化（2026-09-28 UTC）](history-cuda-throughput-2026-09-28.md) · 〔历史〕 — 4090 上采样最高快 3.48 倍，完整训练短循环约 1.95 倍，结果一致。
- 2026-09-28 · [续训大模型，同时测 actor 进程与快照频率（2026-09-28）](history-actor-ranks-2026-09-28.md) · 〔历史〕 — 这里的“大模型”是 9 月 28 日通宵那一轮（旧主线开头），不是 11 月的加宽版；一张卡跑四个进程快 1.78 倍，训练过程不变。
- 2026-09-27 · [本地吞吐优化：第二、三轮与 CUDA 接续](history-host-throughput-round3-2026-09-27.md) · 〔历史〕 — 第二、三轮本地提速 +10% 到 +19%；再快需要 NVIDIA 显卡。
- 2026-09-27 · [本地历史策略采样优化：第一轮](history-host-throughput-2026-09-27.md) · 〔已被取代 → [第二、三轮](history-host-throughput-round3-2026-09-27.md)〕 — 第一轮本地采样提速 +8% 到 +11.5%，结果一致。
- 2026-09-26 · [History stack: bounded RTX 4090 comparison, September 26, 2026 UTC](history-stack-cuda-2026-09-26.md) · 〔历史〕 — 因果注意力加历史缓存：每次更新快 1.5–1.8 倍，显存占用大降。
- 2026-09-26 · [History stack optimization: local preparation and verification](history-stack-2026-09-26.md) · 〔已被取代 → [显卡实测](history-stack-cuda-2026-09-26.md)〕 — 上一条改动的本地准备和核对。
- 2026-09-26 · [T7 execution placement: CPU engine with CUDA model execution](history-device-placement-2026-09-26.md) · 〔历史〕 — CPU 跑牌局、显卡跑网络最快（每秒 1,575 对 876 个决策）。

### 9 月 23–25 日：旧 MLP 训练器

- 2026-09-25 · [RTX 4090: in-process rollout pipeline, actors, two arms per GPU](perf-pipeline-2026-09-25.md) · 〔负结果〕 — 同进程的两段流水线更慢，已删除；四个采样进程最好。
- 2026-09-24 · [Learner staging and reference skip: two exact PPO speedups](perf-learner-2026-09-24.md) · 〔历史〕 — 采样时间的 56% 花在冻结参考模型的打分上；能跳过就跳过，再加学习数据预放显卡，结果一致。
- 2026-09-24 · [RTX 4090 profile: where a PPO step goes, and lazy opponent features](perf-gpu-2026-09-24b.md) · 〔历史〕 — 按需取对手特征是等价提速：每秒 6.65 万到 7.25 万决策。
- 2026-09-24 · [RTX 4090 training and evaluation performance validation](perf-gpu-2026-09-24.md) · 〔历史〕 — 9 月的本地提速在 4090 上得到验证（约 1.35 倍）。
- 2026-09-24 · [Training and evaluation performance follow-up](perf-followup-2026-09-24.md) · 〔历史〕 — 第二轮：引擎约快 2.3 倍，完整 MLP 训练约快 8%（CPU）。
- 2026-09-23 · [Performance scan of training and evaluation, and the first fixes](perf-scan-2026-09-23.md) · 〔历史〕 — 全面排查 MLP 训练慢在哪，先改五处，结果与旧代码一致。

## 7. 耽误过训练的故障

最重要的一条：带遮罩的高效注意力反向计算会出错，改用 math 版后正常，[定位记录](training-fixture-backward-2026-10-14.md)。11 月 29 日存储同步卡住的事在 [from-scratch-run](from-scratch-run-2026-11-27.md) 第 11 节，原因未查明。

- 2026-10-15 · [主线 SDPA 异常的触发调查（2026-10-15）](training-sdpa-trigger-2026-10-15.md) · 〔历史〕 — 故障当时没有部署或配置变化；可能是注意力分数变大后反向计算不稳，没有完全证明。
- 2026-10-15 · [主线梯度爆炸事件与 m8 / u86800 评测（2026-10-15）](main-gradient-blowup-2026-10-15.md) · 〔历史〕 — 旧主线从 u74155 起梯度爆炸（原文写 u74484，那是统计分组的起点，10 月 17 日已更正），到 u77584；修复后从 u77500 恢复，u86800 为 −0.312。
- 2026-10-14 · [Rank 1 故障 fixture 逐层反向定位（2026-10-14）](training-fixture-backward-2026-10-14.md) · 〔现行〕 — 根因：这版 PyTorch/L40S 上带遮罩的高效注意力反向算错；只在训练反向时改用 math 版即正常，120 次更新通过。
- 2026-10-13 · [主线启动失败与 page-span 复测（2026-10-13）](training-startup-ecc-2026-10-13.md) · 〔历史〕 — 主线启动失败是一张显卡内存坏了；顺带在三张好卡上测得 page-span 快 8.5%。
- 2026-10-13 · [非有限梯度定位与归约等待诊断（2026-10-13）](training-gradient-diagnosis-2026-10-13.md) · 〔已被取代 → [根因定位](training-fixture-backward-2026-10-14.md)〕 — 异常梯度来自单个进程里巨大但有限的梯度，求范数时溢出；当时没找到根因。

## 8. 算力平台

免费集群 Velocity 的用法看第 2 节 [velocity-nfs-staging](velocity-nfs-staging-2026-10-25.md)。价格和库存都是当天的，租机前要重新核对；付费租机要先问用户。

- 2026-11-24 · [RunPod 安全云 RTX 5090 测速（2026-11-24）](runpod-5090-speed-2026-11-24.md) · 〔现行〕 — CPU 决定速度：5090 配 EPYC 约等于 1.35 张 L40S，配 Ryzen 9950X 一张就超过两张 L40S（每秒决策：6 个进程 7,581、4 个进程 7,183，两张 L40S 上 8 个进程 6,588）。
- 2026-09-26 · [Stage C 算力平台筛选：速度优先](compute-stage-c-2026-09-26.md) · 〔历史〕 — 只读比价，首选 Vast 的 RTX PRO 6000 配 Ryzen；没有租。
- 2026-09-24 · [Kaggle 免费 GPU 测速：已完成](kaggle-benchmark-plan-2026-09-24.md) · 〔已被取代 → [测速结果](kaggle-benchmark-2026-09-24.md)〕 — Kaggle 测速计划，已执行。
- 2026-09-24 · [Kaggle GuanZero GPU 测速 — 2026-09-24](kaggle-benchmark-2026-09-24.md) · 〔历史〕 — Kaggle 免费 T4 能跑 MLP 训练：单卡每秒 1.85 万、双卡各跑一个共 2.89 万决策。
- 2026-09-24 · [算力平台补充调研：CPU 隔离（2026-09-24）](compute-cpu-isolation-2026-09-24.md) · 〔历史〕 — 关键是每组有约 16 个真正专属的 CPU 核，标称核数不可信；附当时比价。
- 2026-09-22 · [算力选项调研（2026-09-22）](compute-options.md) · 〔历史〕 — 9 月调研：租 5090 已很便宜，真正能大省钱的是学术集群。

## 9. 计划与讨论

- 2026-12-02 · [论文阅读：Field-Time Transformers 与我们的模型（2026-12-02）](field-time-transformer-paper-2026-12-02.md) · 〔现行〕 — MIT 新论文按 15 个点数拆开编码一局之内的历史，不涉及跨局记忆。照它的规则（首级单局、2,000 副复式）实测 u8809 对原版 DanZero +0.671 级、胜率 60.6% [59.3, 61.9]，论文是 +1.532 级、72.7%；建议训练结束后从头试一次按点数拆开的编码器（计划）。

- 2026-10-04 · [近期实验复核：方向、证据缺口与优先级（2026-10-04）](experiment-review-2026-10-04.md) · 〔历史〕 — 复核：主线值得继续；跨局记忆和 Q-boost 的收益都没有证明，并列出评测缺口。
- 2026-10-04 · [VRPO / Q-boosting for the history trainer: design, October 4, 2026](vrpo-design-2026-10-04.md) · 〔负结果〕 — 用“每种出法的价值”降低训练噪声的设计；离线检验相关性只 +0.013，区间跨零，没有接入训练。
- 2026-10-03 · [Opponent diversity: plan (October 3, 2026)](opponent-diversity-plan-2026-10-03.md) · 〔计划·未执行〕 — 让训练对手带各种人为风格的计划，没有执行。
- 2026-09-27 · [T7 之后的训练安排：Codex 与 Fable 讨论结论](training-next-steps-2026-09-27.md) · 〔已被取代 → [执行结果](history-budget-results-2026-09-27.md)〕 — “预测对手应对”实验之后的三组比较安排，已执行。
- 2026-09-27 · [GuanZero：Codex 与 Fable 的训练方案讨论](codex-fable-training-discussion-2026-09-27.md) · 〔历史〕 — 两个 AI 三轮讨论的原文，定下熵系数与随机出牌的筛查。
- 2026-09-26 · [Exploration roadmap after the T7 entropy diagnosis (September 26, 2026)](exploration-roadmap-2026-09-26.md) · 〔已被取代 → [后续安排](training-next-steps-2026-09-27.md)〕 — 出牌过早固定之后的第一版探索实验排队。
- 2026-09-25 · [Transformer 自博弈实现盘点（2026-09-25 更新）](transformer-inventory-2026-09-25.md) · 〔历史〕 — 从零自博弈 Transformer 的盘点：哪些代码能复用，还缺什么。
- 2026-09-25 · [Transformer 策略臂：第一步盘点（2026-09-25）](transformer-inventory-2026-09-25-zh.md) · 〔已被取代 → [自博弈版盘点](transformer-inventory-2026-09-25.md)〕 — 更早的“先模仿旧模型”盘点，路线已放弃。
- 2026-09-24 · [Overnight training and parallel development plan — September 24, 2026](overnight-plan-2026-09-24.md) · 〔已被取代 → [夜间结果](overnight-results-2026-09-24.md)〕 — 9 月 24 日夜间付费训练的计划，已执行。
- 2026-09-23 · [GuanZero 模型路线研究：Transformer、推断与搜索](model-research-2026-09-23.md) · 〔历史〕 — 研究建议：保留自博弈 PPO，尝试历史 Transformer、猜手牌和有限搜索。

## 10. 项目记录

- 2026-11-29 · [整理代码库和文档（2026-11-29）](repo-reorg-2026-11-29.md) · 〔现行〕 — 没有新测量：现状页、训练手册、报告索引重写，新增专题页和各目录说明，历史文件归档；修了四个会覆盖旧结果的评测命令和七个小毛病；整理前后九组指纹逐位相同；列出发现但没动的问题（规则文档与引擎不一致等）。
- 2026-11-29 · [删掉不再使用的代码（2026-11-29）](code-cleanup-2026-11-29.md) · 〔现行〕 — 删掉 182 个无人引用的文件，代码减少 37.6%；旧脚本可用 `git show 767f7f9:<path>` 取回。
- 2026-09-27 · [交接：2026-09-27 晚](handoff-2026-09-27.md) · 〔历史〕 — 9 月 27 日晚的交接说明，没有独立结论；提速结果见 history-cuda-throughput。

## 11. 存档：引擎与 MLP 阶段（9 月 21–26 日）

这一阶段的模型（M1、B8、B11）现在只当评测对手。最后的总结是 [Kaggle 总报告](kaggle-campaign-results-2026-09-26.md)；里程碑清单在 [docs/archive](../archive/STAGE_B_TODO.md)。

### 9 月 24–26 日：续训、过滤与候选扩展

- 2026-09-26 · [Kaggle R3 内部最终验证 — 2026-09-26](kaggle-r3-results-2026-09-26.md) · 〔历史〕 — 第三轮内部终测：比五小时基线强 0.16 级。
- 2026-09-26 · [GuanZero Kaggle 免费 GPU campaign 总报告 — 2026-09-26](kaggle-campaign-results-2026-09-26.md) · 〔历史〕 — 免费 GPU 三轮续训总结：内部有进步，对 DanLM 没有确认的提升，花费 $0。
- 2026-09-25 · [长跑第二段：续跑、EMA 与候选扩展（2026-09-25）](longrun-segment2-2026-09-25.md) · 〔历史〕 — 第二段 5 小时：比五小时起点 +0.21 级，但对 DanLM 没进步；权重平均可能 +0.02，候选扩展明显变差（−0.05）。
- 2026-09-25 · [长跑第一段：两个学习率同卡对照（2026-09-25）](longrun-segment1-2026-09-25.md) · 〔历史〕 — 两种学习率各 5 小时：都约 +0.1 级，1e-5 略好。
- 2026-09-25 · [Kaggle R2 复验与 R3 决策 — 2026-09-25](kaggle-r2-results-2026-09-25.md) · 〔历史〕 — 第二轮复现；两轮合并，半学习率比原来好 0.043 级，小但为正。
- 2026-09-25 · [Kaggle R1 续训结果 — 2026-09-25](kaggle-r1-results-2026-09-25.md) · 〔历史〕 — 第一轮：半学习率比起点 +0.085 级，与原学习率分不出。
- 2026-09-24 · [GuanZero 夜间实验结果 — 2026-09-24](overnight-results-2026-09-24.md) · 〔历史〕 — 夜间结果：续训和搜索小有帮助，优势过滤有害，候选扩展分不出。
- 2026-09-24 · [B11 main continuation: internal evaluation, September 24, 2026](main-continuation-internal-2026-09-24.md) · 〔历史〕 — MLP 再练五小时，内部比 B11 强 0.14 级。
- 2026-09-24 · [Kaggle 约 30 小时续训计划 — 2026-09-24](kaggle-continuation-plan-2026-09-24.md) · 〔已被取代 → [总报告](kaggle-campaign-results-2026-09-26.md)〕 — 30 小时免费续训计划，已分三轮执行。
- 2026-09-24 · [优势过滤实验诊断（2026-09-24）](filter-diagnosis-2026-09-24.md) · 〔负结果〕 — 解释“按优势过滤数据”为什么有害：丢掉了什么、训练怎么跑偏。
- 2026-09-24 · [Stage C candidate-union and advantage-filter pilot — September 24, 2026](candidate-union-pilot-2026-09-24.md) · 〔负结果〕 — 加随机候选没有收益（+0.002）；按优势过滤明显变差（−0.33 级）。

### 9 月 23 日：联赛、找弱点的对手、与 DanLM 的第一次比较

- 2026-09-23 · [Stage C C0: DanLM external baseline](stage-c-danlm.md) · 〔历史〕 — 第一次和 DanLM 比：最强 MLP（B8）每局输约 2.07 级。
- 2026-09-23 · [Stage C C1(a): candidate pruning audit](stage-c-pruning-audit.md) · 〔历史〕 — 只保留前 32 个候选的做法，没有挡住 MLP 想选的出法。
- 2026-09-23 · [Stage B B11: a live exploiter in the league (gate G5)](stage-b-live-exploiter.md) · 〔负结果〕 — 联赛里放一个实时找弱点的对手，没有让模型更难被针对；门槛 G5 没过，但产出了 B11。
- 2026-09-23 · [Stage B B8: league training versus a single frozen opponent](stage-b-league.md) · 〔历史〕 — 联赛训练得到当时最强的 MLP（B8）；门槛 G3 按用户修订后的标准才通过。
- 2026-09-23 · [Stage B B9: exploiter test (gate G4)](stage-b-exploiter.md) · 〔历史〕 — 固定预算找弱点，对联赛模型和对 M1 的收益差不多；门槛 G4 勉强通过。

### 9 月 21–22 日：规则引擎、M1、猜牌与记忆

- 2026-09-22 · [Stage B PPO throughput (B5b)](stage-b-throughput.md) · 〔历史〕 — MLP 采样卡在单个 Python 线程，于是加了多进程采样。
- 2026-09-22 · [Stage B B6: PPO versus continued DMC at equal compute](stage-b-ppo.md) · 〔历史〕 — 同样算力下 PPO 比继续旧算法强（对 M1 +0.78 对 +0.52 级），门槛 G2 通过。
- 2026-09-22 · [Stage B B2: perfect-information critic and gate G1](stage-b-critic.md) · 〔历史〕 — 能看到全部牌的评价网络在各阶段都比 M1 估得准，门槛 G1 通过。
- 2026-09-22 · [规则网络核对报告（RULES.md vs 公开权威来源）](rules-web-check.md) · 〔历史〕 — 规则与公开资料核对：多数一致，进贡方向（O1）和打 A 次数（O4）是变体。
- 2026-09-22 · [修正后的猜牌与跨回合记忆实验](M2-next-run.md) · 〔负结果〕 — 猜牌与跨局记忆实验的中文小结：不用历史、不用记忆。
- 2026-09-22 · [M2-memory](M2-memory.md) · 〔负结果〕 — 跨局记忆模块没有证明自己：三个种子里只有一个明确为正。
- 2026-09-22 · [M2-belief-corrected](M2-belief-corrected.md) · 〔负结果〕 — 换上真正的 M1 后，读历史对猜手牌没有稳定收益（三个种子只有一个为正）。
- 2026-09-21 · [Scaled styled-opponent belief probe](M2-belief-scaled.md) · 〔已被取代 → [真正 M1 的结果](M2-belief-corrected.md)〕 — 误用只练 6 次更新的测试模型采了 10 万局，留作记录。
- 2026-09-21 · [M2 Transformer belief gate](M2-belief.md) · 〔已被取代 → [真正 M1 的结果](M2-belief-corrected.md)〕 — 第一次猜牌实验略偏向用历史，后来被更大的实验推翻。
- 2026-09-21 · [M1 RunPod validation and pilot](M1-runpod.md) · 〔历史〕 — 第一次付费显卡训练：M1 练到 7,130 万决策，对贪心规则 100 场全胜、每局 +1.49 级。
- 2026-09-21 · [M1 pre-training implementation report](M1-preflight.md) · 〔历史〕 — 第一版 MLP 训练流程写好并在本地检查，随后才租显卡。
- 2026-09-21 · [M0 report: the rules engine](M0.md) · 〔历史〕 — 规则引擎达标：测试全过、一千万局随机对局无错，每核每秒 19 万决策。

## 怎样维护这份索引

- 新报告：文件名用 `<主题>-YYYY-MM-DD.md`，在所属一节（有小标题的放最新那个小标题）最上面加一行，格式为“日期 · 标题链接 · 标签 — 一句话结论”。写发现或决定了什么，有数字就写数字；标签只用上面五个。
- 新报告取代旧报告时，只改旧报告在这里的标签，不改旧报告的正文。
- 同一节按日期从新到旧；一节超过约 15 篇就加小标题。
- 每篇报告必须正好列出一次、链接必须有效，由 `scripts/check_docs.py` 检查。
- 数据（json、csv 等）放 `data/`，图放 `assets/`；有报告正文的数据不在这里单独列。
