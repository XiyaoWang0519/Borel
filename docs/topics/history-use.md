# 模型会不会用前几局的信息

更新于 2026-11-29。这一页回答：一场比赛打到后面几局时，模型会不会利用前几局发生过的事（项目最初的目标是记住对手的习惯）；试过哪些办法，结果怎样。

先分清四件事，它们常被混在一起：前几局里**有没有**有用的信息；模型内部**存没存**下来；出牌**会不会跟着变**；变了以后**会不会多赢**。

模型分三条线，同一个更新号在不同线上是不同的模型：**旧主线**（9 月起，停在 u234993）、**大模型**（11 月 20 日起，停在 u36000）、**新配方**（11 月 27 日起，最新存档 u7316）。11 月 29 日又排了一次从头训练，写这页时还没开始。

## 现在的结论

- **旧主线几乎不用前几局。** 读历史的注意力（决定看哪段历史的部分）卡死在固定位置上，换掉前几局的内容，出牌概率平均只变不到 1%，首选牌几乎不变。[根因诊断](../reports/history-root-cause-2026-11-12.md) · [换历史测试](../reports/main-kv-swap-2026-11-12.md)
- **信息是有的，模型内部也存了。** 旧主线的编码器里能解出 95% 的历史事实；理想的观察者看 3 局就能拿到"知道对手是谁"这份好处的 79%。但这份好处本身很小。[解码](../reports/history-answer-learnability-2026-11-14.md) · [可识别性](../reports/history-identification-2026-11-15.md)
- **大模型会随前几局改变出牌**：13 亿决策时，换掉前几局，出牌概率平均变 7.7%，同决策量附近的旧主线不到 1%。它同时换了读历史的结构、遮住部分汇总信息、加大了打分部分、换了学习率和对手池，分不出是哪一样起的作用。[对比评测](../reports/large-vs-old-1300M-2026-11-23.md) · [列出差异](../reports/gap-diagnostics-2026-11-27.md)
- **没有证据说这样打得更好。** 对 DanLM 评测时清空历史，最多让大模型少 0.06 级；带和不带历史的差 +0.021 [−0.014, +0.057]，分不出。[差距检查](../reports/gap-diagnostics-2026-11-27.md)
- **人造的弱习惯几乎不值得跨局记。** 每种 700 场，记前几局的价值是 −0.57 和 0.00 个百分点，区间跨零；强习惯值钱，但一局之内就看出来了。[跨局价值](../reports/habit-crossround-value-2026-10-18.md)
- **新配方会不会用前几局：没有测过。** 没有任何报告在它上面做过换历史或清空历史的检查。

## 试过什么，结果怎样

| 日期 | 做了什么 | 结果 | 报告 |
|---|---|---|---|
| 9-21～22 | 旧 MLP（M1）的监督实验：读本局历史、读前几局摘要，能否更准地猜别人的牌 | 本局历史 3 个种子 1 胜 2 负；跨局记忆 2 胜 1 负，"越打越会用"的区间全部跨零。两样都不采用 | [汇总](../reports/M2-next-run.md) · [猜牌](../reports/M2-belief-corrected.md) · [记忆](../reports/M2-memory.md) |
| 9-25 | 小 Transformer 离线学对手出牌，整场历史和只看最近 4 个事件比 | 这个规模上没有可测的好处 | [报告](../reports/behaviour-probe-2026-09-25.md) |
| 9-27 | 历史 Transformer 加"预测对手怎么接"的辅助任务 | 比不加约 +0.3 级（区间刚碰到零），之后保留；不是跨局证据 | [报告](../reports/history-response-results-2026-09-27.md) |
| 9-27 | 加大读历史的部分、加大对手池（各 400 万决策） | 都没有变强（−0.08 和 −0.10，区间跨零） | [报告](../reports/history-factorial-2026-09-27.md) |
| 9-29 | 旧主线 u2623：清空历史、只留本局、换成别场的前几局 | 换成别场只改变 0.08% 的首选；整场对打"全看"对"只看本局" −0.010 [−0.071, +0.053] | [报告](../reports/history-ablation-2026-09-29.md) |
| 9-30 | 给对手种下固定习惯，看模型能否学会利用 | 最弱一档里，理想观察者看整场认对 0.94、只看本局 0.69；但**直接告诉模型习惯**的那组反而低 0.084，没有继续跑第三组 | [校准](../reports/history-habit-phase0-2026-09-30.md) · [训练](../reports/history-habit-phase1a-2026-09-30.md) |
| 10-02 | 给编码器加辅助任务：猜下一手、猜手牌、猜结果 | 只加"猜下一手" −0.014，分不出；三个一起 +0.077，留下来 | [报告](../reports/aux-heads-2026-10-02.md) |
| 10-03 | 训练时给旧快照加上不同打法 | **计划，没有找到执行记录** | [计划](../reports/opponent-diversity-plan-2026-10-03.md) |
| 10-15、18 | 查旧主线的注意力：m5 以来的存档 | 每个头都只盯一个位置，落点由比赛决定、和当前手牌无关；从 m7 起选位置的参数在被测输入上收不到梯度 | [诊断](../reports/private-attention-diagnosis-2026-10-15.md) · [多样本复核](../reports/private-attention-audit-checkpoints-2026-10-18.md) |
| 10-15～16 | 从旧主线 u86800 分出三臂各训 5 亿决策：不改、只归一化 query、两样都归一化（QK-norm） | 两样都归一化解开了卡死，但 query 仍几乎相同，内部强度差 +0.006 [−0.046, +0.058]，没变强也没更会用历史 | [计划与执行](../reports/qknorm-ab-plan-2026-10-15.md) · [机制](../reports/qknorm-mechanism-2026-10-16.md) · [汇总](../reports/history-utilization-investigation-summary-2026-10-17.md) |
| 10-16 | 把注意力参数缩小（norm16），先离线核对、显卡核对，再短训 120 次更新 | 数值稳定、参数动得更多，但历史敏感度没有增加 | [离线](../reports/qknorm-plasticity-2026-10-16.md) · [显卡](../reports/qknorm-cuda-gate-2026-10-16.md) · [短训](../reports/qknorm-short-ppo-2026-10-16.md) |
| 10-16 | QK-norm 分支的模型打整场：看全部局对只看本局（近邻对手 / 差异大的旧对手） | 差异大的旧对手上原版 +3.91 个百分点，但没过预先定的门槛；norm16 −1.17，没有改善 | [近邻](../reports/qknorm-match-ablation-2026-10-16.md) · [差异大](../reports/qknorm-diverse-match-2026-10-16.md) |
| 10-16 | 同样的分支，只换前几局内容 | 约 350 个局面里首选各变 2 次，平均概率变化 0.40% 和 0.45% | [报告](../reports/qknorm-history-swap-2026-10-16.md) |
| 10-16 | 用简单统计，从前三局预测对手后面出什么 | 近邻对手测不出；差异大的旧对手有小幅好处（相对误差降 0.024%） | [近邻](../reports/public-history-predictability-2026-10-16.md) · [差异大](../reports/public-history-diverse-2026-10-16.md) |
| 10-16～17 | 逐层查：历史在哪里变弱；换几种融合方式 | 编码和读取里有线索，与手牌信息合到一起后难以读出；换融合能放大影响，但没有更有用 | [逐层](../reports/qknorm-history-stages-2026-10-16.md) · [融合](../reports/qknorm-fusion-isolation-2026-10-16.md) · [融合方式](../reports/qknorm-fusion-variants-2026-10-17.md) |
| 10-17 | 查训练数据和梯度 | 整场历史确实进入训练，奖励的梯度也能传到历史；弱使用在 10 月数值故障之前就有 | [报告](../reports/history-training-audit-2026-10-17.md) |
| 10-17 | 知道对手是谁，单步换招能多赢多少（冻结模型推演，逐步加大样本） | 没有稳定收益：中后盘 −0.68 个百分点（其中主要是估值噪声导致换错招）；更准的版本 +0.165，仍跨零 | [首轮](../reports/history-decision-value-2026-10-17.md) · [加样本](../reports/history-decision-stability-2026-10-17.md) · [千副](../reports/history-decision-precision-2026-10-17.md) · [中后盘](../reports/history-opponent-sensitive-tasks-2026-10-17.md) · [噪声](../reports/history-identity-diagnosis-2026-10-17.md) |
| 10-17～18 | 种下的习惯值多少：单步、残局整段、多快被认出、跨局记忆 | 单步接近零；极端的"爱过牌"残局整段 +8.96 个百分点，但本局内就认得出；需要跨局的弱习惯约等于零 | [单步](../reports/history-habit-value-2026-10-17.md) · [整段](../reports/history-habit-round-2026-10-17.md) · [辨认](../reports/habit-identifiability-2026-10-17.md) · [跨局](../reports/habit-crossround-value-2026-10-18.md) |
| 10-17 | "只在特定局面才出现的习惯"三步实验 | **计划，没有跑**（单轴习惯的前两步做了，见上行） | [计划](../reports/habit-attention-ab-plan-2026-10-17.md) |
| 10-18～20 | 把历史读取和手牌分开融合，从旧主线 u2623 各训 4,000 万决策 | 六次训练里四次已跑完、两次还在跑，**报告里没有评测结果**，之后也没找到 | [报告](../reports/fusion-split-habit-2026-10-18.md) |
| 10-20 | 查辅助任务是否盖过出牌目标 | 故障期四个批次上，"猜下一手"的梯度是出牌的 25～119 倍，3/4 批次方向相反；没有据此训练 | [报告](../reports/aux-loss-balance-screen-2026-10-20.md) |
| 11-12 | 旧主线 u184140、u195450：查机制、换历史；u195450 再用正确对手历史对打乱的历史打整场 | 卡死复现；读出近似常量；正确历史没有多赢（胜场 113 对 117，区间跨零） | [机制](../reports/history-root-cause-2026-11-12.md) · [换历史](../reports/main-kv-swap-2026-11-12.md) · [对局](../reports/main-matched-history-2026-11-12.md) |
| 11-13、15 | 旧主线的对手池里，对手到底像不像、历史能不能认出来 | 首选牌 7.8% 不同；知道身份的好处很小；公开历史 3 局可恢复 79% 的身份好处，但训练的探针没学会 | [当前池](../reports/filtered-history-diagnosis-2026-11-13.md) · [同手牌](../reports/filtered-identity-oracle-2026-11-15.md) · [辨认](../reports/history-identification-2026-11-15.md) |
| 11-14 | 离线重学怎么读历史 | 逐个事件处理再取最大值：94.7%；原来的读法约 50%。难点在"找对位置和怎么汇总" | [解码](../reports/history-answer-learnability-2026-11-14.md) · [读法](../reports/history-reader-mechanism-2026-11-14.md) |
| 11-14 | 用改进的读法预测对手下一步 | 训练集记住了、验证集变差，没有收益；真实身份也几乎无用 | [报告](../reports/history-next-prediction-2026-11-14.md) |
| 11-17 | 三层读取结构、遮部分汇总信息、新对手池，从旧主线 u234993 续训 | 通过预检，**没有正式训练过**，想法并入大模型 | [报告](../reports/sequence-decoder-nearest-pair-2026-11-17.md) · [提交记录](../reports/large-decision-trunk-plan-2026-11-18.md) |
| 11-20～27 | 大模型（第一步就遮），13 亿决策时换前几局 | 7.67%，旧主线 0.65%～0.94%；后两次对比评测没有做这项（数据盘没接） | [13 亿](../reports/large-vs-old-1300M-2026-11-23.md) · [17 亿](../reports/large-vs-old-1734M-2026-11-25.md) · [23 亿](../reports/large-vs-old-2332M-2026-11-27.md) |
| 11-27 | 大模型 u35588 的注意力体检；评测清空历史 | 三层只盯一个位置的比例是 1%、13%、10%，没有卡死；清空历史的影响见结论 | [体检](../reports/plateau-diagnostics-2026-11-27.md) · [清空](../reports/gap-diagnostics-2026-11-27.md) |
| 11-27 起 | 新配方从头训练，贡牌信息还给模型，其余仍要从历史里读 | 跨局使用没有测过；读公共历史的三层仍有约 180～250 个单元不响应 | [报告](../reports/from-scratch-run-2026-11-27.md) |

较早报告里有两处后来被更正的说法：9 月 29 日的"没有可测量的依赖"过强，准确说是内容影响很弱、没有强度收益（[10-17 更正](../reports/history-utilization-investigation-summary-2026-10-17.md)）；10 月 17 日的汇总写过融合是根因，[后续筛查](../reports/history-decision-value-2026-10-17.md)更正为尚未确定。

## 和代码的关系

当前训练脚本里打开的（11 月 29 日排队的那次，与新配方相同）：

- `--private-decoder-layers 3 --private-query-slots 4`：三层读取结构，自带 QK-norm（让注意力不容易卡死的归一化），在 `train/history_decoder.py`。
- `--private-obs-mode card_counter_tribute --obs-mask-warmup-updates 0`：遮住"各家出过什么、上一手是什么"等汇总，从历史里读；**保留**自己的手牌、没见过的牌、各家剩几张、当前这一圈、贡牌和已知持牌（`train/history_decoder.py` 的 `OBS_KEEP_SLICES`）。
- `--aux-heads next,belief,outcome`（续训时加 `lead`）、`--response-mode auxiliary`：辅助任务，在 `train/history_aux.py`、`train/history_response.py`。
- `--population-archive-filter nearest_pair`：对手池按打法差异保留旧快照，在 `train/history_population.py`。

没有打开的：`--private-qk-norm`（旧单层读取用的，现在这套配置里要求为 `none`）、`--private-fusion split`、`habit_pack`/`habit_view`（种习惯的训练，`train/history_habit.py`）、`--window`。10 月三臂实验的 `query_norm`/`qk_norm` 两个开关在一个没合并的分支上，现在的代码里没有；现在只有 `private_qk_norm`。

检查工具只剩 `eval/private_attention_audit.py`。`train/history_sequence_migrate.py`、`eval/history_habit_eval.py` 和 `bench/` 里的换历史、探针脚本在 11 月 29 日删掉了，可以从提交 `767f7f9` 取回（[清理记录](../reports/code-cleanup-2026-11-29.md)）。

## 还没弄清的

- 新配方和 11 月 29 日这一轮会不会用前几局。
- 大模型对前几局的反应（7.7%）是学到了对手的特点，还是只是输入变了输出跟着变。
- 10 月 18～20 日分开融合的实验，评测结果在哪里，有没有做完。
- 有没有既需要跨局记忆、又值得针对的对手；条件性习惯这一步没有做。
- 注意力最初为什么卡死，没有定位到唯一原因。

## 怎样维护这一页

- 新报告改变了结论，就改「现在的结论」，并在表里加一行；更新号一定写明是哪条线。
- 带日期的报告是证据，不改写；发现旧说法错了，在这里写更正并链接。
