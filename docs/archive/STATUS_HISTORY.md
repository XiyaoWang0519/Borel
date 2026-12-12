# 历史状态记录

## 2026-12-12 替换的训练进度读数

| 作业 | 做什么 | 状态 | 怎么查 |
|---|---|---|---|
| Velocity 作业 24146（`scale-bplus-2026-12-07`） | **Borel 1 Lemma**，两张 L40S | **在跑**，从 u21221 接续。12-12 14:38 已完成第 23,358 次更新。4,208 → 6,176 决策/秒 | `bash .work/velocity-bplus-2026-12-07/poll.sh` 或 W&B 的 `-refresh` 记录 |
| CloudRift（`scale-c-2026-12-07`） | **Borel 1 Theorem**，两张 RTX PRO 6000 Blackwell | **在跑**，从 u26892 接续。12-12 14:24 已完成第 28,992 次更新。4,582 → 6,352 决策/秒 | `bash .work/cloudrift-c-2026-12-07/poll.sh` 或 W&B 的 `-refresh` 记录 |

## 2026-12-12 替换的原始启动说明、旧状态和待办

现在集群上在跑的是 **Borel 1 Lemma 大规模长跑**（作业 23881，12 月 7 日 02:58 接棒开训）：**4,326 万参数**（出牌网络 3,307 万 + 价值网络 1,020 万），在每局摘要 + 4 轮军师 + 不遮挡 + TF32 上合入 **15 点数结构化前端 + 候选直读** 与旧快照 CPU 卸载，不设上限一直跑，已接入 W&B 实时看板。最新评测 u7688（5.04 亿决策）对 DanLM **+0.117 [+0.080, +0.154]**，已经赢过 DanLM；和 Sketch u36000 直接对打只低 0.043 级 [0.010, 0.076]。[启动记录与评测](../reports/bplus-run-2026-12-07.md)
12 月 7 日 19:36 起另有一条线在租来的机器上跑：**Borel 1 Theorem（9,216 万参数**，配方和 Lemma 相同，只放大模型），用 CloudRift 给的 1,000 美元补助，两张 RTX PRO 6000，最晚跑到 12 月 17 日，已接入 W&B。最新评测 u5828（3.82 亿决策）对 DanLM +0.007 [−0.030, +0.041]；和同训练量的 Lemma 直接对打 −0.041 [−0.074, −0.007]。更早的 2.52 亿、3.01 亿决策两个点借 DanLM 比是 Theorem 领先，所以到现在没有证据说它比 Lemma 学得快。[启动记录和评测](../reports/c-tier-run-2026-12-07.md)

| 首次启动作业 | 做什么 | 截至 12 月 8 日的状态 | 怎么查 |
|---|---|---|---|
| 23881（`scale-bplus-2026-12-07`） | **Borel 1 Lemma（4,326 万参数）**从头长跑：15 点数前端（`D=192, L=4, H=8`）+ 候选直读 + 4 轮 384 宽军师 + 2048 决策主干 + 每局摘要 + Critic `1536×4` + 不遮挡 + TF32 + `mb=4` + 旧快照 CPU 卸载；2 张 L40S，不设上限一直练到放 `STOP`，已接入 W&B 实时看板 | **在跑（第一段），正常。** 节点显卡门禁 395 项全过；03:32 已到 u71（465 万决策），最近 50 次更新中位数单步 14.8 秒（采样 4.7 + 学习 10.6），解释方差 0.62，熵 1.13，0 重试、0 非有限值。第一段约 12 月 8 日 02:30 结束并自动续交 | `bash .work/velocity-bplus-2026-12-07/poll.sh` 或 W&B 看板 |
| CloudRift（`scale-c-2026-12-07`） | **Borel 1 Theorem（9,216 万参数）**从头长跑：配方同 Lemma，历史编码 `256×6`、15 点数前端 `256×6`、军师 `512×6`、出法编码 384、Critic `2048×4`，种子另取；2 张 RTX PRO 6000（每小时 3.98 美元），期限 12 月 17 日 19:26，已接入 W&B | **在跑，正常。** 开训前显卡测试 395 项全过；20:07 到 u149，每次更新 12.2 秒（一天约 4.4 亿决策），解释方差 0.58，0 重试、0 非有限值。每 2 小时传精简版、每 6 小时传完整存档到和 Lemma 相同的仓库，第一份 20:07 已传到并核对。训练退出、最后一次上传做完后 10 分钟，机器自己关机（12 月 7 日 21:02 起；要停下来改东西再续跑，先在运行目录放 `NO_AUTO_TERMINATE`） | `bash .work/cloudrift-c-2026-12-07/poll.sh` 或 W&B 看板 |

每段最多跑 24 小时，跑完自动交下一段；同步成功后自动保留每 5 亿决策完整存档（加最新 2 份）与每 1 亿决策精简存档（~496 MiB），并每小时传精简版、每日传 1 份完整可续训备份到远端。想让它停，在服务器的运行目录放一个 `STOP` 文件。[启动记录](../reports/bplus-run-2026-12-07.md)

- 盯 Lemma（作业 23881）第一段运行与约 12 月 8 日 02:30 的自动续交和续跑；对 DanLM 的评测每次 4,000 副（u1984 −0.323、u3844 −0.150、u4588 −0.091、u4836 −0.017 已测；GitHub 定时任务在本仓库从没触发过，靠推到 `eval-request` 分支或在 Mac 上手动评），结果进 W&B，并与 23860、11 月 30 日线对照。
- 盯 Theorem（CloudRift）：1.30 亿、2.52 亿、3.01 亿决策三个点借 DanLM 比，Theorem 不低于同训练量的 Lemma；3.82 亿决策直接对打，Theorem 略低（−0.041）。**止损规则 12 月 8 日晚改了（你的决定）：默认把补助跑完到 12 月 17 日，弄清放大到约 1 亿参数有没有帮助。** 5 亿决策那一点（u7688，约 12 月 9 日 01:00）照常评，只记录不停机；10 亿决策（约 12 月 10 日凌晨）再和同训练量的 Lemma 比，只有明显更差才来问你。[启动记录和评测](../reports/c-tier-run-2026-12-07.md)

## 2026-12-12 切换前的进度快照

12 月 8 日 19:20 读 Theorem 的心跳：在跑，到 u6209（4.07 亿决策），每次更新 13.75 秒。Lemma 这次没有查集群队列（上一次是 12 月 7 日 19:01，只有 23881 在跑）；它 12 月 8 日 18:29 传出了 u7688（5.04 亿决策）的精简存档，那时还在跑。下表“状态”一栏是开训当天的记录。

## 2026-12-11 Lemma 续训排队记录

12 月 11 日 13:36（多伦多时间）查 Velocity，Lemma 续训作业 24140 已排队。上一段 24105 在 12 月 10 日 19:57 因存档同步超时退出。完整存档 Lemma u16244（10.65 亿决策）通过校验。当时训练节点因任务清理失败正在排空，尚无预计开跑时间。

## 2026-12-11 更新 Botzone 对打结果前的摘要节选

目前测完最强的是 **Borel 1 Sketch** 终版 **u36000**（11 月 30 日线，23.59 亿决策）：20,000 副牌对 DanLM 每局 **+0.200 级 [+0.184, +0.215]，胜率 52.03%**，已经稳定赢过 DanLM；它也是 Botzone 上的 v9 和牌桌网页默认的对手。[12 月 5 日评测](../reports/greedy-fresh-u33728-2026-12-05.md)

> 2026-11-29 已归档。以下保留历史记录原文；路径、命令和“待办”事项可能已不存在（见[代码清理记录](../reports/code-cleanup-2026-11-29.md)）。当前状态见 [STATUS.md](../STATUS.md)。

这是 2026 年 11 月 19 日改写前的 `STATUS.md` 全文，原样保留，按日期倒序记录到当天为止的各项进展。
当前状态见 [STATUS.md](../STATUS.md)，术语见 [GLOSSARY.md](../GLOSSARY.md)。下面的相对链接仍然有效。

---

# 2026-11-29 至 12-06：STATUS.md 改写时移出的段落

2026 年 12 月 7 日统一整理时，从 `STATUS.md` 移出的开头、“最近一周的变化”和“下一步”原文，写于 12 月 6 日凌晨，原样保留。其中“23810 在跑”“路线 A 待合并、尚未启动”等说法已经过时，见 [路线 A 启动记录](../reports/routea-run-2026-12-06.md)。

更新于 2026 年 12 月 6 日（多伦多时间）。看不懂的词查 [GLOSSARY.md](../GLOSSARY.md)。更早的逐日记录在 [archive/STATUS_HISTORY.md](STATUS_HISTORY.md)。

<!-- 维护规则（给 AI 看）：每次更新都改写相应小节，不要在开头追加段落；“现在在跑什么”必须与事实一致；过期内容整段移到 archive/STATUS_HISTORY.md；数字都要有报告链接；存档号一定写明属于哪条训练线；全文保持在 140 行以内。 -->

### 一句话

旧主线的 u195450 和外部强手 DanLM 对打每局输 0.13 级，单局胜率 47.1%；下面 11 月 30 日这一轮的 u16740（−0.056）已经更好：两者直接对打 4,000 副（旧主线用它训练时的出法），u16740 每局多赢 0.145 级 [0.109, 0.181]。[对打记录](../reports/h2h-u16740-u195450-2026-12-03.md)
新配方（11 月 27 日从头训练）用旧主线十分之一以下的训练量打到每局 −0.28 级，练到中途停了，还没有超过旧主线。
11 月 30 日这一轮练完了，终版 u36000（23.59 亿决策）用 20,000 副牌对 DanLM 每局 **+0.200 级 [+0.184, +0.215]，胜率 52.03%**，和 u33728（+0.198）同牌比没有差别（+0.001 [−0.018, +0.023]）。Botzone 上 12 月 6 日起是 u36000（v9，不开搜索）。[12 月 5 日评测](../reports/greedy-fresh-u33728-2026-12-05.md) · [Botzone](../reports/greedy-fresh-u27652-2026-12-04.md)
这一轮 12 月 5 日 16:34 练满 36,000 次更新正常结束（作业 23764），终版存档 u36000 还没评测。新架构（“军师”打分器，4 轮，不遮挡，不设训练目标）作业 23810 同一分钟接上这 2 张卡，开头的显卡测试全部通过，从零开始训练。另有一轮“不遮挡”对照在付费额度上跑（见第 1 节）。

### 1. 现在在跑什么

| 作业 | 做什么 | 状态 | 怎么查 |
|---|---|---|---|
| 23764（`full-actions-greedy-fresh-2026-11-30`） | 同一轮训练的最后一段：完整出法、下一墩领出预测、旧存档座位取最高分、新的打分方式；2 张显卡，目标 36,000 次更新 | **已结束。** 五段分别在 u8809、u17489、u25807、u34309、u36000 结束；23764 于 12 月 5 日 16:34 正常退出，存档 u36000 已归档，没有续交 | `bash .work/velocity-greedy-fresh-2026-11-30/poll.sh` |
| 23810（`router4-fresh-2026-12-05`） | 新架构从头训练：“军师”打分器 4 轮（每轮参数各自独立，宽 256），critic 加宽到 1024×3，不遮挡，Gemini 写的显卡加速打开；2 张显卡，不设目标，一直练到放 `STOP` | **在跑（第一段）。** 12 月 5 日 16:34 开始，显卡测试 135 通过；12 月 6 日 00:00 前查至 u2119（1.39 亿决策），集群实测每次更新 12.0 秒，已拉回 u2108 测得对 DanLM −0.607 级 | `bash .work/velocity-router4-2026-12-05/poll.sh` |
| 不遮挡对照（12 月 4 日起） | 同一配方和种子，但把公开的牌型摘要全部给模型看；用 HF、Modal 的额度 | **已手动停止。** 12 月 6 日 01:32 按牌主决定停止 Modal `gz-unmasked`（已确定不遮挡路线，省下余量做架构验证），跑至约 u32157，最新留存存档 `u32116`（21.05 亿决策） | Modal 卷 `gz-unmasked/run/keep/`；[进展](../reports/greedy-fresh-u33728-2026-12-05.md) |

“决策”就是模型出一次牌，用来衡量训练量。“u7316”表示第 7316 次更新后存下的模型（存档）。
每段最多跑 24 小时，跑完自动交下一段。同步连续 4 小时不成功才会停（时限只在一次失败的同步结束时检查，所以真正停下最晚约 4 小时 26 分钟），那样停下的不会自动续交，要手动重新提交。想让它停，在服务器的运行目录放一个 `STOP` 文件。[启动记录](../reports/greedy-fresh-run-2026-11-30.md)

已经停下的训练：

- **完整出法那轮（11 月 29 日）：** 作业 23393 在 11 月 30 日 01:21 开始，08:04 因为往主目录同步卡住停下，保住 2,334 次更新（1.53 亿决策）。12 月 4 日复核了后来补测的 u2232，在 4,000 副牌上对 DanLM 每局 −0.614 级 [−0.651, −0.577]。续跑作业 23440 排过队，11 月 30 日晚按你的决定取消，改为从头再练；存档和脚本保留。[启动记录](../reports/full-actions-run-2026-11-29.md) · [评测复盘](../reports/recent-training-runs-2026-12-04.md)
- **新配方（11 月 27 日那轮）：** 第二段（作业 23275）因为往服务器主目录同步文件卡住，11 月 29 日 09:41 停下，可用的最新存档是 u7316（4.79 亿决策）。续跑作业 23376 排过队，11 月 29 日晚按你的决定取消，存档保留。[停下的经过](../reports/from-scratch-run-2026-11-27.md) · [取消](../reports/full-actions-run-2026-11-29.md)
- **加宽版（旧报告里叫“大模型”）：** 11 月 26 日跑完全部 36,000 次更新，最终存档 u36000（23.59 亿决策），之后没有接着练。[记录](../reports/large-decision-trunk-plan-2026-11-18.md)
- **旧主线：** 11 月 17 日起暂停，停在 u234993（154 亿决策）。[当时的记录](STATUS_HISTORY.md)


### 3. 最近一周的变化

- **11 月 30 日，从头再练：** 当天给训练加了两样：旧存档坐的座位（平均每桌 1.5 个，对手和搭档都算）改成出自己打分最高的牌，以前按概率出、弱 0.33 到 0.37 级；打分时同一次出牌的局面信息只算一次（只影响速度）。正在训练的模型自己的座位仍按概率出，因为那是训练数据。你决定带着这些改动从头训练，作业 23470 当晚 23:31 开跑，23440 取消。对棋力的影响等这一轮的评测。[启动记录](../reports/greedy-fresh-run-2026-11-30.md)
- **11 月 30 日，清理集群主目录：** 旧存档按每 1 亿决策留一个，留下 285 个（53 GiB），在移动硬盘上另存了一份并逐个核对过；删掉 2,845 个（554 GiB）。主目录可用空间从 326 GB 变成 723 GB。当前作业的目录没有碰。[记录第十一节](../reports/repo-reorg-2026-11-29.md)
- **11 月 29 日，完整出法：** 训练默认让模型选所有合法出法，红桃级牌（配子）单出或成对可以报成小牌，抗贡时谁亮了大王也能看见。还没有任何模型用它练过，对棋力的影响没测过。随后提交了作业 23390；11 月 30 日凌晨换成 23393，预测头从第一步就带（见第 1 节）。[改动](../reports/play-support-review-2026-11-29.md) · [启动记录](../reports/full-actions-run-2026-11-29.md)
- **11 月 29 日，代码清理：** 删掉 182 个没人用的文件，代码少 37.6%，训练、评测和旧模型加载不受影响，需要时可以从提交 `767f7f9` 取回。[记录](../reports/code-cleanup-2026-11-29.md)
- **11 月 29 日，整理文档和代码：** 历史记录移到 `archive/`，新增 `topics/` 专题汇总，报告索引重做；评测命令不写输出位置时不再覆盖旧结果，修了七个小毛病，没有改名也没有动规则引擎。整理前后在同样的牌上打分和选牌逐位相同。整理中发现规则文档和引擎有六处对不上，你当晚逐条定了：四处改文档，一处补了 Python 接口，两个没人读的设置项等作业跑完再删。[记录](../reports/repo-reorg-2026-11-29.md) · [文档地图](../README.md)
- **11 月 29 日，读牌局加重打：** 换掉我方的一步牌重打约 4.7 万次，找到三条线共同的弱点：后半局轮到自己领出时选错牌型。[记录](../reports/decision-replay-review-2026-11-29.md)
- **11 月 29 日，试着挑还牌：** 用推演挑还贡的牌，没有超过固定规则，不接入训练。[记录](../reports/back-return-trial-2026-11-29.md)
- **11 月 27 日，新配方从头训练：** 六个改动一起放，针对打分部分大部分单元不响应（从不输出、白占位置）；第二段起加了第七个，预测下一墩谁领出。约 3 亿决策时是每局 −0.440 级。[记录](../reports/from-scratch-run-2026-11-27.md)
- **11 月 27 日，两项检查：** 没有查到旧主线停滞是因为“学僵”（练久了学不动）或“存档互相克制、兜圈子”（更小的循环排除不了）；评测方法造成的偏差合计在 0.06 级以内。[停滞](../reports/plateau-diagnostics-2026-11-27.md) · [差距](../reports/gap-diagnostics-2026-11-27.md)


### 6. 下一步和等你决定的事

**不用你决定，会接着做：**

- 11 月 30 日那一轮 12 月 5 日 16:34 练满 36,000 次更新结束。接下来按惯例精简并备份存档；终版 u36000 已评测（见上）。
- **新架构（“军师”打分器）12 月 5 日按你的决定提交（作业 23810）**：4 轮，不遮挡，不设训练目标，一直练到你叫停。源码是提交 6a78bd8，含 Gemini 写的显卡加速：打分器里两处注意力换成手写的显卡程序（仍是 32 位精度、权重和存档格式不变），某个辅助预测只算真正出的那步牌（损失不变）。Gemini 在 2 张 L40S 上从头试跑 45 次更新：每次更新 14.5 秒降到 11.0 秒，显卡内存峰值 32.6 GB 降到 23.2 GB，没有非有限值；同款卡上现在的配方是每次 7.05 秒，新架构约慢 1.6 倍（之前没加速时是 2.07 倍）；集群上现在的配方每次约 9.6 秒，照比例新架构约 15 秒一次（推算，集群上还没实测）。开头会在分到的显卡上先跑打分器的全部测试。[计划](../reports/loop-transformer-plan-2026-12-04.md)
- **提速工程与下一代路线 A 计划（12 月 6 日更新）**：PR #16 三项提速（提交 `33ace95`）在 Modal 2× L40S 完成全套验证：CUDA 门禁 134 通过 0 失败；在 23810 真实存档 `u2108` 上复核 `--tf32` 数值与梯度过关（8,453 个多候选决策非平手翻转 0 次，梯度余弦 >0.99997）；整步耗时从 11.08 秒压到 **`8.52` 秒（快 23.2% / 1.30 倍，峰值显存 25.1 GiB，0 非有限值）**。`u2108` 长历史稳态拆解（`prefix≈617`）显示开 TF32 后 `candidate_router` 占 47.8%、`private_decoder` 占 31.9%、`stream_encoder` 13.0%。牌主拍板提前启动下一代**路线 A（本局完整原流 + 过往局按座位高维摘要）**并停掉 Modal 不遮挡对照留出测速额度；路线 A 已写成代码并通过单元测试（分支 `route-a-round-summary`，待你合并；显卡路径测试还没跑，尚未启动训练）。[路线 A 计划](../reports/route-a-round-summary-plan-2026-12-06.md) · [速度专题](../topics/speed.md) · [摸底与决策](../reports/speed-diag-router4-2026-12-05.md)
- 等到没有作业需要续训时，删掉规则引擎里两个从来没人读的设置项（`pass_a_requires_owner`、`shuffle_limit`）。现在不能删：一动引擎文件，正在跑的训练就续不上了。

**等你决定：**

- 要不要把“打开主目录文件卡住”这件事告诉集群管理员：根子在别人的作业，我们只能绕，证据已经整理好。[经过和实测](../reports/full-actions-run-2026-11-29.md)
- 训练节点内存里我们账号下留着 170 GB 旧文件（旧主线 139 GB），要不要核对后清掉。
- 加宽版的最终存档 u36000 要不要评测（没有评过）。
- 加宽版“换掉前几局”的检查要不要补做（要接上那块外接硬盘）；新配方也没有做过。
- 加宽版要不要接着练（没有找到任何决定）；新配方 u7316 的续跑已按你的决定取消，以后想恢复可以重新提交。
- 把搜索的收益教给模型（搜索蒸馏）的计划，10 月 6 日写好后一直在等你。它当时依据“搜索的好处没有随模型变强而缩小”，之后的测量显示在缩小（见第 2 节）。[计划](../reports/search-distillation-plan-2026-10-06.md)
- 进贡和还贡要不要让模型学：现在一直按固定规则，两次试学或试换都没有超过它。[专题](../topics/action-set-and-botzone.md)

---

# 2026-11-19 至 11-29：改写前的 STATUS.md 原文

更新于 2026 年 11 月 29 日。看不懂的词查 [术语对照表](../GLOSSARY.md)。
11 月 19 日以前的逐日记录原样保存在 [STATUS_HISTORY.md](STATUS_HISTORY.md)。

## 一句话

主线模型已经训练了 154 亿个决策，和 DanLM 打仍然略输（每局约 −0.13 到 −0.15 级），
最近几十亿个决策没有再变强。我们判断瓶颈可能在模型的"决策部分"太小，
11 月 20 日起从头训练一个更大的新模型：前三段已正常跑到 u12981（约 8.51 亿决策），
第四段（22947）于 11 月 23 日 06:19 正常收尾在 u17465；第五段（22976）于 11 月 23 日 17:56 正常收尾在 u21979（14.40 亿决策）；第六段（23009）排了约 32 小时后于 11 月 25 日 01:45 开始、13:21 正常收尾在 u26459（17.34 亿决策，目标的 73.5%）；第七段（23150）于 11 月 25 日 19:28 开始、11 月 26 日 07:04 收尾在 u31928；第八段（23175）紧接着开始，**11 月 26 日 15:40 跑完全部 36,000 次更新（23.59 亿决策），训练结束，服务器上没有我们的作业在跑或排队。**
11 月 23 日做了第一次对比评测：同样 13 亿决策，新模型对 DanLM 是每局 −1.01 级，比旧主线同决策量的存档高 0.36 到 0.38 级，
按同样显卡时间折算也高 0.22 级。离 DanLM 还远，训练继续。
旧结构改进版已放弃。

11 月 29 日本地修复了训练默认候选的同牌低报。在已审计的残局，训练、真人选牌和 Botzone 原裁判都能选择同五张牌报三个 5 或三个 9；前者让队友直接走完。平均棋力待测。[实际入口复验](../reports/play-support-fixes-2026-11-29.md)

同日从原裁判反查还发现，Botzone 接受单张或成对的纯配子降报，修复前 Botzone 候选沿用 house 的级牌点数。在同一残局，♥7 报 5 能让队友用单 8 接牌。训练默认的花色约简也会合并公开出牌记录不同的自然对子。[反向核查与覆盖范围](../reports/play-support-followup-2026-11-29.md)

同日后续修复已在本地通过原裁判复验。训练默认保留所有 house 牌面组合和合法报法；Botzone 也保留纯配子报点、三带二副点和实际出的实体编号，单张配子同点不同声明花色按一种报法处理。650 手牌的训练候选逐项吻合 Full，39 副原裁判整局正常结算。此前的训练权重尚未用新动作集重训。[候选、公开信息与残局复验](../reports/play-information-2026-11-29.md)

同日复查后又改了四处，其中两处取代上一段对 Botzone 的描述：house 规则现在允许配子单出或成对时报成小牌（此前只有 Botzone 入口允许，训练选不到）；抗贡时谁亮了大王进入了模型观测，输入维度不变；Botzone 入口不再按两副牌的编号拆分候选，模型输入与训练时一致；三带二用两张配子当对子时只算一手，不再保留副点。旧权重在旧规则下训练，和新 house 下的评测不能直接比。[复查记录](../reports/play-support-review-2026-11-29.md)

11 月 29 日 19:48（多伦多时间）已在 Velocity 排上用新出法集合从头训练的作业 23390，配置与 11 月 27 日那轮相同，预计 11 月 30 日 03:05 启动；写这条时还没有开始跑，没有结果。11 月 27 日那轮的续跑作业 23376 已取消，存档保留。[启动记录](../reports/full-actions-run-2026-11-29.md)

11 月 29 日还清理了一次代码：删掉 182 个已经没有任何在用入口引用的文件（做完的一次性诊断脚本、旧 MLP 的 PPO 训练、旧 RunPod 编排等），代码少了约 38%。训练、评测、出牌端和旧模型的加载都没有受影响；旧报告里提到的脚本可以从提交 `767f7f9` 取回。[清理记录](../reports/code-cleanup-2026-11-29.md)

## 1. 模型现在多强

主要看和 DanLM 打复式的每局级差，正数表示我们赢。

| 模型 | 训练量 | 对 DanLM 每局级差 | 牌数 | 来源 |
|---|---:|---:|---:|---|
| m7（u73780） | — | −0.334 | 4,000 副 | [10 月汇总](../reports/strength-summary-2026-10-04.md) |
| u86800 | — | −0.312 | 4,000 副 | [10 月 15 日记录](../reports/main-gradient-blowup-2026-10-15.md) |
| **u195450（目前最强）** | 约 128 亿决策 | **−0.131** | 20,000 副 | [11 月 17 日报告](../reports/main-u234993-danlm-2026-11-17.md) |
| u234993（主线最新） | 154 亿决策 | −0.154 | 20,000 副 | 同上 |

- u234993 比 u195450 低 0.023 级，区间 [−0.044, −0.003] 不含 0。也就是说，多训练的 26 亿个决策
  没有带来进步，甚至略退。
- 单局胜率约 47%。赢的时候和输的时候平均升降的级数差不多，所以差距主要在**赢的局数少**，
  不在进贡，也不在输赢的幅度。
- 打牌时加搜索（临时推演几步再出）能再提高约 0.08 到 0.3 级，提高多少看模型。
  Botzone 上跑的是加了搜索的版本。

前两行用的是 4,000 副牌，后两行用的是另一批 20,000 副牌，不同批次之间只能粗略比较。

新的大模型（从头训练，还在早期）和旧主线同训练量的存档对比，同一批 20,000 副牌，11 月 23 日重新打的：

| 模型 | 训练量 | 对 DanLM 每局级差 | 单局胜率 |
|---|---:|---:|---:|
| **大模型 u19840** | 13.00 亿决策 | **−1.009** | 30.0% |
| 旧主线 u19840 | 13.00 亿决策 | −1.388 | 23.4% |
| 旧主线 u20264 | 13.28 亿决策 | −1.374 | 23.6% |
| 旧主线 u26040（同样显卡时间的折算点） | 17.07 亿决策 | −1.226 | 26.2% |

- 同样 13 亿决策，大模型高 0.380 级 [+0.358, +0.401]（对 u19840）和 0.365 级 [+0.344, +0.386]（对 u20264）。
- 大模型训练得慢一些。按同样的显卡时间，旧模型能到约 17 亿决策；和那个存档比，大模型仍高 0.216 级 [+0.195, +0.239]。
- 这一跑同时加大了决策部分、遮住了记牌信息，旧主线早期的配方也和现在不同，所以这是粗略参照，分不开是哪一样起的作用。
- 详见 [11 月 23 日报告](../reports/large-vs-old-1300M-2026-11-23.md)。
- **11 月 25 日加测（17.34 亿决策，u26459）：** 大模型到了 −0.766，胜率 34.7%，比 13 亿时高 0.244 级 [+0.222, +0.266]。
  比旧主线 17.07 亿和 18.04 亿的存档高 0.460 [+0.438, +0.483] 和 0.426 [+0.403, +0.448]；
  按同样显卡时间折算（旧主线约 23 亿决策，−0.932）高 0.166 [+0.145, +0.189]。详见 [11 月 25 日报告](../reports/large-vs-old-1734M-2026-11-25.md)。
- **11 月 27 日第二次约定对比（23.32 亿决策，u35588）：** 大模型到了 −0.476，胜率 39.3%，比 17 亿时高 0.290 级 [+0.268, +0.313]。
  比旧主线同决策量的 u35588（−0.867）高 0.391 [+0.370, +0.413]；
  按同样显卡时间折算（旧主线约 29 亿决策，−0.715）高 0.239 [+0.217, +0.261]。
  三个检查点的领先幅度都明显大于零，但看不出在变大还是变小。详见 [11 月 27 日报告](../reports/large-vs-old-2332M-2026-11-27.md)。

## 2. 现在在跑什么

截至 11 月 25 日 17:37（多伦多时间）。

| 作业 | 做什么 | 状态 |
|---|---|---|
| 23175 | 新大模型第八段（最后一段，从 u31928 起），2 张 L40S，开着 MPS | **已完成**，11 月 26 日 07:04 → 15:40，到 u36000（2,359,296,000 决策），正常退出，没有再续交。归档 `archive/u36000.pt` |
| 23150 | 新大模型第七段（从 u26459 起），2 张 L40S，第一段开着 MPS 的 | **已完成**，11 月 25 日 19:28 → 11 月 26 日 07:04，到 u31928，正常退出 |

- **11 月 27 日 04:19 查：训练已全部跑完。** 第七、八段日志无报错，MPS 两段都正常开启和关闭，换段没有排队。
  最后 500 次更新的中位数是采样 2.93 秒、学习 4.50 秒；熵 0.43，EV 0.76，KL 0.006。
  开 MPS 后每次更新（采样加学习的中位数）从 9.10 秒降到 7.42 秒，约快 1.23 倍；整段墙钟算是 9.32 秒降到 7.63 秒，约 1.22 倍。
  这是前后两段的对比，不是同时对照，但两段配置只差 MPS。
- 第六段 `23009` 已正常跑完（11 月 25 日 01:45 → 13:21，之前排队约 32 小时），从 u21979 到 **u26459**，已归档 `archive/u26459.pt`，日志无报错，显存分配 0 次重试，并自动续交 `23150`。
  最近 300 次更新的中位数是采样 3.77 秒、学习 5.38 秒；熵 0.44，EV 0.74，KL 0.009。
- 第五段 `22976` 已正常跑完（11 月 23 日 06:21 → 17:56），从 u17465 到 **u21979**，已归档 `archive/u21979.pt`，日志无报错，并自动续交 `23009`。
- 排队原因（11 月 24 日 10:20 查）：3 张显卡都空着，但我们最近用得多，公平份额在排队的人里最低（0.024）；
  另一位用户的高优先级 CPU 作业占了 216 个 CPU 里的 160 个。用 `sbatch --test-only` 问过调度器，把 CPU 申请从 32 减到 24 或 16 也不会更早开始。没有改动任何作业。
- 11 月 24 日 13:00 再查：3 张显卡已被另外两位用户的作业占用（一个 2 张、一个 1 张），占 2 张的那个最晚 20:34 到时限，之后轮到我们。
- 11 月 24 日 23:27 再查：20:34 没有轮到我们。现在 3 张显卡全空，卡住的是 CPU：216 个里 194 个被不用显卡的作业占着
  （一位走优先账户的用户占 162 个，另一位占 32 个），只剩 22 个，我们要 32 个。
  排在我们前面的还有另一位用户的一个 2 小时作业（2 张显卡、109 个 CPU），预计 11 月 25 日 10:34 开始，我们排在它之后的 12:35。
  我们的优先级里，公平份额这一项只有 2,381 分（那位优先账户用户是 80,952 分）；排队时间这一项在涨，现在 12,272 分，满分 20,000。
  又用 `sbatch --test-only` 试了少要 CPU（22 或 16 个）和缩短时限，调度器没有给出更早的开始时间，但这个试算对新作业不太准，不能当定论。没有改动任何作业。
- 11 月 25 日 01:15 再查：23009 仍在排队，排队原因变成"等资源"，调度器预计 11 月 25 日 08:51 开始（这个预计又变了，只能当参考）。
- 11 月 25 日 01:15：把 MPS 加回了续跑脚本（MPS 让同一张卡上的多个进程同时用卡，而不是轮流用；十月旧主线开着它，当时实测快 9% 到 13%，
  11 月换启动脚本时漏掉了）。只改了启动脚本，没有改训练代码。23009 用的是提交时保存的旧脚本，不受影响；**从 23009 之后的下一段起生效**。
  MPS 起不来或训练中途因它出错，脚本会自动退回不开 MPS 继续跑。大模型上快多少还没有测，要等那一段跑起来再看。
  记录在[大模型方案](../reports/large-decision-trunk-plan-2026-11-18.md)末尾。
- 上一段（22976）：显存分配 0 次重试。最近 300 次更新的中位数是采样 3.90 秒、学习 5.62 秒，合约 9.5 秒一次、6,900 决策/秒；
  熵约 0.47，EV 约 0.73，KL 约 0.007。
- 第三段 `22929` 已正常跑完（11 月 22 日 07:08 → 18:44），从 u8667 到 **u12981**（约 8.51 亿决策），
  已归档 `archive/u12981.pt`，并自动续交 `22947`。`22947` 于 11 月 23 日 06:19 收尾在 u17465，
  已归档 `archive/u17465.pt`，并自动续交 `22976`（06:21 开始）。
- 第二段 `22912` 已正常跑完（11 月 21 日 19:32 → 11 月 22 日 07:08），从 u4327 到 **u8667**
  （约 5.68 亿决策），已归档 `archive/u8667.pt`，并自动续交 `22929`。
- 第一段 `22320` 已正常跑完 12 小时段（多伦多时间 11 月 21 日 03:52 → 15:27），推进到 **u4327**
  （约 2.84 亿决策，占目标 12.0%），已归档 `archive/u4327.pt`。全程 0 个非有限值，
  平均壁钟速度约 **6,809 决策/秒**，单 rank 显存峰值 4.36 GiB allocated / 4.93 GiB reserved
  （0 次分配重试），`obs_mask_prob` 全程 1.0，熵从 1.56 降到 0.57，EV 升至 0.71。
- 自动续交的 `22906` 在启动 32 秒后退出：脚本段首校验复用了段尾的严格大于判断（`update <= min_update`），
  遇到 `4327 <= 4327` 误报。已修复本地和远端的 `train-auto.sbatch`（SHA-256 `65a80621…`，
  段首改为 `>=`，段尾保持 `>`）并提交 `22912`。
- 服务器目前有 3 张 L40S（以前是 4 张），其中 1 张被别人长期占用，所以只用 2 张。
  22151（新结构上 GPU 的检查）11 月 19 日通过：数值一致，速度是旧结构的 0.85 倍，显存 11.5 GiB。

主线训练从 11 月 17 日起暂停，停在 u234993，运行目录里放了 `STOP` 文件。

## 3. 正在做的两件事

### 3.1 更大的新模型（从头训练，作业 22320 → 22912 → 22929 → 22947 → 22976）

- **为什么做：** 现在的模型约 151 万参数，但真正决定出什么牌的部分只有约 47 万。
  其余大部分在读历史的部分，而诊断显示它几乎不影响出牌。DanLM 约 400 万参数，
  其中大部分在出牌打分上。
- **新模型：** 决策部分加大，actor 共 658 万参数（评价网络另有 156 万），读历史的部分不变。
  随机初始化，不加载任何旧权重。
- **和草案的不同：** 用户决定从第一步起就遮住记牌信息（`card_counter`），理由是这些现成的
  统计让模型不必去读历史。所以这一跑同时改了两样（加大决策部分、遮记牌），结果好坏分不开是哪一样起的作用。
- **怎么判断成败：** 在约 13 亿和 23 亿决策时，和旧主线同决策量的检查点在同一批 20,000 副牌上比。
  23 亿时如果差值的整个区间都低于零，停下来复盘。
- **13 亿决策的结果（11 月 23 日）：** 大模型明显领先，见第 1 节和 [11 月 23 日报告](../reports/large-vs-old-1300M-2026-11-23.md)。
  顺带测了它看不看前几局：把前几局换成另一场比赛的，大模型的出牌概率平均变 7.7%，旧模型不到 1%。
- **17.3 亿决策的加测（11 月 25 日）：** 领先没有缩小，见第 1 节。这次没有做换前几局的检查（数据在外接硬盘上，当时没接）。
  这只说明它的出牌会随前几局变化，不说明这让它打得更好。
- 方案、配置和提交记录在 [大模型方案](../reports/large-decision-trunk-plan-2026-11-18.md)。

### 3.2 旧结构改进版（`seq-cc-trick-np`）：已放弃

- 原计划从 u234993 出发，改读历史部分、遮记牌、改对手池。短跑 22156 因服务器上找不到源码包，
  启动 4 秒即退出，没有训练过。11 月 20 日用户决定直接换大模型，不再测这个版本。
- 记录在 [11 月 17 日报告](../reports/sequence-decoder-nearest-pair-2026-11-17.md)。

### 3.3 新一次从头训练（`large-fix-fresh-2026-11-27`）

**11 月 29 日 16:27（多伦多时间）更新：** 第一段 23254 正常完成于 u5404；第二段 23275 今天 04:19 开始，因 NFS 同步超时于 09:41 停止训练，10:21 以退出码 4 结束。最后同步日志为 u7401，NFS 最新存档 u7316（4.79 亿决策，目标 20.3%）。最近 100 次更新中位数：采样 2.95 秒、学习 5.66 秒、熵 0.493、EV 0.709、KL 0.0044；领牌预测准确率 65.0%（基线 29.4%），已同步指标未见非有限值。登录节点的 64 MiB 读写检查恢复正常。用户授权续训，已提交 **23376**（2 张 L40S，24 小时，等待 Priority），启动时先验证节点内存留的存档不早于 u7316，若较新则先同步并核对，再用原配方续训；之后沿用原来的自动续交脚本。尚未开始运行，计算节点的同步恢复与实际恢复点待核实。**16:35 加测 u7316 对 DanLM −0.276、胜率 45.5%（3,997/4,000 副有效）；相对 u5404 同牌 +0.056 级 [＋0.010, ＋0.103]，胜率 +1.99 个百分点。** 见[本次训练报告](../reports/from-scratch-run-2026-11-27.md)。

11 月 27 日记。**训练已于 08:36 开始**（作业 `23254`，2 张 L40S；第二段 `23255` 已排入）。训练前的显卡检查全部通过。到 36,000 次更新（约 23.6 亿决策）自动停，纯运行时间估计 3 到 4 天。

- **为什么：** 大模型打分部分最后一层约 96% 的单元不响应（见 [11 月 27 日诊断](../reports/plateau-diagnostics-2026-11-27.md)），
  修它的归一化只能从头训练才能加。用户决定从头训练，并把需要训练才能验证的改动一起放进去。
- **放了什么：** 六个开关：隐藏单元负数侧留 1% 斜率；打分部分和评价网络加归一化；每种候选出法附上"打完后剩什么牌"；
  候选之间互相可见；评价网络知道另外三个座位是不是旧存档；把贡牌信息还给模型。其余配置和随机种子与现有大模型相同。
- **怎么判断：** 和现有大模型同训练量的存档在同一批 2 万副牌上比。只有明显更差才停，早期打平不是停的理由。
  六个开关的效果分不开。
- **同一天的五项检查：** 评测清空历史最多让大模型亏 0.06 级；打 A 没吃亏；作废的 49 副牌是两边规则的小差异；
  一局的前半和收尾都在丢分；训练里按概率出牌的对手比取最高分时弱 0.33 到 0.37 级。
  详见 [差距检查](../reports/gap-diagnostics-2026-11-27.md)。
- **早期结果（训练一个小时时）：** 新模型第 496 次更新（3,250 万决策）对 DanLM 是 −0.993，胜率 32.3%（4,000 副）；
  现有大模型同样更新次数是 −2.294，要到 13 亿决策才到 −1.009。内部对打新模型高 1.67 级。
  这是起步速度，不是最终水平；六个开关的贡献分不开。
- **3 亿决策时（训练约 10 小时）：** 第 4,588 次更新对 DanLM 是 −0.440，胜率 42.4%（4,000 副），
  和现有大模型 23.3 亿决策的存档（同一批牌 −0.477）分不出高下，还在涨。旧主线最好的 −0.131 还没到。
- 方案、配置、代码和测试记录在 [从头训练方案](../reports/from-scratch-run-2026-11-27.md)。

<!-- 3.3 end -->

## 4. 已知的问题和没弄清的事

1. **模型几乎不用历史。** 10 月到 11 月做了很多诊断：把前几局的历史换掉，模型的出牌几乎不变。
   读历史部分的注意力早就"卡死"了。具体原因有几种猜测，都没被证实，修了几次也没见效。
   汇总见 [10 月 17 日调查](../reports/history-utilization-investigation-summary-2026-10-17.md)
   和 [11 月 12 日诊断](../reports/history-root-cause-2026-11-12.md)。
2. **主线不再变强。** 原因没定论。候选解释有：决策部分太小；学习率和熵一直没调低；
   对手池里旧版本太像。目前押注的是第一条，也就是第 3.1 节的大模型。
   11 月 27 日排除了两个别的解释：模型没有"学僵"（停滞期间不响应的单元几乎没增加，权重仍在变），
   自我对弈也没有"兜圈子"（6 个存档 15 对对打，一个强度数字解释全部结果；能发现约 0.06 级以上的循环）。
   内部对打和对 DanLM 看到同一条曲线：85 亿决策之后在约 0.03 级内上下晃。
   见 [11 月 27 日诊断](../reports/plateau-diagnostics-2026-11-27.md)。
3. **大模型打分部分的最后一层几乎不工作（11 月 27 日发现）。** 1024 个单元里约 980 个在 48 副牌上从不响应，
   头 124 次更新就关掉了三分之一，之后整个训练过程中一直在增加。是否拖累棋力没有测过，原因也没有验证。见同一份报告第 3 节。
   全模型体检（第 4 节）发现评价网络最后一层是同样的情况（512 个里 362 个不响应，还在涨），打分第一层和读公共历史的中间两层也在关。
4. **更大的模型从没测过棋力。** 以前只在 400 万决策这种很小的训练量下比过大小。
5. **进贡和还贡仍用固定规则。** 11 月 29 日冻结 u7316，只用抽样暗牌挑还法，再在原发牌上验分。还给队友 55 副，平均比规则 +0.011 级；还给对手 64 副，平均 −0.050 级。两组区间都跨零，未达到接入训练的预定门槛。[还牌试打与顺子连接点](../reports/back-return-trial-2026-11-29.md)

## 5. 试过但没用的

单独看都有报告，这里只列结论，方便以后不重复。

| 做过的事 | 结果 |
|---|---|
| 加大批量（4 倍） | 不变强 |
| 加大公共历史部分、加大对手池（400 万决策时） | 不变强 |
| QK-norm 等修注意力的办法 | 注意力不再卡死，但不变强，也没更会用历史 |
| 搜索时用模型猜的手牌代替随机猜 | 和随机猜分不出差别 |
| 降学习率 | 内部略好，对 DanLM 看不出差别 |
| 多个检查点取平均 | 在 u86800 附近 +0.097，之后没再试 |
| 若干提速改动（缓存行索引复用、pinned 归约等） | 没有更快，未采用 |

## 6. 下一步

- 大模型训练已于 11 月 26 日 15:40 跑完（u36000）。之后要不要接着训练、用哪条线，还没有决定。
- 两次约定的对比评测（13 亿、23.3 亿决策）都已完成，大模型都领先。还没做的：替换历史的检查（要接上外接硬盘）、最终存档 u36000 的评测。
- 训练提速：一次性计时已在 `22929` 段首完成（728 秒，正式训练随后正常启动）。学习阶段最大的开销是多进程同步梯度，
  每次更新 2.10 秒，占学习时间的 37%；其次是反向传播 1.80 秒、前向计算 1.18 秒。这只说明时间花在哪里，还没有试过任何提速改动。
  逐运算记录显示读历史模块的查表不到学习阶段显卡耗时的一成，不是大头；11 月 22 日晚的 CPU 小测试（作业 22946）把同步拆开了：8 个进程求和本身约 1.45 秒，显卡拷贝约 0.33 秒，等最慢进程约 0.3 秒。
  在主机内存里换一种求和方式在这台服务器上并不更快，要省这部分只能让同卡进程在显卡上求和，或减少同步次数。
  11 月 23 日用户决定：这两项改动大、预计只快一成多，不做。提速调查到此为止，没有改过训练代码。记录在[大模型方案](../reports/large-decision-trunk-plan-2026-11-18.md)末尾。
- 11 月 25 日又看了一遍：代码里没有再找到"改动小、提速大"的地方。做了一件事：把 MPS 加回 Velocity 的续跑脚本（见第 2 节），效果待下一段实测。
  还有一个没做、没测的想法：梯度同步仍在主机内存里做，但每个进程只加 1/8 的一段，估计每次更新省 1.3 到 1.5 秒，等用户决定。
  下一段跑起来后要看两样：日志里有没有 `mps: on for 2 GPU(s)`，以及每次更新是否明显少于现在的约 9.5 秒。

## 7. 去哪里看细节

| 想知道 | 看哪里 |
|---|---|
| 某个词什么意思 | [GLOSSARY.md](../GLOSSARY.md) |
| 怎么训练、怎么评测、命令和参数 | [TRAINING.md](../TRAINING.md) |
| 系统设计和研究边界 | [DESIGN.md](../DESIGN.md) |
| 某次实验的具体数据 | [报告索引](../reports/README.md) |
| 11 月 19 日以前的逐日进展 | [STATUS_HISTORY.md](STATUS_HISTORY.md) |

---

# Project orientation for agents

November 19: Velocity job 22095 passed 16 CUDA checks on each L40S, then
stopped at the legacy cold frozen replay. The largest candidate logp delta
was `1.2207e-4` against a `1e-4` limit. Choices and sampler RNG matched.
The eight-rank check, PPO throughput, card memory peak and fallback run were
not reached. Job 22092 separately exited before training with `KeyError: 'R'`
after passing its 10 parity tests. See the
[gate result](../reports/large-decision-trunk-plan-2026-11-18.md#11-velocity-门禁结果2026-11-19).

November 18 (implemented, local CPU checks passed): the opt-in wider decision
path keeps the public stream at width 128, adds a 512-wide private encoder and
a residual `640->1024->512` state trunk, and scores candidates through
`640->1024->1024->1`. The target actor has 6,578,150 parameters with the
auxiliary heads and the critic has 1,555,969. Legacy fingerprints, CPU cache
and PPO checks, save/resume, CPU DDP and evaluation smoke checks passed. See
the [implementation record](../reports/large-decision-trunk-plan-2026-11-18.md#9-实现记录2026-11-18).
CUDA numerics, throughput, memory and playing strength are unmeasured.
The authorized two-L40S gate is queued as job 22095 in an isolated directory.
Its [submission record](../reports/large-decision-trunk-plan-2026-11-18.md#10-velocity-门禁提交记录2026-11-18)
records the benchmark and fallback settings. The queue receipt contains no results.

November 18: Velocity job 22092 replaced 22087 before it ran. The scheduler
released the new two-L40S job to the queue for the 40,000-update
`seq-cc-trick-np-u234993` run. It enables all three rollout options for the
first production update if CUDA replay and two eight-rank PPO updates pass.
If the optimization checks fail, the segment uses its baseline configuration.
The [submission record](../reports/velocity-rollout-optimizations-2026-11-18.md#作业-22092-替换-22087)
identifies the source and launch script.

November 18: Three rollout optimizations are available as opt-in training and
resume flags. On frozen 22087 weights, the learner decoder K/V cache and compact
snapshot projections together improved local CPU collection throughput by 19.0%
over four trials per arm. Velocity CPU job 22090 passed the frozen replay and
resume checks. Velocity full PPO throughput and GPU memory for the new
combination remain unmeasured. See the
[implementation and validation record](../reports/velocity-rollout-optimizations-2026-11-18.md).

November 18: The experimental `card_counter` mask now retains the current
trick and the remaining-card counter. It retains 545 observation dimensions
and masks 1,304. Velocity job 22087 replaced 22048 before it started and
queues the revised mask in `runs/seq-cc-trick-np-u234993`. The November 17
entry below describes the original submission. See the
[training guide](../TRAINING.md) for the current configuration and the
[deployment record](../reports/sequence-decoder-nearest-pair-2026-11-17.md)
for the replacement's source identity and validation scope.

November 17: [multi-layer sequence decoder, card-counter masking and nearest-pair archive](../reports/sequence-decoder-nearest-pair-2026-11-17.md)
implemented opt-in `PrivateCrossDecoder` (per-head QK-norm, multi-slot queries,
relative seat/round/step biases), `card_counter`/`private_only` observation
masking with PPO-consistent warmup, offline checkpoint migration
(`train.history_sequence_migrate` + `--init-checkpoint`), merged snapshot
inference/encoding support, and `nearest_pair` population archiving with a
persistent stratified multi-round behavior probe. Local suites (87 C++, 1,764+
Python, snapshot revision verification), Velocity CPU preflight/migration job
22039 (`u234993` -> `u234993-seq-cc-np.pt`, heldout TV 0.00262, 0% one-hot
saturation), and L40S CUDA parity/DDP smoke checks (22040, 22049) passed after
allowing Tier-2 1-ULP float tolerance on CUDA strided paged KV; 2xL40S training
job 22048 is queued (`runs/seq-cc-np-u234993`). Full 2-GPU throughput and
playing-strength gains remain unmeasured; paused `runs/main` is unchanged.

November 17: Main training paused on Velocity at the user's request. The
queued continuation 22000 was cancelled before starting, and the main run's
`STOP` marker was set. The durable u234993 checkpoint from job 21968 was
verified by SHA-256. See the [paired DanLM evaluation](../reports/main-u234993-danlm-2026-11-17.md).

November 15: [public-history identification and layer diagnostics](../reports/history-identification-2026-11-15.md)
completed 8,000 frozen rounds, 48 diagnostic fits, three fit audits and a fresh
160-history conditional-opportunity test. Public policy likelihoods recover
79% of known-identity prediction benefit after three rounds; a reference using
only publicly determined opponent hands recovers 67% without hidden-hand Monte
Carlo. Raw-token and all tested frozen-layer/readout probes fail to generalize,
so no single encoder/attention layer is uniquely implicated. Publicly reconstructed
choice opportunities plus a frozen u195450 reference recover a small 4.56% after
ten rounds on new histories. Some posterior Monte Carlo remains unstable; no
playing-strength or unique reward/capacity cause is established. Main unchanged.

November 15: [frozen filtered-pool identity oracle](../reports/filtered-identity-oracle-2026-11-15.md)
completed 192 independent roots and two sets of 128 hidden worlds per root.
Same-hand policies differ: weighted pair top-action disagreement is 7.80%.
After uniform hidden-hand averaging, known identity still improves independent
prediction by Brier 0.000869 for full actions / 0.001415 for 11 action types;
both paired 95% intervals exclude zero. Only 6.2% / 11.9% of same-world
full-information identity benefit remains. This is a neutral-prefix, node-assigned
identity diagnostic, not natural-history identification or playing-strength
evidence. All models remained frozen; no main training changes.

November 14: [u195450 next-opponent prediction: reader structure x capacity](../reports/history-next-prediction-2026-11-14.md)
completed 54 offline fits and 320 fresh test matches (957 prediction points).
Matched reader budgets of about 68k/134k parameters did not establish a benefit
from correct history. Original small/large and improved small select zero-history
residuals; improved large scores Brier 0.480992 versus current-only 0.479400,
with paired intervals crossing zero. The identity reference is also inconclusive.
All four fit training data but generalize poorly; this does not establish history
uselessness or rule out whole-model capacity limits. No main training changes.

November 14: [u195450 reader head, query and aggregation controls](../reports/history-reader-mechanism-2026-11-14.md)
completed 78 isolated CPU runs and 320 fresh test matches. Removing diagnostic
head death restores normalized-reader gradients but does not fix full-history
retrieval; query variants score about 51–52%. Explicit public seat/round masks
raise attention retrieval to 67.48%. With matched parameters and only match-level
fact supervision, nonlinear-before-mean scores 82.07% versus 64.23% after-mean;
nonlinear-before-max reaches 94.74%, falling to 49.74% on mismatched history.
This supports addressing and aggregation bottlenecks for public fact retrieval,
not improved strategy or playing strength. No main training changes.

November 14: [u195450 public-history fact decoding and reader learning](../reports/history-answer-learnability-2026-11-14.md)
reuses the filtered trajectories in isolated CPU diagnostics. Token-wise decoding
recovers previous-round facts from the final encoder at 95.31% balanced accuracy;
native reader/state probes remain near 50%. Frozen-encoder/query reader training
scores 50.05% for native and 51.67% for Q/K-normalized copies, without a reliable
paired gain. Normalization improves gradient availability but a diagnostic-head
optimization issue limits negative learning claims. No main training changes.

November 13: [u195450 / pinned current filtered-pool history diagnostics](../reports/filtered-history-diagnosis-2026-11-13.md)
completed 1,280 four-round matches and 82,560 frozen score-round branches on
20 snapshots from u196664. Known identity improves same-deal behavior prediction,
but tested public-history probes do not recover that benefit; independent
decision-return gains remain unresolved and selection estimates are unstable.
A fixed reader vector changes 2/960 heldout greedy actions. One rare CPU
cache/recompute numerical discrepancy qualifies the earlier small-sample parity
result; native cached activations were used. No main training changes.

November 12: [u184140 / u195450 history-use root-cause audit](../reports/history-root-cause-2026-11-12.md)
found saturated private Q/K selection and nearly constant history readout on
48 freshly collected match trajectories. Q/K gradients were zero on all six
audited minibatches; diagnostic normalization restored nonzero gradients.
Replacing the readout with one mean vector changed 4/1,953 cross-round greedy
actions. Current-weight CPU cache checks passed. This establishes sampled
mechanisms, not a trained remedy or improved history-based strength; main unchanged.

Documentation review: October 6, 2026. This is an index of recorded status,
not a live-job dashboard or authorization to run experiments. Verify current
code, checkpoint identity and external state for the task at hand.

October 25–26 Velocity operations: [node-local staging and GPU allocation](../reports/velocity-nfs-staging-2026-10-25.md).
Jobs on `max-compute-11` run from a `/dev/shm` env built from the internet. A guard
fails a job that would import Python, torch or native libraries from NFS `/home`,
or that sees GPUs outside its SLURM allocation. League and next-coef arms moved
mid-run from two GPUs (own card plus an unscheduled shared card) to one card each;
compare segments across that switch only with annotation. Implemented and measured;
no strength claim.

October 17 synthesis: [complete history-utilization investigation report](../reports/history-utilization-investigation-summary-2026-10-17.md)
connects the QK-norm audit, bounded short PPO, full-match and public-only prediction
studies, content swaps, fusion diagnostics, and training/fault evidence. It records
the u77500 resume correction and separates measured findings from unresolved
capacity/training hypotheses. Documentation only; no new experiment or adoption.

October 17 decision-value pilot: [bounded CPU result](../reports/history-decision-value-2026-10-17.md)
completed 8 fresh own-hand information sets and 2,880 frozen score-round branches,
averaging compatible hidden deals before action selection and using independent
evaluation deals. Identity-informed Q selection gains −0.00521 PPO round return
(exploratory root-bootstrap 95% interval −0.14844 to +0.10417); the near-uniform
public-history posterior selects the same action as the prior in all 32 cases.
Native greedy FULL/ROUND choices also match, despite nonzero probability changes.
Six selection worlds per action leave substantial Q selection noise; this does
not establish that identity has no decision value. Prioritize a reproducible
positive-value task before PPO adaptation; no native/history4 or norm16 training.
With a fixed calibration mean, history4 is absorbable into out_proj and tests
learnability/optimization rather than increased policy expressivity. Main unchanged.

October 17 expanded Q check: [CPU stability and independent value replication](../reports/history-decision-stability-2026-10-17.md)
completed 40,960 rounds on the same eight roots/candidate sets. Independent
64-world replicas agree on identity top actions in 46.88% of contexts and pairwise
rankings in 66.09%, below the descriptive stability gate despite reduced Q noise.
Choices pooled over 128 worlds were sealed before another 128 evaluation worlds:
identity gain +0.03467 (fixed-root paired-world 95% interval −0.02246 to +0.09106),
public posterior +0.01099 (−0.00244 to +0.02466; only one changed action).
Neither establishes positive decision value or stable optimal selection; these
are reused opening roots, not unseen-context confirmation. Source/checkpoint and
choice seals verified, 19 related tests pass. No PPO or main model changes.

October 17 larger fixed-root check: [512/512/1024-world CPU result](../reports/history-decision-precision-2026-10-17.md)
completed 327,680 score-round branches with at most four single-threaded local
CPU workers. Identity top1/ranking agreement is 46.88%/78.75%; 84.38% of
contexts have both cross-choice gaps within 0.1 round return. Q noise decreased,
but strict ranking remains below the descriptive gate. After sealing pooled1024
choices, independent evaluation gives identity −0.00076 (fixed-root 95% interval
−0.01227 to +0.01102); public posterior never changes the prior action.
Retain the post-hoc recheck: previous pooled128 identity choices still gain
+0.02356 over their weaker old prior on the new evaluation worlds, but their
absolute return remains below the new type-blind prior. Type-matching controls
remain inconclusive. Thus no established identity benefit beyond the stronger
new prior, not a claim that identity is valueless. All raw returns/seals/source
identities verified, 23 related tests pass. No PPO, extra budget or main change.

October 17 new midgame task search: [opponent-sensitive task screening](../reports/history-opponent-sensitive-tasks-2026-10-17.md)
completed 64 generated rounds and 144,000 local CPU score branches within the
preregistered 327,680 ceiling. Public-policy disagreement prefiltered 32 distinct
source-round nodes; crossfit screening selected six, then sealed pooled512-world
choices before independent512-world confirmation. Identity win gain is −0.6755pp
(fixed-root paired-world 97.5% interval [−1.2288, −0.1302]pp); type alignment
against the same action mixture is −0.0529pp with an interval crossing zero.
Identity gate failed, so the separate history evaluation was not run; the sealed
posterior also never changes the prior action. This controlled midgame hand-redraw
and type-assignment task is not natural-match conditional inference. No established
positive-value acceptance task, extra sampling, PPO, GPU or main-model change;
22 related tests and raw-array/source/checkpoint/choice-seal audits pass.

October 17 identity-loss diagnosis: [Q noise versus opponent response](../reports/history-identity-diagnosis-2026-10-17.md)
completed a fixed 368,640 new local CPU branches on the same six roots: fresh1024
estimates, pooled2048 choices sealed before fresh2048 evaluation. The legacy512
identity policy still loses −0.3316pp on new worlds; several originally positive
Q gaps reverse. The refined identity policy improves absolute win probability by
+0.5778pp over legacy (descriptive paired 95% interval [+0.3621,+0.7894]pp).
Its gain over its stronger blind prior is +0.1648pp (paired-world 97.5% interval
[−0.0773,+0.4008]pp), while correct type matching versus the same marginal action
mixture gains +0.2991pp ([+0.1490,+0.4491]pp). Thus wrong finite-sample action
choices explain the loss; opponents are not wholly response-equivalent, but a
reliable advantage beyond the blind prior remains unestablished. The conservative
95% candidate-limited oracle upper bound is 3.627pp, so practical identity value
above 2pp is not ruled out. All chunks, reused-data/source/checkpoint hashes,
choice seals and summaries verified; 29 related tests pass. No budget extension,
PPO, historical-input experiment, GPU or main-model change.

October 17 planted-habit oracle value: [one-step value of knowing z](../reports/history-habit-value-2026-10-17.md)
gave the true style of the Sept 30 habit pack (u2623 + z*b*f logit tilt) to a
rollout planner on 23 fresh nodes, 759,808 local CPU branches. For the phase-1a
pack (lead_single b=1) the upward-biased plug-in value is +0.02pp round win; even
pass b=4 is +0.27pp, with cross-fitted gains crossing zero for every style.
Opponent types do change relative action values (pass b=4 interaction RMS 3.25pp)
but rarely the best action. The 1a ORACLE null is therefore most simply explained
by near-zero one-step value; whole-round cumulative value is not measured.

October 17 planted-habit whole-round value: [late-round oracle vs type-blind search](../reports/history-habit-round-2026-10-17.md)
searched every observer-team decision once some seat holds <= 10 cards, with paired
oracle-z and 50/50-blind planners on the same deals. Over 201 complete deals per
style (prefix 0-200; plan was 800, cut by the $2 Vast budget and local load),
pass b=4 gains +8.96pp round win [+1.99, +15.92], while the phase-1a pack
(lead_single b=1) gives +1.49pp [-3.48, +6.47]. Multi-step targeting is valuable
for a strong habit even though one-step value was +0.27pp; the 1a pack remains
inconclusive. Spent $1.76 on Vast CPU instance 56445523, destroyed. No training.

October 17 habit identifiability (stage 0a of the [habit attention plan](../reports/habit-attention-ab-plan-2026-10-17.md)):
[ideal-observer posterior](../reports/habit-identifiability-2026-10-17.md) over 64 matches per
style. pass b=4 is identified within the current round (ROUND posterior 0.948 in the
first half of rounds 2+), so FULL vs ROUND cannot test cross-round reading with it.
The preregistered rule selects pass b=1 (ROUND 0.691 / FULL 0.983) and bomb b=2
(0.747 / 0.975); their cross-round decision value (stage 0b) is unmeasured.
No training, local CPU only.

October 18 stage 0b: [cross-round decision value](../reports/habit-crossround-value-2026-10-18.md),
700 matches per style (CPU 0-198, RTX 4090 199-699 with the batched engine, $0.50).
Late-round full-history minus current-round-posterior planner: pass b=1 -0.57pp
[-2.71, +1.57], bomb b=2 0.00pp [-1.43, +1.29]. Weak habits need memory but are
worth ~nothing; strong habits are worth targeting but visible within one round, so
stage 1 should not start on single-axis tilt opponents. The batched VecEnv /
shared-prefix rollout engine ([design](../reports/batched-rollout-design-2026-10-18.md))
reproduces team_rollout bit for bit on CPU and CUDA; ~1,900 vs ~68 matches/hour.

October 18 Stage 1 design correction: [revised diagnostic plan](../reports/habit-attention-ab-plan-2026-10-17.md)
splits a two-arm pass b=4 exploitation check from a conditional-habit screen, then
permits ORACLE/FULL/ROUND only after independent public-information and decision-value
gates. The proposed first habit caps strong endgame-response tilts at one opportunity
per opponent seat per round; it has not been implemented or measured. The historical
+8.96pp compares oracle with a fixed 50/50-blind planner, not ROUND, so equal learned
ORACLE/ROUND strength alone cannot diagnose PPO/fusion failure. Source inspection also
shows the old likelihood diagnostic conditions on the opponent's actual hand/legal set;
its posterior is privileged, not an implemented public-history estimator. Existing 0a/0b
numbers remain historical instrument results. Matched-context oracle input, conditional
rollouts and public posteriors remain implementation gates; no new training or compute.

October 18 fusion arm: [split private fusion and habit A/B plan](../reports/fusion-split-habit-2026-10-18.md).
Opt-in `private_fusion=split` (q_proj reads `attention_norm(q)`; `state = LN(q) +
reader_norm(r)`), default `sum` bitwise unchanged; with `private_qk_norm=qk` it is
the tested arm. u2623 converts with a calibrated reader gain (c = 0.140; starting
policy TV mean 0.0073 vs 0.030 for a zeroed reader; no one-hot heads). The protocol
and Vast kit are sealed for FULL-legacy / FULL-split / ORACLE on pass b=4, 2 shared
seeds × 40M decisions each. Pass b=4 is visible within a round, so this tests reader
use, not cross-round memory. Not launched (credit $2.19 vs ~$21.6 worst case); no
training result; main lineage unchanged. October 19: moved to Velocity (1 L40S/run,
dated protocol amendment); gate 8040 + jobs 8041-8046 queued, main job 7973 held
until they finish. October 20: four FULL runs finished cleanly at 611 updates; ORACLE
runs training; CPU-only evaluation on Velocity (amendment 2026-10-20) and the automatic
7973 release are armed in an on-cluster coordinator; no evaluation result yet.

## Baseline and documented readiness

- Main route: randomly initialized public-history Transformer, self-play PPO,
  current/past Transformer population. Existing MLPs and DanLM are evaluation
  baselines. See [DESIGN.md](../DESIGN.md) and [agent rules](../../AGENTS.md).
- Sequence training, resume/population, history-aware evaluation and cache
  paths have implementation receipts. See [TRAINING.md](../TRAINING.md) for
  operations and [TRAINING_EVIDENCE.md](TRAINING_EVIDENCE.md) for limits.
  T0--T8 in [STAGE_C_TODO.md](STAGE_C_TODO.md) are original milestone IDs.
- The [strength summary](../reports/strength-summary-2026-10-04.md) includes the
  u20264 curve, October 5 search measurements and the October 6 m1/m2
  milestones (m2 u35588: -0.869 plain, -0.77 with search), and on October 8 m3
  u43276 (-0.665; search gain +0.13 on 800 deals) and m4 u50840 (-0.546), and on October 12 m5 u58528 (-0.497), m6 u66092
  (-0.425) and m7 u73780 (-0.334; -0.224 with search, gain +0.08 [-0.01, +0.17] on 800 deals). It is a dated summary, not
  a statement of today's latest checkpoint. The October 6
  [distillation plan](../reports/search-distillation-plan-2026-10-06.md) also
  references m1/u27900; verify its artifacts before selecting that model.
- [Botzone search deployment](../reports/botzone-search-2026-10-04.md) records a
  separate platform package and deadline-limited search. Its ladder sample
  and budget cannot be substituted for offline search evidence.
- October 18, 2026 [training throughput refactor](../reports/training-throughput-refactor-2026-10-18.md):
  public-event batching, batch KV reservation and shared gradient reductions
  have local CPU component measurements and exact original-revision PPO/resume
  fingerprints. The private CUDA math-SDPA safeguard now covers every private
  route. Full Python/native/oracle suites passed; complete CPU update gains are
  small and variable. Target CUDA acceptance/throughput and production adoption
  remain unrecorded. See the report's committed evidence and limitations.

## Research directions and unresolved work

| Direction | Recorded state / next evidence needed |
|---|---|
| Continued training and auxiliary heads | [Experiment review](../reports/experiment-review-2026-10-04.md), [auxiliary heads](../reports/aux-heads-2026-10-02.md): distinguish lineage progress from multi-seed causal evidence |
| Evaluation reliability | The October 4 review identifies external-adapter exclusions and paired-record gaps. October 18 ([receipt](../reports/paired-eval-checkpoint-average-2026-10-18.md)): per-deal arena records, `eval.paired` and `train.checkpoint_average` implemented and tested on synthetic checkpoints only; no real checkpoint or DanLM measured. The cause of the mini-ladder `their_choice_missing` exclusions is a static hypothesis (wild cards declared below the level rank), not yet checked against data |
| History use and opponent diversity | [History ablation](../reports/history-ablation-2026-09-29.md), [diversity proposal](../reports/opponent-diversity-plan-2026-10-03.md); earlier-checkpoint findings do not establish current history dependence |
| Planted-habit diagnostic | [Stage 1 revision, October 18](../reports/habit-attention-ab-plan-2026-10-17.md): two-arm exploitation check, then sparse conditional-habit/public-information/value gates before three-arm training; design only. [September 30 phase 1a](../reports/history-habit-phase1a-2026-09-30.md) remains historical, separate-lineage evidence |
| Cheaper search | [Fused search design](../reports/fused-search-design-2026-10-05.md): explicitly design only, no implementation or measured gain claimed |
| Search distillation | [October 6 plan](../reports/search-distillation-plan-2026-10-06.md): proposed; distinguishes offline Stage 1 from a Stage 2 design-boundary amendment |
| Learned tribute / back-tribute | Exchanges still use the fixed `tribute_bot` heuristic (DESIGN 1.3). [October 6 brief](../reports/tribute-learning-brief-2026-10-06.md): open question for outside advice; paired DanLM data show different back-tribute choices but no measurable loss on tribute deals; the September 21 [A2 attempt](../reports/M2-A2.md) was negative |
| Variance reduction / Q-boost | [VRPO design](../reports/vrpo-design-2026-10-04.md), [experiment review](../reports/experiment-review-2026-10-04.md): proposals/exploratory evidence, not demonstrated main-lineage gains |
| Runtime optimization | [PERF_TODO.md](PERF_TODO.md): implemented paths, measured scopes and remaining verification |

October 13 runtime evidence: [isolated stack A/B](../reports/training-stack-ab-2026-10-13.md)
measured page-span complete-PPO throughput +10.28% on 2 L40S / 8 ranks,
with real-rollout parity passing. Production's 4 GPU layout remains unverified;
the main configuration is unchanged. Learner rollout projection failed its
numerical gate, so its performance measurement is diagnostic only.

October 13 startup incident: the next main slice stopped after repeated CUDA
initialization failures, including uncorrectable ECC errors with MPS off.
Current source identity passes. The bounded health check confirmed 3 of 4 allocated GPUs usable; page-span
complete-PPO throughput improved 8.50% on those 3 L40S / 8 ranks, with rollout
parity passing. Four healthy GPUs remain unverified and main training is not
restarted; its configuration remains unchanged. See the dated
[incident and validation record](../reports/training-startup-ecc-2026-10-13.md)
for evidence and pending work; this is not a live queue status.

## Contract versus dated proposals

`DESIGN.md` is the September 25 baseline design; later test-time search and
multi-rank engineering have dated receipts. Its deferred-work list describes
that baseline, not a claim that those components are absent today. This
organization pass does not approve a new training signal or rewrite the
research contract. Use the distillation plan's explicit boundary discussion
for that proposed extension; do not infer approval from this index.

## Navigation and maintenance

[Documentation map](../README.md) · [All reports](../reports/README.md).
Update this page when recorded readiness or direction changes, linking the
owning source and its limits. Keep checkpoint and job claims dated; do not
copy a historical budget or an old session's authorization into a new launch.

October 13 follow-up [projection experiment](../reports/training-stack-next-2026-10-13.md):
packed valid-token projection passed CUDA parity, but PPO stopped at update index 97
on a non-finite gradient norm. The completed subset showed no speed gain; this
candidate is not ready for adoption. Main configuration remains unchanged.

October 14 gradient diagnosis: [7220 results](../reports/training-gradient-diagnosis-2026-10-13.md)
confirmed finite actor gradients overflowing the FP32 norm on the page-span base arm
(3 healthy GPUs, 8 ranks, 94 completed updates). Rank 1 already had a huge local
backward gradient; outcome-loss replay showed the largest component gradient.
The operator-level cause remains unresolved; this is not a successful repair or
throughput result. Main source/manifest unchanged; no new experiment submitted.

October 14 follow-up: [rank 1 fixture replay](../reports/training-fixture-backward-2026-10-14.md)
reproduced the outcome loss on CPU with normal gradients, but device/version differ.
Isolated job 7323 compares CUDA default/math SDPA and repeatability before any repair
or cache/reduction benchmark. Main configuration remains unchanged.

October 14 update: [7323/7324 fixture evidence](../reports/training-fixture-backward-2026-10-14.md)
localized erroneous gradient amplification to masked efficient SDPA backward on
PyTorch 2.11.0+cu128 / L40S. A grad-enabled private-attention math fallback passed
fixture finite-gradient and 1e-4 candidate/chosen-logp gates. Job 7325 now tests
120 full PPO updates on the isolated repaired baseline before cache/reduction
optimization; production remains unchanged and no new speedup is claimed.

October 14 stability result (supersedes the pending 7325 status above):
[7325](../reports/training-fixture-backward-2026-10-14.md) completed 120 full PPO
updates on every one of 8 ranks / 3 healthy L40S; gradient metrics were finite
and per-update parameter checksums passed. This is bounded stability evidence.
[7366 cache/reduction comparison](../reports/training-cache-reduce-2026-10-14.md)
is submitted and pending resources. It gates real-rollout/cache parity and
reduction equivalence before two separate full-PPO A/B tests against the repaired
page-span baseline. No new speedup measured; production remains unchanged.

October 14 final 7366 result (supersedes pending status above):
[cache/reduction evidence](../reports/training-cache-reduce-2026-10-14.md) passed
rollout and reduction parity; both stages completed 8 ranks × 120 updates on
3 healthy L40S. Against repaired page-span baselines, cache throughput +1.23%
(paired block 95% interval +0.18% to +2.19%); pinned host reduction −1.02%
(interval −2.68% to +0.68%), no demonstrated gain. 114 files verified and local
analysis matches remote. No combined test or main-lineage adoption; production
source and manifest unchanged. This round is closed, with no new job submitted.

October 14 user-directed follow-up: retain cache optimization only in the
isolated baseline; do not adopt pinned host reduction. [7392 encoding/wait
diagnosis](reports/training-encode-wait-2026-10-14.md) is submitted to the existing
cluster, with passive arrival traces and a separate synchronized diagnostic.
No new speedup claim and no main-lineage changes.

October 14 evening: [7392 diagnosis](../reports/training-encode-wait-2026-10-14.md)
completed on 3 healthy L40S; all 8 ranks finished passive 40 / sync 32 updates,
119 files SHA-verified. Synchronized rollout cache/collation averages 0.997s,
learner public forward 0.250s with 22.41% token-slot padding. Passive reduction
arrival spread averages 16.64ms (p95 48.57ms); this does not establish a causal
rank/GPU imbalance or a speedup. Next target is incremental cache internals;
keep cache optimization, reject pinned reduction. Main identity/manifest unchanged;
no new job, diagnostic monitor paused on closeout.

October 14 follow-up: [7452 cache internals/reuse](../reports/training-cache-reuse-2026-10-14.md)
is submitted under user authorization. It profiles append/gather/metadata and
then gates exact append-row-index reuse within one encode call before full PPO
ABBA. Local CPU coverage passed; CUDA parity and speed remain unmeasured.
Main unchanged; rejected pinned reduction stays disabled.

October 14 final [7452 result](../reports/training-cache-reuse-2026-10-14.md):
CUDA parity passed; all 8 ranks completed 120 PPO updates on 3 healthy L40S.
Index reuse throughput −0.435% (paired 95% interval −1.301% to +0.369%), no
proven gain despite 50.79% candidate gather hits. Do not adopt this candidate;
retain previous index_select. Profile points to append (ordinary 0.626s,
merged 0.408s inclusive) over final memory gather (0.086s), with nested timing
and synchronization caveats. 113 files verified; local analysis matches remote;
main identity/manifest unchanged. No new job; monitor paused on closeout.

October 14 user-directed [append detail diagnosis](../reports/training-append-detail-2026-10-14.md):
7457 submitted; retain index_select, reject row-index reuse and pinned reduction.
Event and synchronized probes split event preparation/KV/attention/FFN. No new
candidate yet. Stop if no clear actionable bottleneck; do not keep profiling.
Main unchanged, existing cluster only.

October 15 closeout: [7457 append detail](../reports/training-append-detail-2026-10-14.md)
completed both 8×32 stages on 3 healthy L40S; 103 files verified. Attention is
the largest measured leaf (~0.367s/rank/update in event and sync diagnostics),
but no clear removable/reusable work supports a new optimization. Per user stop
condition, stop exploration: no new candidate/job/profile. Keep prior isolated
index_select only; main identity/manifest unchanged. Monitor paused on closeout.

October 15 main-lineage incident and restart: [gradient blow-up report](../reports/main-gradient-blowup-2026-10-15.md).
The main run's actor gradient norm exploded during u74484–77584 (masked efficient
SDPA backward on L40S), degrading the auxiliary heads; it caused the u77585 stop.
Main training resumed October 15 (job 7464) with the math-SDPA fix, index_select
cache gathers, page-span and a per-GPU health probe that skips the ECC-faulty card;
source identity rebuilt with `--allow-source-change`. Measured vs DanLM (4,000 deals):
m8 u81344 −0.376 [−0.414, −0.340], u86800 −0.312 [−0.350, −0.277] (m7 −0.334);
the model recovered, no rollback, and u86800 versus m7 is within error. This
supersedes the "production unchanged / not restarted" statements above for the main run.

October 16 bounded diagnostic: [QK-norm three-arm 500M mechanism audit](../reports/qknorm-mechanism-2026-10-16.md) verified all arms at u94488 / +503,840,768 decisions with matching checkpoint, evaluation and runtime-source hashes. CPU math probes on the original fixture plus 576 fresh frozen-policy decisions show qk-both avoids extreme one-hot saturation and restores Q/K outcome gradients, while queries remain highly aligned and replacing the reader output with an independently calibrated mean changes policy little. Existing internal strength comparisons remain inconclusive; cross-round adaptation is unmeasured. Next proposed work is an offline reader-plasticity candidate check, not an adopted repair. No new training submitted or existing queue state changed by this audit.

October 16 offline follow-up: [Q/K rescaling and Adam plasticity audit](../reports/qknorm-plasticity-2026-10-16.md) passed CPU forward gates for per-head joint weight/bias target norms 16, 8, 4 and 2.309401 on the existing 904 decision rows across three private-attention paths. Intrinsic direction gradients were preserved; disposable one-step outcome-loss counterfactuals favor the conservative norm-16 candidate with gradient-coordinate moment transport (m/a, v/a²), unchanged shared step/lr/eps, over resets. This changes optimizer dynamics and does not establish learning or strength gains; CUDA/full-loss/population migration remain unverified. Six numerical tests passed. No training or migrated checkpoint was created.

October 16 CUDA gate follow-up: [norm-16 complete actor-loss validation](../reports/qknorm-cuda-gate-2026-10-16.md) passes CPU prechecks including PPO/entropy/response/next/belief/outcome, native and active clipping, disposable Adam steps, and all 13 stored snapshots. Isolated CUDA job 7936 failed at the GPU health check with uncorrectable ECC before model execution. Health-selecting retry 7937 is pending resources (scheduler estimate 20:29 America/Toronto); CUDA remains unverified. A bounded two-hour collector will preserve outputs and append the actual result. No training or production checkpoint/source mutation.

October 16 CUDA diagnostic completion: [norm-16 full-actor-loss gate](../reports/qknorm-cuda-gate-2026-10-16.md) passed on one health-selected L40S in isolated job 7937: forward, nine complete actor-loss/gradient/clipping cases, disposable Adam state checks, all 13 stored snapshots and private CUDA graph capture/replay. Original checkpoint unchanged. No training, migrated checkpoint or main-lineage adoption; DDP/full PPO/strength remain unverified.

October 16 user-authorized next step: [isolated norm-16 short PPO A/B](../reports/qknorm-short-ppo-2026-10-16.md) compares the same qk-both u94488 parent against learner-only norm-16/moment transport for at most 120 full updates per arm, one rank on the same health-selected L40S, same initial frozen population/RNG. Fixed-sample history-output sensitivity is checked at 0/30/60/120; no strength claim or production adoption. Main source/jobs/checkpoints unchanged; no long-run or resubmission configured. Results pending.

October 16 short PPO A/B completion: [isolated norm-16 continuation](../reports/qknorm-short-ppo-2026-10-16.md), job 7939, completed 120 full updates / 983,040 decisions per arm on one L40S with matched initial pool/RNG/config. Both endpoints and Adam states are finite; all 7,076 actor clipping observations passed (maximum norm 8.752 control / 5.650 norm16, no clipping). Norm16 increased median relative net Q/K direction updates about 7.18×/4.76×, but held-out history-mean-replacement TV changed 1.178%→1.161% versus control 1.178%→1.295%, with queries still highly aligned. No demonstrated history-use or strength gain; single seed/rank only. Keep isolated, do not adopt or extend to long training from these results. Main source/checkpoint/jobs unchanged; no successor.

October 16 user-authorized evaluation: [frozen endpoint FULL/ROUND match ablation](../reports/qknorm-match-ablation-2026-10-16.md) runs 512 complete matches per condition against four common frozen parent snapshots, with explicit match seeds, team swaps and paired seed-cluster uncertainty. Both teammates receive the selected view; opponents retain FULL. CPU execution only; cluster evaluation 7966 was canceled before starting because of node reservations. No new training or production changes; results pending.

October 16 match-ablation completion: [FULL/ROUND endpoint evaluation](../reports/qknorm-match-ablation-2026-10-16.md) finished all 2,048 matches / 23,196 rounds on local CPU, no exclusions. All 1,024 within-arm first-round action hashes match; identical-policy team-swap sanity gives complementary outcomes and exactly 4/8 wins. FULL-minus-ROUND win-rate gain is control +3.32 pp (paired 95% CI −1.56 to +8.01), norm16 +1.37 pp (−3.52 to +6.25); multiplicity-adjusted intervals also cross zero. Norm16's history-gain interaction is −1.95 pp (−8.98 to +5.27). No established cross-round benefit, equivalence, or norm16 improvement; four closely spaced parent snapshots and one training seed limit generalization. Fixed budget closed; no new training, production adoption or successor.

October 16 public-history prediction check: [public-only predictability report](../reports/public-history-predictability-2026-10-16.md) exactly replayed 1,024 prior FULL matches to record public events. Count-table calibration used 512 matches; 512 held-out matches / 128 seed clusters provided 178,737 fourth-and-later-round opponent actions. Adding the first three rounds did not improve categorical Brier score (gain −1.09e−6, 95% CI −3.95e−6 to +1.85e−6). A 256-question identical-deal first-lead control also showed no gain (−1.79e−7, CI −2.90e−6 to +2.40e−6); this controls actual cards at openings only. Identity guessing was 26.95% versus 25% chance (CI 23.24–30.86%). An explicitly exploratory direct residual carryover worsened prediction. These limited statistical probes do not prove history contains no information or isolate a Transformer learning failure; real-game contexts remain public summaries and the four snapshots are closely related. Ten instrumentation tests passed, no private probe fields or forced flags, no neural training/production changes, no successor.

October 16 diverse frozen-opponent replication: [public-history diverse-pool check](../reports/public-history-diverse-2026-10-16.md) selected u2623/u20264/u35588/u86800 from eight existing Transformers using 64 independent public-only opening questions. Separate formal questions confirm categorical disagreement 54.82% versus the close pool's 6.40%. All 1,024 full matches and 256 identical-deal questions completed; unchanged count-table analysis on 512 held-out matches finds a small additional-history Brier gain +0.00010981 (95% CI +0.00008467 to +0.00013534; relative error reduction 0.024%). Identical-deal opening gain +0.00212414 (+0.00157719 to +0.00272376), identity accuracy 41.02% (36.91–45.12%, chance 25%). Correct history beats shuffled history; the fixed direct residual rule still worsens prediction. This establishes limited public-history predictability in a more diverse known roster, not current-actor history use or playing-strength benefit. No private probe inputs, neural training, production adoption or automatic successor; eleven instrument tests passed.

October 16 diverse-pool FULL/ROUND match ablation: [frozen endpoint result](../reports/qknorm-diverse-match-2026-10-16.md) completed 2,048 matches / 20,593 rounds, 256 paired seed clusters. All 1,024 FULL trajectories reproduce the prior prediction-study matches, all within-arm first-round hashes match, and all 512 paired full-match public paths per endpoint differ under FULL versus ROUND. Control wins 73.05% FULL versus 69.14% ROUND (+3.91 pp; single 95% CI +0.20 to +7.62, but prespecified two-comparison 97.5% CI −0.20 to +8.01). Norm16 wins 71.48% versus 72.66% (−1.17 pp; 95% CI −5.27 to +2.93). Thus context affects behavior and control has a weak positive strength signal, but the prespecified joint positive-benefit gate is unmet; norm16 shows no enhanced history benefit. Fourteen instrument tests passed; no hidden-count reads, neural training, main-lineage change or automatic successor.

October 16 same-state content follow-up: [equal-length public-history replacement](../reports/qknorm-history-swap-2026-10-16.md) completed 707 frozen decisions from 256 exactly replayed FULL matches (64 seed clusters per endpoint). Old-history length, current-round events/positions, own observation and candidates stayed fixed. Replacing prior public tokens while also retaining original round/phase metadata gives mean TV 0.401% control / 0.446% norm16, with only 2/357 and 2/350 argmax changes. Original duplicates are exact; fresh-original vs cached logp max errors <3.82e-5. Thus there is weak content sensitivity, not merely a FULL/ROUND length effect, but no established useful opponent adaptation, architecture repair or win gain. Donor length protocol was expanded after explicit failures without dropping target rows; synthetic splicing and opening-of-round sampling limit interpretation. Fourteen tests passed; no training, mainline behavior change or successor.

October 16 frozen stage diagnosis: [encoding/reader/fusion readouts](../reports/qknorm-history-stages-2026-10-16.md) exactly replayed 1,024 prior FULL matches and captured each first selectable fourth-round learner decision. Actor weights stayed frozen; only closed-form ridge statistics were calibrated on256 matches and tested on256 per endpoint, with independent identical-card public answers. Old opponent-token memory predicts the known four-opponent roster at48.83%/45.70% (chance25%) and improves same-card Brier; actual FULL readers also outperform ROUND readers (+0.009649/+0.008167 Brier gain). Final states show no established extra gain (−0.000116/−0.000131, intervals cross0). An explicitly post-hoc frozen reconstruction finds the linear signal becomes less readable after query addition and attention_norm. This favors a downstream fusion/use bottleneck over complete encoder failure, but does not prove information destruction, a LayerNorm bug, optimal-action dependence or win benefit. Eighteen tests pass; no neural training, production behavior change or successor.

October 16 offline fusion isolation: [query/LayerNorm factorial and same-state geometry](../reports/qknorm-fusion-isolation-2026-10-16.md) reused1,024 saved stage contexts and707 equal-length history swaps, no new matches. Removing query variation restores reader-level public-question predictability; with actual query, row centering reduces the remaining linear-readout gain, whereas additional row scaling/learned affine shows no established major effect. Keeping native LayerNorm with fixed calibration-mean query retains useful signal, especially under the prespecified readout-scaling sensitivity check. Direct content-swap geometry preserves about92%/91% of squared perturbation energy after accounting for units; this is not a percentage of useful information and argues against wholesale history erasure. Evidence favors interaction between query masking and fusion/centering, not a proven LayerNorm implementation bug or adopted repair. Twelve tests passed, checkpoint/source/native identities unchanged; no neural training, mainline changes or successor.

October 17 frozen fusion alternatives: [same-width seven-condition comparison](../reports/qknorm-fusion-variants-2026-10-17.md) reused1,024 saved state contexts and707 equal-length content swaps. All original states/decisions reproduce. History-content gain4 increases average policy TV under history swaps from0.401%/0.446% to1.576%/1.802%, with8/357 and9/350 argmax changes versus2 each; original-history policy drift stays0.662%/0.828% on average. Postnorm residual gain4 behaves similarly. Mean restoration and postnorm gain1 give small changes; halving query variation causes about50% policy TV drift and is unsuitable as a low-disruption diagnostic candidate. No condition shows replicated positive FULL−ROUND public-question readout gain in final states, so higher sensitivity is not proven better history use or strength. All weights/widths remain frozen,15 tests pass, no training/mainline change/adoption/successor.

October17 backward-only history/training audit: [training exposure,signal,and11-checkpoint timeline](../reports/history-training-audit-2026-10-17.md) confirms full raw-history recomputation and nonzero PPO gradients into prior-round tokens in a saved328-row isolated-PPO minibatch (296 rows contain definitely older rounds); no parameter steps. Current endpoint checks are explicitly reanchored connectivity checks,not real on-policy updates. Recent4 snapshots every2 updates,no archive,and round-terminal GAE limit diverse-opponent practice/direct cross-round exploration credit without disconnecting history features. User-authorized read-only velocity downloads of u75516/u77500/u77748 pass SHA checks. Same-input public next-type accuracy drops74.20%→52.74% from u74028→u77500 and recovers74.09% at u86800; encoded usefulness also drops,but weak final-state history use predates the fault. New remote logs correct the resume boundary: file order goes77584→77501,with source-change anchor77500; duplicate update IDs must be split by run order. Original incident report has an explicit dated correction. Four no-step tests pass,no training/mainline behavior/job changes or successor.

October 18: [private-attention audit tooling](../reports/private-attention-audit-2026-10-18.md)
implemented (`eval/private_attention_audit.py`, CPU, multi-minibatch) together with
an opt-in `private_qk_norm` architecture arm (default `none`, main lineage
unchanged, fresh lineages only). Measured only on random-init and synthetic
actors: m7/u86800/latest were not on that VM, so whether their saturation is
global remains unresolved. Next: run the audit where the checkpoints are; any
`qk` A/B lineage needs separate authorization.

---

## 2026-12-01：第一段训练尚未结束时的状态

## 一句话

最强的模型仍是旧主线的 u195450：和外部强手 DanLM 对打每局输 0.13 级，单局胜率 47.1%。
新配方（11 月 27 日从头训练）用旧主线十分之一以下的训练量打到每局 −0.28 级，练到中途停了，还没有超过旧主线。
现在有一个作业在跑：作业 23470，11 月 30 日 23:31 开始，带着当天的全部改动从头再练（完整出法、“下一墩谁领出”的预测、旧存档座位出最高分的牌、新的打分方式，都从第一步就开）。12 月 1 日 13:45 练到第 5,327 次更新（3.49 亿决策）。第一次评测：u5208（3.41 亿决策）对 DanLM 每局输 0.36 级，胜率 43.1%。上一轮（完整出法，11 月 29 日）练到 2,334 次更新（1.53 亿决策）后因为同步卡住停下，原因已查到是同节点别的用户的作业，同步已改；你当晚决定不接着练它，改为从头来。
新的这一轮同样是崭新的开始，不和以前的存档逐点比。最大的问题是它自己能练到多强，现在只有这一个点。

## 1. 现在在跑什么

| 作业 | 做什么 | 状态 | 怎么查 |
|---|---|---|---|
| 23470（`full-actions-greedy-fresh-2026-11-30`） | 从头训练。用完整出法（合法的出法都让模型选，只合并规则上分不出区别的）；“下一墩谁领出”的预测从第一步就带；旧存档座位出自己打分最高的牌（以前按概率出）；新的打分方式（只影响速度）；其余设置和新配方那一轮相同；2 张显卡；目标 36,000 次更新，约 23.6 亿个决策 | **在跑。** 11 月 30 日 23:31 开始。12 月 1 日 13:45：第 5,327 次更新（3.49 亿决策），每次更新 9.6 秒（上一轮 10.3 秒），没有非有限值。13:10 到 13:30 往主目录的同步卡住失败一次，下一次成功，作业没有停（旧设置下这一次就会停）。第一段约 12 月 1 日 23:05 结束，之后应自动接下一段，这一步还没有验证过 | `bash .work/velocity-greedy-fresh-2026-11-30/poll.sh` |

“决策”就是模型出一次牌，用来衡量训练量。“u7316”表示第 7316 次更新后存下的模型（存档）。
每段最多跑 24 小时，跑完自动交下一段。同步连续 4 小时不成功才会停（时限只在一次失败的同步结束时检查，所以真正停下最晚约 4 小时 26 分钟），那样停下的不会自动续交，要手动重新提交。想让它停，在服务器的运行目录放一个 `STOP` 文件。[启动记录](../reports/greedy-fresh-run-2026-11-30.md)


原棋力表行：

| 训练线 | 参数 | 存档 | 训练量 | 对 DanLM 每局级差 | 胜率 | 牌数 | 报告 |
|---|---|---|---|---|---|---|---|
| 11 月 30 日这一轮（在跑） | 688 万（含“下一墩谁领出”的预测部分） | u5208 | 3.41 亿 | −0.359 [−0.396, −0.321] | 43.1% | 4,000 副 | [启动记录](../reports/greedy-fresh-run-2026-11-30.md) |

- 23470 开跑后的检查（12 月 1 日 05:37 和 13:49）：两个开关开着，没有非有限值，每次更新 9.6 秒；同步卡过一次约 20 分钟，作业照常跑。接下来看第一段结束时（约 12 月 1 日 23:05）下一段有没有自动排上。照现在的速度，全部 36,000 次更新约 12 月 5 日凌晨（推算，段与段之间不排队的话）。
