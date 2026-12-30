# GuanZero 现在离第一有多远

**先进入 Botzone 前五，再稳定排第一，领先到很难用短期运气解释。** 只靠从零开始的自我对弈学出牌。外部模型和真人牌局只做评测。

[实验索引](reports/README.md) · [逐篇勘误](reports/data/recheck-2026-12-26/corrections.md) · [训练与恢复](TRAINING.md) · [术语](GLOSSARY.md)

## Borel 2 训到 u16824，续训已排队

**12 月 29 日 21:01（多伦多），本机控制器仍记录 27917 排队，尚未开始。** 01:26 核对调度器时，所需节点不可用（`ReqNodeNotAvail`），L40S 节点因 `Kill task failed` 停止接收作业。晚间只复核了控制器和服务，未重新核对节点原因。续训、曲线和存档三个服务均在运行，无需重投。

**恢复点是独立核验的完整 u16824。** [上一段](archive/STATUS_HISTORY.md#2026-12-26-borel-2-到-u16824-后的恢复)的原目录仍停在 u16740。12 月 27 日提交的[续训配置](TRAINING.md#3-the-live-recipe)保留双卡 TF32、出牌网学一遍、裁判学两遍。[每桌保证一席用当前模型](reports/borel2-participation-2026-12-29.md)，有可选旧版时，另外三席（包括搭档）各自抽到旧版的概率从 50% 调至 25%。这次还同时启用整块编译和部分 CUDA 图。尚无这套组合的双 L40S 运行记录。[单项短测](topics/training-speed.md#borel-2-把学习计算整块编译)不能证明它已生效。

**正式评测曲线到 u16120。** 对 DanLM v1，u13268、u14632、u16120 的每局净赢级数都高于 u12028，三者之间仍难分高下。u16120 每局净赢 0.557 级，95% 区间 [0.522, 0.591]。见[22 个评测点和同牌复核](topics/deal-luck-and-strength.md#borel-2-正式评测到-u16120)及[实时图](../README.zh-CN.md#borel-2-训练进度)。这项评测不衡量整场过 A 或天梯名次。

[12 月 29 日离线复核](reports/offline-review-2026-12-29.md)另测了 u16824。对 DanLM 与 u16120 的[净级差](reports/borel2-danlm-replay-2026-12-29.md)还难分辨。[近期两份存档各取一半](reports/borel2-averaging-2026-12-29.md)，两次直接对打都赢过较新的一份。保留平均版做评测对照，正式恢复点和 Botzone 玩家不变。

[正式交接和保护范围](TRAINING.md#formal-run-handoff) · [本机运行日志](../.work/borel2-formal-20261221/STATE.md) · [本机提交回执](../.work/borel2-formal-20261221/fast25-1227/submit2.log)

## 实验复核

12 月 26 日（多伦多），[逐篇勘误和复验](reports/recheck-2026-12-26.md)已区分旧记录重算、重新发牌和代码测试。Theorem 的两项末局收益未在独立牌上确认。旧联盟的五个验收对手都参与过训练。暗牌重排修复影响用到进还贡的搜索实验。普通自博弈和直接对打不调用该重排。已核到 u10241 的正式学习样本总数不变。复核分支未替换运行中的训练包。

## Borel 3 的 64 位置主方案已加入头游预测和分歧续打

12 月 29 日（多伦多），[四家各 15 个点数位置和 1 个座位位置](../train/README.md#borel-3-reference)仍为主方案，保留张数和牌面分配预测。[续打实验](topics/critic-and-advantage.md#borel-3-的训练设想)让候选出法读完前四层后更新一次，抽查想一圈和四圈选牌不同的局面，残局补打到头游。[单张 T4 短测](reports/borel3-branches-2026-12-29.md)中，四对合批让四次更新都更快。另测优先看分差小的牌，在主局不变的情况下更常找到分歧。两个开关都默认关闭，未测长期训练和牌力。59 位置对照暂不做提速。

同日晚间（多伦多），主干另合入三项默认关闭的 Borel 3 能力并完成本机 CPU 验收：一是[在线 1 步裁判反事实监督](../train/borel3/critic_teacher.py)（`--critic-distill-*`），用训练期 16 槽裁判给候选出法算 `log pi + βV` 软目标直接教最深出口；二是[公开信息残局筛题](../train/borel3/screening.py)（`--prioritize-endgame`），按残局、接对手牌与出/过分差优先挑分歧；三是[可部署推理期搜索](../eval/borel3_search.py)，支持保留 16 槽裁判与牌面/张数读牌头做纯公开信息采样与零泄露核验。三项均已完成本机测试与门禁，尚未跑 GPU 长期训练与牌力对照。

12 月 23 日，在[公开历史合批](topics/training-speed.md#borel-3-的-64-位置提速)的基础上，[Colab T4 的 32 桌同牌短测](topics/training-speed.md#borel-3-的学习阶段提速)验证了 `--fast-learner`。每次学习用时减少 34.2%（逐次 32.3%–37.7%），每秒有效决策从 61.08 个增至 85.73 个（76.22–94.61），整卡最高采到 4.83 GiB。均为 FP32。该次未分配到 L4，未测 TF32。12 月 26 日另有[深度 4 的精度和编译短测](reports/gpu-checks-2026-12-26.md)。尚未正式训练或比较牌力。

## Borel 1 已收官

| 模型 | 收官记录（2026 年，多伦多） | 收官评测用的存档 |
|---|---|---|
| Sketch | [12 月 5 日](reports/sketch-u33728-2026-12-05.md) | `u36000` |
| Lemma | 12 月 19 日 | `u68722` |
| Theorem | 12 月 17 日 | `u68722` |

[训练记录](TRAINING.md#0-today)中，Lemma 和 Theorem 各自独立训练。两者的收官评测都使用 u68722，引用时要写明模型名。12 月 28 日的[权重平均试验](reports/borel1-weight-averaging-2026-12-28.md)另用 Lemma u71052 作对照。

[最终存档两两对打](reports/borel1-round-and-match-2026-12-22.md)时，Theorem 对 Lemma 单局净赢 0.028 级，95% 区间 [−0.007, +0.064]。从打 2 到过 A，Theorem 赢了 1,152 场中的 627 场，胜率 54.43%，95% 区间 [51.91%, 56.94%]。比较 Borel 2 时，单局跟踪进度，整场单独评测。

## Botzone 现用 Theorem u68722

12 月 22 日，项目负责人确认，[Botzone 天梯](topics/action-set-and-botzone.md)使用 Theorem 最终存档 `u68722`。

12 月 29 日，[固定另三人的线下对照](reports/borel2-single-seat-2026-12-29.md)中，Borel 2 u16824 和两个旧存档的平均版都落后于 Theorem。建议保留现用版本。

[12 月 14 日的上榜记录](topics/action-set-and-botzone.md#前四组天梯)和[当时的选版依据](reports/local-ladder-2026-12-14.md)对应 u36456。最新存档的实际名次要看该版本的天梯记录。

## 盲测牌桌已完成 32 桌首局模拟

12 月 22 日，[最终版阵容](topics/action-set-and-botzone.md)在本机模拟到 32 桌开局。现有 VPS 的同机评测结束后，[4 个独立推理进程](reports/table-inference-2026-12-22.md)通过 32 桌首局模拟。部署包默认上限 32 桌。当时尚未开放公网。

[第一代收官评测](reports/borel1-round-and-match-2026-12-22.md) · [研究边界](DESIGN.md) · [文档地图](README.md) · [以前的状态](archive/STATUS_HISTORY.md)
