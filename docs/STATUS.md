# GuanZero 现在离第一有多远

**先进入 Botzone 前五，再稳定排第一，领先到很难用短期运气解释。** 只靠从零开始的自我对弈学出牌。外部模型和真人牌局只做评测。

[实验索引](reports/README.md) · [逐篇勘误](reports/data/recheck-2026-12-26/corrections.md) · [训练与恢复](TRAINING.md) · [术语](GLOSSARY.md)

## Borel 2 已到 u16824，暂停等待续训

**截至 12 月 26 日 23:52（多伦多），没有新训练在跑。** 共享盘卡顿后，短测作业 27863 仍在清理（`COMPLETING`），Velocity 唯一的 L40S 节点正在排空（`draining`，原因是 `Kill task failed`）。本机续训、曲线和存档三个服务都在运行。续训控制器每 10 分钟检查一次，待节点恢复、队列清空且校验通过后，自动从 u16824 续跑原版 Base（`204c8b1a`，`a1c2`）。

12 月 26 日，作业 27457 正常停在 u12506。根据[双 L40S 一小时对照](reports/borel2-recipe-2026-12-26.md)，作业 27769 改用[出牌网学一遍、裁判学两遍的配置](TRAINING.md#3-the-live-recipe)，续训 4,318 轮到 u16824，未耗尽显存。[最后 100 轮和两次原版短测](topics/training-speed.md#borel-2-同一小时多做了多少更新)的平均回执间隔为 8.81–9.58 秒/轮。

八个进程完成 u16824，训练器正常退出。最后两次共享盘同步超时，调度器将 27769 记为 `FAILED 4:0`。**原目录的 `latest.pt` 仍是 u16740，续训用独立恢复目录的完整 u16824。** 最终存档与节点直读、本机副本一致，连同 35 份周期存档共核验 36 份，未删除旧存档。

对 DanLM v1，u8928 到 u12028 的三千多轮未见明确进步，其间的 [u9920](reports/borel2-depth-2026-12-25.md) 为 +0.435 [+0.400, +0.473]。此后三个评测点的每局净级数均超过 u12028 的 +0.418 [+0.383, +0.454]。u13268 为 +0.524 [+0.487, +0.558]，u14632 为 +0.532 [+0.499, +0.565]，最新的 **u16120 为 +0.557 [+0.522, +0.591]**（方括号为 95% 区间）。三者之间仍难分高下，不能把提升全归给换配方。

[近期存档平均工具](../scripts/average_checkpoints.py)（`--auto-recent`）已合入主线 `99139e20`，无需额外训练。[对照实验](reports/borel2-sample-efficiency-2026-12-26.md)分开测了评测时平均存档和训练时减少旧对手。

[两组旧编译方案](reports/gpu-checks-2026-12-26.md#borel-2-把学习计算整块编译)在双 L40S 上首次学习都失败。[加速候选](topics/training-speed.md#borel-2-把学习计算整块编译) `t3/speed-relax-gates-and-compile-candidate`（`d1a71016`）包含整块编译、放宽检查的记录和回退办法、PyTorch 2.11 修复、续训时覆盖 `--snapshot-probability` 和七类 CUDA 图共享显存池。本机和 Colab 已做专项检查，待节点恢复后在双 L40S 复验。

完整交接和评测回执仅存本机。见[正式训练记录](../.work/borel2-formal-20261221/STATE.md)、[恢复交接](../.work/borel2-formal-20261221/compile-1227/HANDOFF.md)、同一训练目录下的 `live/u*/point.json` 和 `merged.json`，以及[双卡短测](../.work/velocity-compile-bench-20261227/REPORT.md)。

[实时进度和评测曲线](../README.zh-CN.md#borel-2-训练进度)分别显示训练、存档和已完成的评测。每个评测点用固定的 4,000 副牌对 DanLM v1 换座打两局。[并行评测](topics/deal-luck-and-strength.md#borel-2-并行评测核对)由 GitHub Actions 执行，失败时由本机接手。训练奖励仍用单局净级数，整场过 A 和 Botzone 单独评测。

恢复或整理文件前先查[正式训练交接表](TRAINING.md#formal-run-handoff)。续训仍依赖 Lemma 旧目录里的停止标记。故障段的恢复文件、未完成评测和原始对局记录受保护。

## 实验复核

12 月 26 日（多伦多），[逐篇勘误和复验](reports/recheck-2026-12-26.md)已区分旧记录重算、重新发牌和代码测试。Theorem 的两项末局收益未在独立牌上确认。旧联盟的五个验收对手都参与过训练。暗牌重排修复影响用到进还贡的搜索实验。普通自博弈和直接对打不调用该重排。已核到 u10241 的正式学习样本总数不变。复核分支未替换运行中的训练包。

## Borel 3 的 64 位置主方案已加入头游预测和分歧续打

12 月 25 日（多伦多），[四家各 15 个点数位置和 1 个座位位置](../train/README.md#borel-3-reference)仍为主方案，保留张数和牌面分配预测。[新实验](topics/critic-and-advantage.md#borel-3-的训练设想)让候选出法读完前四层后更新一次，训练时抽查想一圈和四圈选牌不同的局面，残局补打到头游。CPU 已核对出牌、训练和恢复，未测这组改动的 GPU 开销或牌力。59 位置对照暂不做提速。

12 月 23 日，在[公开历史合批](topics/training-speed.md#borel-3-的-64-位置提速)的基础上，[Colab T4 的 32 桌同牌短测](topics/training-speed.md#borel-3-的学习阶段提速)验证了 `--fast-learner`。每次学习用时减少 34.2%（逐次 32.3%–37.7%），每秒有效决策从 61.08 个增至 85.73 个（76.22–94.61），整卡最高采到 4.83 GiB。均为 FP32。该次未分配到 L4，未测 TF32。12 月 26 日另有[深度 4 的精度和编译短测](reports/gpu-checks-2026-12-26.md)。尚未正式训练或比较牌力。

## Borel 1 已收官

| 模型 | 训练结束（2026 年，多伦多） | 最终存档 |
|---|---|---|
| Sketch | [12 月 5 日](reports/sketch-u33728-2026-12-05.md) | `u36000` |
| Lemma | 12 月 19 日 | `u68722` |
| Theorem | 12 月 17 日 | `u68722` |

[训练记录](TRAINING.md#0-today)中，Lemma 和 Theorem 各自独立训练。两者的最终更新号相同，引用时要写明模型名。

[最终存档两两对打](reports/borel1-round-and-match-2026-12-22.md)时，Theorem 对 Lemma 单局净赢 0.028 级，95% 区间 [−0.007, +0.064]。从打 2 到过 A，Theorem 赢了 1,152 场中的 627 场，胜率 54.43%，95% 区间 [51.91%, 56.94%]。比较 Borel 2 时，单局跟踪进度，整场单独评测。

## Botzone 现用 Theorem u68722

12 月 22 日，项目负责人确认，[Botzone 天梯](topics/action-set-and-botzone.md)使用 Theorem 最终存档 `u68722`。

[12 月 14 日的上榜记录](topics/action-set-and-botzone.md#前四组天梯)和[当时的选版依据](reports/local-ladder-2026-12-14.md)对应 u36456。最新存档的实际名次要看该版本的天梯记录。

## 盲测牌桌已完成 32 桌首局模拟

12 月 22 日，[最终版阵容](topics/action-set-and-botzone.md)在本机模拟到 32 桌开局。现有 VPS 的同机评测结束后，[4 个独立推理进程](reports/table-inference-2026-12-22.md)通过 32 桌首局模拟。部署包默认上限 32 桌。当时尚未开放公网。

[第一代收官评测](reports/borel1-round-and-match-2026-12-22.md) · [研究边界](DESIGN.md) · [文档地图](README.md) · [以前的状态](archive/STATUS_HISTORY.md)
