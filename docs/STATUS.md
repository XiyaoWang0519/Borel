# GuanZero 现在离第一有多远

**先进入 Botzone 前五，再稳定排第一，领先到很难用短期运气解释。** 只靠从零开始的自我对弈学出牌。外部模型和真人牌局只做评测。

## Borel 2 正在训练

12 月 24 日 00:12（多伦多）核对，作业 27296 正在运行。此前因[显存不足](topics/speed.md)从 u3720 恢复，已通过原故障位置。现用两张 L40S、八个进程，每次申请 24 小时。每批仍学八场，分两次各算四场，不改对手池。下一段从实际存档继续，没有累计更新目标。

[实时进度和评测曲线](../README.zh-CN.md#borel-2-训练进度)分别显示训练、存档和已完成的评测。每个评测点用固定的 4,000 副牌对 DanLM v1 换座打两局。[并行评测](TRAINING.md#borel-2-live-figure)由 GitHub Actions 执行，失败时由本机接手。训练奖励仍用单局净级数，整场过 A 和 Botzone 单独评测。

恢复或整理文件前先查[正式训练交接表](TRAINING.md#formal-run-handoff)。续训仍依赖 Lemma 旧目录里的停止标记。故障段的恢复文件、未完成评测和原始对局记录受保护。

## Borel 3 的 64 位置主方案已完成 GPU 提速短测

12 月 23 日（多伦多），牌主选定[四家各 15 个点数位置和 1 个座位位置](../train/README.md#borel-3-reference)为主方案。保留[各家各点数的张数预测](topics/critic-and-advantage.md#borel-3-的训练设想)、牌面分配和两路续打预测。59 位置对照暂不做提速。

在[公开历史合批](topics/speed.md#borel-3-的-64-位置提速)的基础上，[Colab T4 的 32 桌同牌短测](topics/speed.md#borel-3-的学习阶段提速)验证了 `--fast-learner`。每次学习用时减少 34.2%（逐次 32.3%–37.7%），每秒有效决策从 61.08 个增至 85.73 个（76.22–94.61），整卡最高采到 4.83 GiB。均为 FP32。L4 未分配成功，TF32 尚待验证。尚未正式训练或比较牌力。

## Borel 1 已收官

| 模型 | 训练结束（2026 年，多伦多） | 最终存档 |
|---|---|---|
| Sketch | 11 月 30 日 | `u36000` |
| Lemma | 12 月 19 日 | `u68722` |
| Theorem | 12 月 17 日 | `u68722` |

[训练记录](TRAINING.md#0-today)中，Lemma 和 Theorem 各自独立训练。两者的最终更新号相同，引用时要写明模型名。

[最终存档两两对打](reports/borel1-finals-2026-12-22.md)时，Theorem 对 Lemma 单局净赢 0.028 级，95% 区间 [−0.007, +0.064]。从打 2 到过 A，Theorem 赢了 1,152 场中的 627 场，胜率 54.43%，95% 区间 [51.91%, 56.94%]。比较 Borel 2 时，单局跟踪进度，整场单独评测。

## Botzone 现用 Theorem u68722

12 月 22 日，项目负责人确认，[Botzone 天梯](topics/action-set-and-botzone.md)使用 Theorem 最终存档 `u68722`。

[12 月 14 日的上榜记录](topics/action-set-and-botzone.md#前四组天梯)和[当时的选版依据](reports/local-ladder-2026-12-14.md)对应 u36456。最新存档的实际名次要看该版本的天梯记录。

## 盲测牌桌已完成 32 桌首局模拟

12 月 22 日，[最终版阵容](topics/action-set-and-botzone.md)在本机模拟到 32 桌开局。现有 VPS 的同机评测结束后，[4 个独立推理进程](reports/table-inference-2026-12-22.md)通过 32 桌首局模拟。部署包默认上限 32 桌。当时尚未开放公网。

[训练与恢复](TRAINING.md) · [第一代收官评测](reports/borel1-finals-2026-12-22.md) · [研究边界](DESIGN.md) · [专题与报告](README.md) · [术语](GLOSSARY.md) · [以前的状态](archive/STATUS_HISTORY.md)
