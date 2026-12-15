**中文** | [English](STATUS.en.md)

# GuanZero 现在离第一有多远

**先进入 Botzone 前五，再稳定排第一，领先到很难用短期运气解释。** 只靠从零开始的自我对弈学出牌。外部模型和真人牌局只做评测。

## Theorem u36456 已参加 Botzone 天梯

12 月 14 日 09:19（多伦多），`Theorem_u36456` 通过[平台测试](https://botzone.org.cn/match/6b1ff9f67645315f669a14ef)后从 1000 分参赛。11:43 [公开榜](https://botzone.org.cn/game/ranklist/65490c16ec1ab1389702dced)第 81，1016.24 分，第五名 1180.75 分。前四组 3 胜 1 平，只坐过两个位置，还看不出稳定名次。[两手黑桃 8 的复盘](topics/action-set-and-botzone.md#第二组天梯两局都出现了黑桃-8)

12 月 14 日，把四人桌的一席轮流换成三个候选，分别配 Sketch、DanLM 和 guandan-rl。三桌用同一批 2,048 组牌，每组两局，反序入座，重新发牌。两局合计赢组得 1 分，平组得半分。

| 候选 | 每 100 组得分 | 比旧版多得分 [95% 区间] |
|---|---:|---:|
| 旧版 Theorem u21700 | 53.50 | — |
| Lemma u33232 | 54.07 | +0.57 [−0.50, +1.62] |
| Theorem u36456 | **55.36** | **+1.86 [+0.76, +2.99]** |

[换搭档的结果和两手牌复盘](reports/local-ladder-2026-12-14.md)支持把新 Theorem 放在首位。三个阵容都包含 DanLM，没有覆盖未公开的天梯高手。**不能把这张表换算成名次。**

## 哪些决定已经有依据

1. **线上保留全部单精度数值。** [平台测试和前四组天梯](topics/action-set-and-botzone.md#前四组天梯)共 202 次响应，全部复现。平台最慢 2.301 秒，限时 6 秒。遇到出法特别多的牌，仍有超时风险。
2. **两条训练线继续并行。** [相同决策数或相近训练时间](reports/local-ladder-2026-12-14.md#两条线练到同一阶段谁更强)直接对打，都分不清谁更强。上限还没有答案。Sketch 已于 u36000 结束训练。
3. **暂不加线上搜索。** [只剩两家才算](reports/endgame-2026-12-14.md)，Theorem 这批 6,144 组最多多拿 2.5 分。[让 guandan-rl 开搜索](reports/local-ladder-2026-12-14.md#对手开搜索)，Theorem 每 100 组少拿 8.01 分 [5.69, 10.30]。下一步看还剩三四家时，怎样把搭档送得更早。
4. **保留每局摘要。** [换掉上一局的搭档记录](reports/partner-history-2026-12-14.md)会影响选牌，没测出用真记录能多赢。[盲测牌桌](reports/table-trial-2026-12-14.md)已通过本机和云端模拟，建议首次公网试用限 4 桌。还没开放，真人样本为 0。

## 训练与恢复

12 月 14 日 11:52，多伦多时间。Lemma 更新到 u37864，Theorem 到 u42435。学校算力已续。独立评测机已释放。现有[额度保护](TRAINING.md#theorem-credit-and-recovery)当时预计 12 月 17 日 18:56 请求 Theorem 存档停训，19:18 释放机器。时间随余额刷新，后续安排待定。

两条线沿用 `training/2026-12-12-3b83aea95caf`，恢复时避开已撤回的 `9c77ebebf72c`。[训练与恢复](TRAINING.md) · [对 DanLM 的进展](reports/ladder-2026-12-13.md) · [研究边界](DESIGN.md) · [专题与报告](README.md) · [术语](GLOSSARY.md) · [以前的状态](archive/STATUS_HISTORY.md)
