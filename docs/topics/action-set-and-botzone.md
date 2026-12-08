# 模型能选什么牌、能看到什么，以及 Botzone 入口

更新于 2026-12-04。这一页回答：规则档、可选出法、公开信息现在是什么；11 月 29 日五份出牌报告最后的结论是什么；进贡还贡谁来选；Botzone 上现在跑的是哪一版。看不懂的词查 [术语对照表](../GLOSSARY.md)。

名词：配子 = 红桃级牌，可以当别的牌用；报小 = 用配子报一张更小的牌，让队友接走；house = 项目自己的规则，训练和内部评测用；ogd = OpenGuanDan 模拟器的规则，只用于核对引擎；Botzone = 在线对战平台；抗贡 = 输方合起来有两张大王，这一局不进贡；候选 = 这一次可以选的出法；出法约简 = 把看起来重复的候选删掉，少打几次分；兜底 = 出牌程序出错或超时时改用的保守出法。模型线：**旧主线**（9 月起）、**加宽版**（旧报告里叫“大模型”，11 月 20 日起）、**新配方**（11 月 27 日起）。

## 现在的结论

- **训练和出牌默认给出全部合法出法**，同一组牌的每种牌型、每种报点各占一个选项；不同花色的自然牌也分开。只有规则上没法区分的才合并：同牌面的两张、两副牌的编号、配子声明成哪个花色、两张配子当三带二的对子时写哪一对。[最终位置](../reports/play-support-review-2026-11-29.md) · [RULES.md](../RULES.md)
- **配子可以报小**：单出一张可报 2 到 A，两张可报任意点数的对子；王不能被代替。house 和 Botzone 相同，ogd 关闭。[同上](../reports/play-support-review-2026-11-29.md)
- **抗贡时谁亮了大王，模型现在看得见**（单贡末游、双贡各家亮的座位）。模型输入的格式没变，旧存档还能加载；Botzone 双下抗贡不公布持有人，不标。[同上](../reports/play-support-review-2026-11-29.md)
- **进贡和还贡仍由固定规则选**，模型不学。两次试学或试换都没有超过规则。[旧模型试学](../reports/M2-A2.md) · [11 月 29 日试换还牌](../reports/back-return-trial-2026-11-29.md)
- **旧存档和新规则下的数字不能直接比。** 已有存档都没在新出法上训练过；11 月 29 日排队的从头训练（同 11 月 27 日配方）是第一轮。[启动记录](../reports/full-actions-run-2026-11-29.md)
- **Botzone 上现在是 v9**（u36000，不开搜索，12 月 6 日 01:35 多伦多时间上线；权重 `gz_actor_u36000.npz` 25,799,384 字节，SHA-256 `501c489a…`，代码 48.6 KB；本地裁判 100 局 0 次非法、选牌与训练用程序一致、最慢一步 57 毫秒；排名分沿用 1142.99，线上对局还没看）。之前 v8（u27652，12 月 4 日）、10 月 22 日的兜底修复和 11 月 29 日的修改都在里面。再之前是 v7（旧主线 m7 u73780 加搜索，10 月 13 日到 12 月 4 日）。[v8](../reports/greedy-fresh-u27652-2026-12-04.md) · [v5～v7](../reports/botzone-search-2026-10-04.md)
- **Botzone 上的出牌程序从 12 月 4 日起能跑 11 月 30 日这一轮的结构。** 平台上没有训练用的软件，只有基础的数值计算工具（NumPy），所以出牌程序是另写的一份；和训练用程序逐个决策对照一致，本地 100 局 0 非法。u27652 打包成新版本，不开搜索（大模型在 6 秒内抽不够牌局，搜索改不了选择）。[记录](../reports/greedy-fresh-u27652-2026-12-04.md)

- **Botzone 天梯分按“一对局”结算，不按单局。** 每次天梯是同样四个 bot、同样的队伍连打两副，第二副两队交换手牌；两副我们得失的级数加起来，正的算赢、零算平、负的算输，再按 Elo 加减分。净赢 1 级和净赢 5 级加的分差不多（约 +5），对手分越高赢了加得越多；平局对上分比我们低的对手会小扣（约 −0.3）。所以“这一副赢了却掉分”，是同组另一副输得更多（例：+1 和 −3，−5.6 分）。队友分高低看不出影响。官方[天梯说明](https://wiki.botzone.org.cn/index.php?title=天梯)只写了 Elo 两两计算。[12 月 4 日核对的 10 组](../reports/data/botzone-ladder-2026-12-04/pairs.csv)

## 试过什么，结果怎样

| 日期 | 做了什么 | 结果 | 报告 |
|---|---|---|---|
| 9-21～22 | 规则引擎和 house 规则核对：OpenGuanDan 档案、网上规则 | 多数一致；双贡平点方向当时相反，之后改成官方顺时针；过 A 失败回 2 是变体 | [ogd 档](../ogd_profile_findings.md) · [网络核对](../reports/rules-web-check.md) |
| 9-21 | 旧 MLP 试学进贡、还贡（4,096 局面，换 3 次随机起点各练一次） | 1,000 副复式对固定规则 −0.08、−0.06、−0.09 级，保留规则 | [报告](../reports/M2-A2.md) |
| 10-03～04 | 做 Botzone 入口，首个线上版本是旧主线 u15094；随后 u20264 加搜索 | 本地 600 局 0 非法、0 兜底；搜索在线算力很少，331 次决策只改了 5 次 | [入口](../reports/botzone-bot-2026-10-03.md) · [搜索](../reports/botzone-search-2026-10-04.md) |
| 10-06 | 给外部顾问的进贡还贡说明和配对数据 | 规则和 DanLM 的还牌选择差很多（选同一张的比例：还给对手 42%、还给队友 24%），但进贡局得分测不出差；不是实验 | [说明](../reports/tribute-learning-brief-2026-10-06.md) |
| 10-06、13 | Botzone 升级 m2（旧主线 u35588）、m7（旧主线 u73780） | v6、v7，搜索设置不变 | [记录](../reports/botzone-search-2026-10-04.md) |
| 10-22 | 查线上合法性，修异常兜底 | 60 局、24 万候选合法；兜底的贡牌错误已修在本地，**没有上线** | [审计](../reports/botzone-legality-audit-2026-10-22.md) · [修复](../reports/botzone-fallback-fix-2026-10-22.md) |
| 11-27 | 查两件事：评测里两边规则程序看法不同而不算数的牌（作废牌），和出法约简 | 当时的结论是：不放开配子，报小影响不到 0.01 级；全面放开候选约翻倍，收益估计不到 0.02 级 | [差距检查](../reports/gap-diagnostics-2026-11-27.md) · [方案](../reports/from-scratch-run-2026-11-27.md) |
| 11-29 | 五份出牌报告，见下节 | 先后发现：约简删掉了队友需要的低报；同花顺误判影响贡牌；Botzone 三处错误；入口改了模型输入 | [审计](../reports/play-support-audit-2026-11-29.md) → [修复](../reports/play-support-fixes-2026-11-29.md) → [反查](../reports/play-support-followup-2026-11-29.md) → [合并规则](../reports/play-information-2026-11-29.md) → [复查](../reports/play-support-review-2026-11-29.md) |
| 11-29 | 用新配方 u7316（不再训练），靠推演选还牌 | 还给队友 +0.011 级、对手 −0.050，区间都跨零，达不到预定门槛，不接入训练 | [报告](../reports/back-return-trial-2026-11-29.md) |
| 12-04 | Botzone 出牌程序支持新结构，打包 u27652 | 120 个决策与训练用程序选择全同；本地 100 局 0 非法；3.6 版 Python 容器一步 22 毫秒、57 MB | [记录](../reports/greedy-fresh-u27652-2026-12-04.md) |
| 12-04 | 核对天梯分怎么算：最近 20 局（10 组）的得失和分数变化 | 10 组全部符合“两副合计定胜负，Elo 计分，赢多少级不影响”；对手分是读取时的分，不是开局时的 | [数据](../reports/data/botzone-ladder-2026-12-04/pairs.csv) |
| 11-29 | 用完整出法从头训练 | 已排队，没有结果；3 亿决策时和 u4588（新配方）比，各用自己的规则评 | [记录](../reports/full-actions-run-2026-11-29.md) |

## 11 月 29 日五份报告：最后算数的是哪些

最后一份（复查）为准，前面的证据仍可看。被它或同日后来报告撤回的说法：

- **"花色去重（只有花色不同的出法只留一个）继续开启"**（审计、修复）：撤回。默认改为完整出法，花色不同就是不同的牌。
- **"house 的单张或一对配子只能当级牌"**（反查、合并规则）：撤回。house 现在可以报小。
- **"Botzone 按两副牌的编号把候选拆开，并把编号写进模型输入"**（合并规则）：撤回。两副牌完全一样，编号只在填写答复时选；修之前的测量里，18.5% 的有选择的决策会因为那种输入而改变。
- **"三带二的副点有 12 种，各占一个选项"**（合并规则）：撤回。用两张配子当对子只算一手，答复里固定填一种；炸弹另算。
- **保留的结论**：同一手五张牌报三个 5 或三个 9，前者让队友直接走完，升 3 级对升 1 级。这是一个残局的结果，平均棋力没有测过。

最后的默认设置（已用规则引擎核对）：配子报小（`pure_wild_declarations`）在 house、Botzone 打开，ogd 关闭；花色去重（`suit_dedup`）和删掉被更好报法压过的报法（`prune_dominated_readings`）都关闭；配子的用法（`wild_usage`）是全部给出（`all`）。

## 还没弄清的

- 新规则、新出法对平均棋力的影响，没有测过。
- 候选从 10.3 增到 24.8，训练会慢多少，没有测过。
- Botzone 线上有没有遇到过审计里那几个错误（单贡首家、还牌超限等），没有测过。
- 新出法下的模型会不会学会配合着报小。
- 从存档接着练时，程序不检查可选出法是否变过，11 月 27 日那轮训练用的是删减过的集合。
- 双下抗贡时 Botzone 不公布持有人，入口不标；影响多少没有测。

## 和代码的关系（给开发者和 AI 看）

牌主读到上面就够了。

- 规则字段在 `cpp/include/gd/config.h` 的 `RuleConfig`、`ActionConfig`（双贡平点方向是 `tribute_tie`）；依据和测试向量见 [RULES.md](../RULES.md)。`RuleConfig.botzone()` 是平台的贡牌、还牌和首出规则，`RuleConfig.ogd()` 只用于对照。
- 当前训练脚本没有传任何出法开关：`train/history_config.py` 的 `action_config()` 固定用完整出法，`wild_usage` 默认 `all`。`train/history_population.py` 的 `HOUSE_ACTION_SET` 已改为 `full_face_multisets_v2`，旧标签的行为探针会重建。
- **旧存档怎么评**：报告说关掉 `pure_wild_declarations` 并用旧的出法设置。现在的评测命令只有 `--wild-usage`，没有给 `pure_wild_declarations`、`suit_dedup`、`prune_dominated_readings` 的开关（11 月 29 日在 `eval/` 和 `train/` 里查过，没有引用）；要复现旧评测得在代码里传规则，或用旧提交。
- 固定的进贡还贡规则在 `cpp/src/bots.cpp` 的 `tribute_bot`，训练、评测、网页都用它。评测工具 `eval/tribute.py` 还在，还贡试验的 `eval/back_return_*.py` 已于 12 月 7 日删除；学进贡的训练代码 `train/tribute.py` 已删（[清理记录](../reports/code-cleanup-2026-11-29.md)）。
- Botzone：`eval/botzone/`（`bot.py` 入口、`pyengine.py` 纯 Python 规则、`mirror.py` 还原牌局、`search.py` 搜索、`numpy_actor.py` 推理、`pack.py` 打包）。`tests/fixtures/botzone_guandan_judge.py` 是平台原裁判的副本。

`eval/botzone/numpy_actor.py` 实现两种结构：旧主线的单读取器，和 11 月 30 日这一轮的解码器结构（`private_hidden`、`private_decoder_layers`、`private_obs_mode` 遮蔽、`negative_slope`、`hidden_norm`、`candidate_afterstate`、`candidate_context`）。`validate_architecture` 在导出和加载时仍拒绝 `window`、`response_mode` 为 `explicit`、`style_input`、`private_qk_norm` 非 `none`、`private_fusion` 非 `sum`，以及只开 `private_hidden` 或只开解码器的组合。`tests/test_botzone.py` 对两种结构都和 torch 对照（2026-12-04）。

- 浏览器对战：真人座位和 AI 提示都用完整出法（[play/README](../../play/README.md)）。

## 怎样维护这一页

- 规则、出法或 Botzone 上线有变化，就改「现在的结论」和表格；后来的报告与前面的不一致，写明以哪份为准。
- 上半部分写给牌主：不用代码名和英文行话，非用不可就当场解释。
- 带日期的报告是证据，不改写；改动评测规则时，写清旧存档该怎么评。
