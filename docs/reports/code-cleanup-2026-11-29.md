**中文** | [English](code-cleanup-2026-11-29.en.md)

# 删掉不再使用的代码（2026-11-29）

这是一次代码清理的记录，没有新的测量，也没有改动模型、规则引擎或训练配方。

## 做了什么

从现在还在用的入口出发，顺着 import 找出所有用得到的文件；用不到的删掉，
只测这些文件的测试也一起删掉。

"还在用的入口"指：

- 训练：`train.history_ddp`、`train.history_ppo`（Velocity 上跑的就是它们），
  `train.checkpoint_average`，以及旧 MLP 的 `train.dmc`（CI 的 preflight 还在用）。
- 评测：`eval.danlm.arena`、`eval.danlm.batched_arena`、`eval.history_frozen`、
  `eval.lineage_eval`、`eval.paired`、`eval.crossplay`、`eval.record_games`、
  `eval.search*`、`eval.tribute*`、`eval.back_return_*`、`eval.private_attention_audit`。
- 出牌端：`eval/botzone/`、`play/`。
- 11 月 25 日决定保留的 OpenGuanDan 天梯（`eval/ogd_ladder/`、`eval/ogd_adapter/`），
  以及 Linux 上的 DanZero-V1T 基线（`eval/v1t/`）。
- `docs/TRAINING.md` 里写了用法的六个测速工具（`bench/history_arms.py` 等）。
- C++ 规则引擎、Python 绑定、oracle 全部没动。

## 删了什么

| 类别 | 文件数 | 行数 | 说明 |
|---|---:|---:|---|
| `bench/` 里的一次性诊断脚本 | 69 | 13,973 | 历史记忆、qknorm、公开历史预测等已经做完的诊断，结论都在各自的报告里 |
| 旧 MLP 的 PPO/联赛训练 | 5 | 3,549 | `train/ppo.py`、`ppo_actors.py`、`league.py`、`opponents.py`、`rollout_buffer.py` |
| 旧 MLP 的 critic 和 Q-boost 试验 | 3 | 557 | `train/critic.py`、`q_boost.py`、`q_critic.py` |
| M2 的信念/记忆/进贡学习试验 | 6 | 2,500 | `train/behaviour_probe.py`、`belief_experiment.py`、`belief_memory.py`、`memory_experiment.py`、`tribute.py`、`tribute_data.py` |
| 一次性的存档转换脚本 | 2 | 1,210 | `train/history_sequence_migrate.py`、`history_fusion_migrate.py` |
| 只给上面这些用的评测脚本 | 12 | 3,322 | `eval/collect_belief.py`、`collect_critic.py`、`critic_noise*.py`、`q_boost_*.py`、`exploiter.py`、`league_smoke.py`、`pruning_audit.py`、`style_coverage.py`、`history_habit_eval.py` |
| 旧的 RunPod 启动和实验编排 | 14 | 2,527 | `infra/runpod.py`、`watchdog.py`、`history_pilot.py`、`history_*_experiment.py`、`Dockerfile` 等 |
| 旧 MLP 的训练配置 | 14 | 503 | `train/configs/` 里 ppo、league、b8、b9、b11 开头的 |
| 只测上面这些的测试 | 56 | 8,051 | 另有 10 个测试文件只删掉了用到已删代码的那几条 |
| `scripts/benchmark-paged-attention.sh` | 1 | 65 | 它调用的脚本已删 |

合计删掉 182 个文件。除文档以外的代码从 99,004 行降到 61,819 行，少了 37.6%。

`scripts/preflight.sh` 去掉了 `ppo` 分支，只剩 DMC 那一条（CI 用的就是这条）。

## 没有受影响的

- 旧 MLP 模型仍然可以加载和评测：B8、B11（PPO 训练出来的）、M1 的存档删除后都用
  `eval.policies.load_policy` 实际加载过。
- 现在的 Transformer 存档（旧主线 u99200、大模型 u17465 和 u35588）同样加载过。
- 所有保留下来的命令行入口都跑过 `--help`。
- Python 测试：删除前 2,061 通过、2 失败（这两条依赖本机已经不存在的 `.work` 文件，
  测的正是被删的诊断脚本）、434 跳过；删除后 1,586 通过、0 失败、430 跳过。
- 三条测当前训练代码的测试原本借用了被删模块里的小工具，已改成不依赖它们后保留：
  `test_unsupported_large_paths_reject`、`test_cuda_habit_views_start_on_policy`、
  `test_split_habit_collected_log_probs_match_recompute`。

## 需要知道的

- **旧报告里提到的脚本可能已经不在了。** 要看或者要跑，用删除前的最后一个提交：
  `git show 767f7f9:bench/某脚本.py`，或者 `git checkout 767f7f9 -- 路径` 取回来。
- **源码指纹变了。** 续训时的"源码一致"检查会把这次删除当成源码改动（任何提交都会这样）。
  Velocity 上排着的作业 23390 用的是它自己打包好的源码，不受影响；以后如果用这棵树重新打包再续训，
  需要照常加 `--allow-source-change`。
- 历史文档（`docs/archive/STAGE_B_TODO.md`、`docs/archive/TRAINING_EVIDENCE.md`、`docs/archive/STATUS_HISTORY.md` 等）原样保留，
  里面的旧路径没有改。`TRAINING.md`、`DESIGN.md`、`PY_API.md`、`docs/archive/COMPUTE_GUIDE.md` 里提到已删文件的几处已更新。

## 为什么没有删到一半

剩下的代码里几乎没有闲置的了：逐个函数查过，完全没人引用的只有约 44 行，只被测试引用的约 315 行。
再往下删就要动还能用的工具（比如 `eval/v1t/`、注意力审计、六个测速工具、OpenGuanDan 对拍工具、
旧 MLP 的 DMC 训练），全删掉也只到约 45%，所以没有动。
