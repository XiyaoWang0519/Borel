# 训练有多快，为提速做过什么

更新于 2026-11-29。这一页回答：训练现在跑多快、时间花在哪里、哪些提速手段有用、哪些试过不用、哪些决定不要再重新讨论。

名词：一次更新 = 先打一批牌（**采样**）再更新模型（**学习**），现在一次约 6.5 万个决策；rank = 一起训练的一个进程；MPS = 让同一张卡上的多个进程同时用卡；快照 = 训练时拿来当对手的旧版自己。下面的模型线：**旧主线**（约 151 万参数）、**大模型**（658 万参数，11 月 20 日起）、**新配方**（11 月 27 日起）。

## 现在的结论

- **新配方约 7.5 秒一次更新**（2 张 L40S、8 个进程，采样约 2.8 秒、学习约 4.7 秒），和开了 MPS 的大模型相同。[11 月 27 日报告](../reports/from-scratch-run-2026-11-27.md)
- **时间主要花在学习阶段。** 大模型实测学习 5.61 秒，其中多进程同步梯度 2.10 秒（37%）、反向传播 1.80 秒、前向 1.18 秒；采样 4.06 秒，其中策略计算 1.88 秒、历史缓存 1.21 秒（当时没开 MPS）。[计时](../reports/large-decision-trunk-plan-2026-11-18.md)
- **CPU 比显卡型号更决定速度。** 同样 4 个进程的 RunPod 5090，Ryzen 9950X 那台比 EPYC 7543 那台快 1.61 倍。[测速](../reports/runpod-5090-speed-2026-11-24.md)
- **有用的大头已经都在用了**：历史缓存、合并快照推理、多进程共用一张卡、Triton 分页注意力、MPS（大模型约 1.2 倍）。剩下的几项每项只有约 1%，或者要大改。
- **11 月 23 日的决定：只快一两成、但改动大或有风险的，不做。** 当时放弃的两项（同卡进程在显卡上求和梯度、加大学习批量）估计只快约 1.18 倍，且前者出错不易察觉、后者会改变训练。**不要为一两成重新打开这个话题。** [记录](../reports/large-decision-trunk-plan-2026-11-18.md)
- **不做的手段（按既定规则）**：降低计算精度（TF32、BF16 一律不用）。[同上](../reports/large-decision-trunk-plan-2026-11-18.md)

## 试过什么，结果怎样

| 日期 | 做了什么 | 结果 | 报告 |
|---|---|---|---|
| 9-23～25 | 旧 MLP 的训练和评测：查热点、逐项提速、查显卡 | CPU 上完整更新 +8%；显卡上 9%；进程内流水线慢 1.4～2.2 倍，已删；4 个采样进程最好 | [扫描](../reports/perf-scan-2026-09-23.md) · [二轮](../reports/perf-followup-2026-09-24.md) · [显卡](../reports/perf-gpu-2026-09-24b.md) · [流水线](../reports/perf-pipeline-2026-09-25.md) |
| 9-26 | 引擎放 CPU、模型放显卡 | 1,575 对纯 CPU 876 决策/秒 | [报告](../reports/history-device-placement-2026-09-26.md) |
| 9-26 | 因果 SDPA 加历史缓存（早期小模型，单张 4090） | 完整更新 1.50～1.76 倍，显存占用大降 | [报告](../reports/history-stack-cuda-2026-09-26.md) |
| 9-27～28 | 采样端减少主机工作；4090 上采样 | CPU 冻结采样 +8%～19%；显卡冻结采样 1.46～3.48 倍，短完整训练约 1.95 倍 | [第一轮](../reports/history-host-throughput-2026-09-27.md) · [二三轮](../reports/history-host-throughput-round3-2026-09-27.md) · [4090](../reports/history-cuda-throughput-2026-09-28.md) |
| 9-28 | 4 个进程共用一张卡 | 1.78 倍，训练动态不变 | [报告](../reports/history-actor-ranks-2026-09-28.md) |
| 9-28 | 把多个快照的推理合成一次 | 1.355 倍；快照调用占采样 69%，但只占 38% 的行 | [报告](../reports/history-snapshot-batching-2026-09-28.md) |
| 9-29～10-01 | 重构训练循环、分页缓存、按长度分组等可选开关 | CPU 每次更新 1.71 倍；4090 上学习端改动没有可靠的整体提速（−1%～+1.5%） | [重构](../reports/training-stack-refactor-2026-09-29.md) · [学习端](../reports/history-learner-cuda-2026-09-30.md) · [剖析](../reports/speed-deep-dive-2026-10-01.md) · [主机](../reports/training-stack-2026-10-01.md) |
| 10-09 | 把旧主线结构的宽度 128 加到 256 | 更新慢 39.5%，24 GB 卡爆显存；没测棋力 | [报告](../reports/capacity-throughput-2026-10-09.md) |
| 10-13 | page-span（只算用到的历史页） | 2 卡 +10.3%，3 卡 +8.5%；11 月 3 日另一组上 +8.9% | [2 卡](../reports/training-stack-ab-2026-10-13.md) · [3 卡](../reports/training-startup-ecc-2026-10-13.md) · [11-03](../reports/league-page-span-2026-11-03.md) |
| 10-13 | 省去填充的投影计算（折叠、packed） | 折叠的数值差超过门槛，不能采用；packed 通过数值检查但没有提速（−1.08%），运行到第 98 次更新因非有限梯度停下 | [折叠](../reports/training-stack-ab-2026-10-13.md) · [packed](../reports/training-stack-next-2026-10-13.md) |
| 10-14 | 缓存取行、归约缓冲、索引复用 | 取行 +1.23%，保留；pinned 归约 −1.02%、索引复用 −0.44%，不采用 | [取行和归约](../reports/training-cache-reduce-2026-10-14.md) · [复用](../reports/training-cache-reuse-2026-10-14.md) |
| 10-14 | 把缓存写入拆开计时 | 注意力是最大一项，没有看到能直接省的；按要求停止 | [分项](../reports/training-append-detail-2026-10-14.md) · [等待](../reports/training-encode-wait-2026-10-14.md) |
| 10-18 | Triton 写的分页注意力 | 单张 L40S、新起的模型：1.39～1.40 倍 | [报告](../reports/paged-attention-prototype-2026-10-18.md) |
| 10-18 | 又一轮训练循环整理 | 部件快，整段 CPU 更新只 +0.7%～+2.6%；另一版 CPU 工作没合并，未采用 | [整理](../reports/training-throughput-refactor-2026-10-18.md) · [未合并](../reports/training-speed-cpu-2026-10-18.md) |
| 11-18 | 三项采样开关（Triton 公共注意力、解码器缓存、快照紧凑投影） | CPU 采样 +19%（后两项）；完整训练里的收益没有单独测 | [实现](../reports/velocity-rollout-optimizations-2026-11-18.md) · [调查](../reports/velocity-sequence-throughput-2026-11-18.md) |
| 11-19 | 上线前数值检查 | 旧门槛下几组超限，改成随大小放宽的门槛；修订后的 22151 通过，大模型训练用了全套开关 | [门禁](../reports/large-decision-trunk-plan-2026-11-18.md) |
| 11-22 | 一次性计时和求和拆分 | 求和本身约 1.45 秒；换主机内求和方式不更快；没改代码 | [计时](../reports/large-decision-trunk-plan-2026-11-18.md) |
| 11-24～25 | 租 RunPod 5090 测速 | Ryzen 那台 7,183 决策/秒（4 进程），多于 Velocity 两张 L40S 的 6,588；8 进程爆显存 | [报告](../reports/runpod-5090-speed-2026-11-24.md) |
| 11-25 | 把 MPS 加回启动脚本 | 大模型最后两段约快 1.2 倍（前后两段比，不是同时对照）；新配方从头开着 | [加回](../reports/large-decision-trunk-plan-2026-11-18.md) · [大模型](../reports/large-vs-old-2332M-2026-11-27.md) |

**占过训练时间的故障**（不是速度，但吃掉时间）：

| 日期 | 故障 | 处置 | 报告 |
|---|---|---|---|
| 10-12～15 | 旧主线 u74155 左右起梯度爆炸，约 3,100 次更新被污染，到 u77585 非有限停机 | 定位到 L40S 上带遮罩的注意力反向算错，改用 math 版；代码保留 | [定位](../reports/training-fixture-backward-2026-10-14.md) · [事件](../reports/main-gradient-blowup-2026-10-15.md) · [触发](../reports/training-sdpa-trigger-2026-10-15.md) |
| 10-13 | 一张显卡报不可纠正 ECC 错误，训练起不来 | 启动前逐卡检查，坏卡不用 | [报告](../reports/training-startup-ecc-2026-10-13.md) |
| 10-25～26 | 从 `/home` 读小文件太慢 | 训练环境和源码放节点本机内存，每 300 秒同步，连续失败就停 | [报告](../reports/velocity-nfs-staging-2026-10-25.md) |
| 11-29 | 新配方第二段向 `/home` 同步卡住停机，存档停在 u7316（日志到 u7401） | 原因未查明；新一轮用同一套同步脚本 | [报告](../reports/from-scratch-run-2026-11-27.md) |

更正：10 月 15 日的事件报告原写"u77585 起为修复后"，10 月 17 日更正为实际从最近保存的 u77500 恢复，见该报告末尾。

## 硬件事实

- Velocity：L40S 显卡，机器上有 4 张，但调度器只登记 3 张（[10 月 25 日](../reports/velocity-nfs-staging-2026-10-25.md)），10 月 25 日起只用分到的卡；其中 1 张长期被别人占用，所以同一时间只能跑一个 2 卡作业。[启动记录](../reports/full-actions-run-2026-11-29.md)
- 旧主线在 4 张 L40S 上约每秒 18,000～18,400 决策；大模型在 2 张上约 6,700（没开 MPS）。两者模型大小和卡数不同，不能直接比。[10 月数字引自](../reports/large-vs-old-1300M-2026-11-23.md) · [大模型](../reports/large-decision-trunk-plan-2026-11-18.md)
- 引擎很快（只占旧 MLP 采样的约 3%），慢的是模型推理和进程里串行的 Python 步骤；别的租户抢 CPU 会让显卡空等。[旧 MLP 测量](../reports/perf-learner-2026-09-24.md) · [CPU 隔离](../reports/compute-cpu-isolation-2026-09-24.md)
- 大模型在 RunPod 5090 上每个进程固定约占 4 GB 显存，8 个进程放不下；分到哪种 CPU 看运气，租到 EPYC 就换。[测速](../reports/runpod-5090-speed-2026-11-24.md)
- 内存里求和受主机内存搬运限制：8 进程加一遍 31 MiB 中位数约 48 毫秒。[作业 22946](../reports/large-decision-trunk-plan-2026-11-18.md)

## 和代码的关系

11 月 29 日排队的训练（与新配方同一套开关）打开的提速相关选项：

- 采样缓存：`--causal-sdpa --rollout-kv-cache --rollout-paged-cache --rollout-page-span --rollout-prefill-learner-cache`，`train/history_paged_cache.py`、`train/history_cache.py`。
- 合并推理：`--rollout-batched-attention --rollout-wide-projection --batch-snapshot-policies --batch-snapshot-encoder --rollout-compact-snapshot-kv`，`train/history_snapshot_batch.py`。
- 显卡内核和解码器缓存：`--rollout-triton-paged-attention --rollout-decoder-kv-cache`，`train/history_paged_attention_kernel.py`、`train/history_decoder.py`。
- 学习端：`--learner-batched-attention --learner-length-groups 2`。
- 进程布局：`--world-size 8 --spread-gpus --ddp-global-minibatch`，2 张 L40S；启动脚本开 MPS，失败会自动退回。
- 精度：环境变量 `NVIDIA_TF32_OVERRIDE=0`，保持 FP32。

没有打开：`--rollout-private-graphs`（三层读取结构下不支持）、`--rollout-triton-cache`（已由分页缓存取代）、`learner_chosen_response`。注意力的 math 反向修复是写死在 `train/history_attention.py` 的 `private_sdpa` 里，不是开关，不要去掉。

测速工具：`bench/history_arms.py`（同进程内切换开关比较）、`bench/history_stack.py`、`bench/training_revision.py`，用法在 [TRAINING.md](../TRAINING.md)。10 月的性能日志原文在 [PERF_TODO](../archive/PERF_TODO.md)，是历史记录。`scripts/benchmark-paged-attention.sh` 已删（[清理记录](../reports/code-cleanup-2026-11-29.md)）。

## 还没弄清的

- 11 月 29 日放开全部出法后，平均候选从 10.3 增到 24.8（随机出牌，不是训练分布），训练会慢多少没有测（[启动记录](../reports/full-actions-run-2026-11-29.md)）。
- 在主机内存里让每个进程只加 1/8 的一段梯度，估计省 1.3～1.5 秒，没测，等决定；与 11 月 23 日的决定放在一起看。
- 11 月 18 日那三项采样开关在完整训练里的单独收益，没有测过。
- 三层读取结构在显卡上的学习端，除一次性计时外没有细拆。
- 同步卡住的原因。
- 10 月旧主线长跑用的整组开关（报告里叫 fast-lg2）没有单独的测速报告，[当晚的实验报告](../reports/aux-heads-2026-10-02.md)只写了用了它。

## 怎样维护这一页

- 新的测速报告改变结论，就改「现在的结论」并加一行；只记关闭诊断开销、同机交替对照的完整训练收益为「已测」，其余写明是部件或 CPU。
- 带日期的报告是证据，不改写；提议新的提速前先看 11 月 23 日的决定和「不采用」的行。
