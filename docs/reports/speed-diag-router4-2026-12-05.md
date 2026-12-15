**中文** | [English](speed-diag-router4-2026-12-05.en.md)

# 四轮军师训练栈提速摸底、`u36000` 跨局历史对照与最终工程决策（2026-12-05）

时间均为多伦多时间（America/Toronto）。看不懂的词查 [GLOSSARY.md](../GLOSSARY.md)。

本报告记录 2026 年 12 月 5 日的两项实测（Modal 双 L40S 六组整步与部件精度测速、Mac 本地 `u36000` 跨局历史复式对照），以及经三方（Gemini、GPT、Claude）复核后由牌主拍板的**精度规则变更（放宽到 TF32）**与**提速工程执行清单**。本次未改动训练仓库代码，也未干预正在集群上运行的作业 23810（`router4-fresh-2026-12-05`）。

---

## 一、核心结论与牌主拍板（2026-12-05）

1. **精度规则变更（牌主已批准）：放宽“死守纯 FP32”规定，允许采用 TF32；BF16 / FP8 仍不做。**
   - 实测在两张 L40S、作业 23810 正式配方（`--private-obs-mode full`，4 轮军师 + Triton + IPC）下，打开 TF32 将整步更新时间从 **11.08 秒 [10.89, 11.21]** 降到 **9.64 秒 [9.59, 9.76]**，**提速 13.0%（1.15×）**，且 45 次更新无非有限值。
   - 落地要求：① 在训练代码中做成显式开关（例如 `--tf32`，默认关闭），并写入 checkpoint 的 `inference`/配置记录，不能仅靠环境变量悄悄生效；② **正在跑的作业 23810 本轮保持纯 FP32 不动**，确保四轮军师棋力对照干净；③ 正式启用前，先拿 23810 练出的成熟 `router4` 存档做 1 分钟 FP32 vs TF32 同牌选牌翻转率与梯度复核；④ 移到 Velocity 集群时核对实际启用的 CUDA/cuBLAS TF32 路径。
2. **明确保留与否决：**
   - **保留每卡 4 进程 + MPS + IPC**：每卡 2 进程（12.89 秒）慢 **16.3%**，每卡 1 进程纯 NCCL（15.66 秒）慢 **41.3%**，均明确否决。
   - **保留全候选 4 轮军师（不做 Top-K 粗筛）**：保护“神之一手”的棋力上限；等 `router4` 确认强于 11 月 30 日线后，仅在 Mac 上做离线公平评估（单练轻量粗排头 + 残局重打统计每千步丢分）。
   - **否决全栈 BF16/FP8、全 GPU 规则引擎、异步 IMPALA 重写、16 字节位图直传、`fused Adam` 与 `--window` 提速**（逐项依据见第 5 节）。
3. **作业 23810 继续跑，不停机：**
   - 在免费集群卡上先跑出 4 轮军师的真实棋力曲线与成熟存档；纯 FP32 提速项（旧存档解码 KV 缓存、`input_indexing` 提速、进程负载均衡）不改模型权重与数值，验证通过后可直接用于后续续段。
4. **下一代架构方向（需从头训练）：**
   - 历史流偏向**路线 A（本局完整原流 + 过往局压缩摘要）**，保留跨局通道同时减轻长序列负担；动工前先补长历史稳态拆解，并在成熟 `router4` 存档上完成“真实前史 vs 错配前史 vs 清空”三组检验。

---

## 二、Modal 双 L40S 实测账本

### 2.1 实验配置与源码标识

- **硬件**：Modal `L40S:2`（两张 NVIDIA L40S 48 GB），24 核 CPU，32 GB 内存；CUDA 12.8 / torch 2.11.0+cu128；每卡多进程组开启 MPS。
- **源码**：提交 `6a78bd8` 打包的 `gz-src-triton.tar.gz`（与作业 23810 一致，含 4 轮军师 Triton 内核与 `--learner-chosen-response`）。
- **配方**：与作业 23810 对齐——`--private-obs-mode full`、`--candidate-router-rounds 4 --candidate-router-width 256 --candidate-router-heads 8 --candidate-router-slots 8 --candidate-router-triton --learner-chosen-response`、`--critic-width 1024 --critic-layers 3`、`--ddp-global-minibatch`，每次更新均为 **65,536 个决策**、全局 **64 场/小批**。
- **口径**：从随机初始化跑 45 次更新（`prof_fp32` 跑 30 次），取后 35 次（`prof_fp32` 后 20 次）的**全局最慢进程**时间（`global_*_seconds`）中位数；方括号为 2,000 次自助重抽 95% 区间。

### 2.2 六组整步更新对照（已测）

| 组别 | 进程与批布局（双卡合计） | 采样（秒） | 学习（秒） | **整步更新（秒）** | 相对基线 | 平均前缀 | 单卡显存峰值 | 显卡忙 | 非有限 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_fp32` | 8 进程 × 128 桌，mb=8，MPS+IPC，FP32 | 4.83 [4.57, 4.92] | 6.45 [6.37, 6.70] | **11.08 [10.89, 11.21]** | 1.00× | 579.8 | 22.0 GiB | 84.0% | 0 |
| `tf32_lin` | 同上，`NVIDIA_TF32_OVERRIDE=1` | 4.32 [4.19, 4.41] | 5.59 [5.43, 5.74] | **9.64 [9.59, 9.76]** | **−13.0% (1.15×)** | 594.3 | 22.6 GiB | 83.5% | 0 |
| `tf32_all` | 同上 + Triton `ieee→tf32` & `fp_fusion` | 4.41 [4.11, 4.50] | 5.51 [5.38, 5.64] | **9.68 [9.58, 9.82]** | −12.7% (1.14×) | 600.5 | 22.6 GiB | 82.5% | 0 |
| `prof_fp32` | 同基线 + `--profile-collection --profile-learn`（30 次） | 4.67 [3.98, 5.09] | 6.70 [6.51, 7.33] | 11.53 [11.21, 11.77] | 诊断组 | 691.5 | 22.9 GiB | 81.6% | 0 |
| `ranks4_256` | 4 进程 × 256 桌，**mb=16**，MPS+IPC，FP32 | 5.69 [5.53, 5.83] | 7.35 [7.29, 7.44] | **12.89 [12.82, 13.12]** | **+16.3% (0.86×)** | 611.4 | 17.3 GiB | 80.3% | 0 |
| `ranks2_512` | 2 进程 × 512 桌，**mb=32**，纯 NCCL，无 MPS，FP32 | 7.21 [6.82, 7.31] | 8.72 [8.54, 8.80] | **15.66 [15.40, 15.95]** | **+41.3% (0.71×)** | 651.3 | 15.4 GiB | 76.9% | 0 |

注：`ranks4_256` 与 `ranks2_512` 跑在 Part 2 独立容器上（因 Part 1 末期本机 DNS 闪断触发 Modal 取消）；`tf32_lin` 与 `base_fp32` 跑在同一容器，用相邻更新实际经过时间复算同样约为 −13%（11.45 → 9.97 秒）。

### 2.3 `prof_fp32` 分阶段耗时拆分（后 20 次更新中位数，稳态 `mean_prefix ≈ 691`）

**采样段（各相中位数之和 4.532 秒）：**

| 阶段 | 秒 | 占采样比 | 备注 |
|---|---:|---:|---|
| `actor_and_sampling` | **2.643** | 58.3% | 学习者 **1.000 s**；旧存档 **1.683 s**（旧存档仅占 ~38% 决策，每手耗时是学习者的 ~2.4 倍） |
| `public_cache_or_collation` | **0.876** | 19.3% | 学习者 0.507 s；旧存档 0.402 s |
| `input_indexing` | **0.600** | 13.2% | 纯主机 Python/NumPy 分组、数组复制与旧存档槽准备（[history_rollout.py](../../train/history_rollout.py#L1274)） |
| `learner_prefill` | 0.142 | 3.1% | |
| 规则引擎（`env_pending` + `env_step` + `events_and_rounds`） | **0.118** | 2.6% | 仅占整次更新 **1.1%** |
| 其余（`buffer_and_counters`、`decision_upload/download`、`metadata`） | 0.153 | 3.4% | 上传 0.052 s + 下载 0.017 s |

**学习段（各相中位数之和 6.431 秒）：**

| 阶段 | 秒 | 占学习比 | 备注 |
|---|---:|---:|---|
| `backward` | **2.982** | 46.4% | |
| `forward` | **1.755** | 27.3% | |
| `gradient_reduce` | **1.015** | 15.8% | 占前反向之和（4.737 s）的 **21.4%**，与旧打分器在 RTX 6000 上的比例（20%）一致，推断主要来自 8 进程等最慢进程掉队 |
| `optimizer` | 0.270 | 4.2% | |
| `batch_and_upload` | 0.216 | 3.4% | |
| 其余（`norms_clip_and_stats`、`advantage_reduce`、`values_and_gae`、`minibatch_setup`） | 0.193 | 3.0% | |

### 2.4 部件精度天花板与短历史子模块拆解（单张 L40S，无 MPS）

**A. 4 轮军师独立部件精度对照**（真实 `u25792` 捕获的 `router_batches.pt`：3,722 决策、205,993 候选、8 小批，但军师权重为随机初始化）：

| 精度模式 | 前向 | 正反向 | 相对 FP32 | 显存峰值 | 最大 logit 差（随机权重） | 首选翻转率（随机权重） |
|---|---:|---:|---:|---:|---:|---:|
| `fp32_triton_ieee`（现行） | 13.99 ms | **44.20 ms** | 1.00× | 3,579 MiB | 0 | 0.00% |
| `tf32_lin_only`（`allow_tf32=True`，Triton 仍 `ieee`） | 9.29 ms | **32.09 ms** | **1.38× (−27.4%)** | 3,579 MiB | `4.52e-6` | 0.13% |
| `tf32_all`（连 Triton 也改 `tf32`） | 8.71 ms | **31.01 ms** | 1.43× (−29.8%) | 3,579 MiB | `4.53e-6` | 0.08% |
| `bf16_amp_triton_fp32tf32`（BF16 autocast，Triton FP32 `tf32`） | 7.78 ms | **24.89 ms** | 1.78× (−43.7%) | 2,819 MiB | `6.10e-5` | 2.36% |
| `bf16_amp_triton_bf16dot`（BF16 autocast + BF16 点积 / FP32 累加） | 7.85 ms | **24.76 ms** | **1.79× (−44.0%)** | 2,819 MiB | `5.80e-5` | 2.34% |

**B. 全模型短历史子模块拆解**（8 场小批，611 决策、12,706 候选，**`mean_prefix = 68.6`、`max_prefix = 163`**，远短于稳态 ~600）：
- 独立正反向（FP32）：`candidate_router` **34.34 ms**、`private_decoder` **17.75 ms**、`stream_encoder` **7.75 ms**、`critic_1024x3` **0.90 ms**。
- 全模型前反向全局开 `autocast(bfloat16)` 时，总耗时反而从 **56.75 ms 升至 60.47 ms**：`candidate_router` 前向从 10.27 降到 7.50 ms，但较窄的 `stream_encoder`（2.95 → 3.34 ms）和 `private_decoder`（8.09 → 9.54 ms，且 `SDPBackend.MATH` 仍在 FP32 算）变慢。

---

## 三、Mac 本地 `u36000` 跨局历史对照（已测）

测试对象：11 月 30 日主线终版 `u36000.slim.pt`（`obs_mode=card_counter_tribute`，对 DanLM +0.200 级），完整出法 `gd.ActionConfig.full()`，贪心出牌，Mac MPS 显卡。

1. **逐手敏感度（32 场完整比赛，7,371 次实际第 2 局及以后决策，代码 0-based `round_index >= 1`）：**
   - `FULL` vs 清空前几局（`ROUND`，保留本局公开流与真实局号）：首选翻转 **3.11%**（第 2 局 1.45%、第 3～4 局 1.99%、第 5 局起 **3.70%**），平均 TV **2.88%**，95 分位 **11.83%**。
   - `FULL` vs 拼接别场前几局（`SWAPPED`）：首选翻转 **2.82%**，平均 TV **2.48%**，95 分位 **10.80%**。
2. **复式完整比赛自对打（256 对 / 512 场、共 6,130 局，其中 5,618 局为第 2 局及以后）：**
   - 自检：首局（`round_index == 0`）256 对逐局净级差均值 `0.0`、最大绝对值 `0.0`。
   - `FULL` 整场胜率：**53.1% [49.0%, 56.6%]**。
   - 全场每局净级差：**+0.034 [−0.017, +0.082]**；第 2 局起每局净级差：**+0.037 [−0.019, +0.089]**。

结论：方向偏正（与 11 月 27 日加宽版的 +0.021 [−0.014, +0.057] / +0.048 [+0.014, +0.084] 一致），但 95% 区间跨零，尚未证明跨局历史在自博弈中必然多赢，但足以支持不永久删掉跨局通道。

---

## 四、局限与待补验证（明确标注，不外推）

1. **稳态长历史（`prefix ≈ 600`）子模块拆解在 Part 2 报错未完成**：脚本调用了不存在的 `SequenceRolloutBuffer.clear_completed()`（`steady_breakdown rc=1`），故稳态下 `private_decoder` 与 `candidate_router` 的精确占比仍待补测。补测时应先修掉清空逻辑（使用缓冲的真实 API 或直接跑若干轮取长前缀小批），覆盖多批真实长度与候选数。
2. **TF32 数值差异未在成熟 `router4` 存档上测过**：部件测速中的 `4.52e-6` 与 `0.13%` 翻转率来自随机初始化的军师（末层权重初始化乘 0.01）。正式启用 TF32 前，需用作业 23810 产出的真实训练存档补测 FP32 vs TF32 同牌首选翻转（尤其多候选/配子/拆炸局面）及单步梯度差。
3. **`u36000` 跨局测试范围有限**：测的是上一代带遮挡的融合打分器模型，不是当前不遮挡的 `router4`；`SWAPPED` 探针直接拼接另一场前史，未严格匹配前史长度与局号；结果文件仅保存汇总未留逐手分歧记录。

---

## 五、最终工程决策与执行清单（供云端与本地实施）

### 确定执行（按优先级）

1. **P1 — 显式 `--tf32` 开关（记入存档、默认关、不动 23810）**
   - 在 `HistoryPPOConfig`、`build_parser`、`RESUME_OVERRIDES`（记录变更）与 `train/history_transfers.py`（`runtime_settings`）中增加显式 TF32 开关（例如 `--tf32`，默认 `False`），明确控制 `torch.backends.cuda.matmul.allow_tf32` / `cudnn.allow_tf32` / `torch.set_float32_matmul_precision`，并与 `NVIDIA_TF32_OVERRIDE` 冲突时 fail-closed 或明确记录实际生效值；写入 checkpoint `manifest` 与 `config`，并补齐 CPU/CUDA 单测。
   - **不改 Triton 内核里的 `input_precision="ieee"`**（实测无额外整步收益）。
   - 等 23810 产出真实存档后，运行 1 分钟 FP32 vs TF32 选牌翻转与梯度核对脚本，通过后再用于下一轮正式训练。
2. **P2 — 旧存档单独开解码器 KV 缓存（纯 FP32，不改抽样分布，可续训）**
   - 现状：[history_rollout.py](../../train/history_rollout.py#L1021) 仅对 `LEARNER` 启用 `decoder_kv_cache`，导致旧存档在 [history_snapshot_batch.py](../../train/history_snapshot_batch.py#L769-L786) 每步对全历史重算 3 层解码器 `kv_proj + k_norm`。
   - 改动：让旧存档分页池（`kv_pool`）在开启 `--rollout-decoder-kv-cache`（或独立 opt-in 开关）时也缓存解码器 K/V，或按增量追加只投影新增公共 token；保持 FP32 数值等价（补齐 CUDA/CPU 逐位/误差门禁测试），**不与“整排轮换”绑定**。
3. **P3 — 优化采样端 `input_indexing`（纯 FP32，零数值变化，可续训）**
   - 现状：`prof_fp32` 实测 `input_indexing`（[history_rollout.py](../../train/history_rollout.py#L1274) `_plan` 及 [history_snapshot_batch.py](../../train/history_snapshot_batch.py) `merged_layout` / `decoder_extra_arrays`）每次更新消耗 **0.600 秒**。
   - 改动：对 `_plan`、`ragged_index`、`merged_layout`、`decoder_extra_arrays` 做逐行耗时剖析，通过向量化 / 预分配缓冲 / 减少 Python 字典与重复拷贝压缩至最低，保持与原路径完全逐位一致并通过全部单测。
4. **P4 — 8 进程小批次负载均衡排查（压掉 `gradient_reduce` 1.015 秒里的掉队等待）**
   - 先用现有多进程日志统计各 rank 每次小批的候选总数、历史长度与前反向耗时方差，确认掉队根因；再设计不改变全局 64 场样本分布的轻量均衡方案（如各 rank 按相似工作量排序配对小批，而非随机把多场大牌撞在同一进程同一小批）。
5. **P5 — 补跑长历史稳态（`prefix ≈ 600`）子模块拆解 → 再定是否写 `PrivateCrossDecoder` 融合 Triton 内核**
   - 修复 `bench` 脚本并实测稳态长历史各子模块精确占比；若 `PrivateCrossDecoder` 稳态占比足够大，再立项编写带严格前反向梯度核对的 Triton 内核。
6. **P6 — 下一代架构（需从头练）：历史流路线 A（本局完整原流 + 过往局压缩摘要）**
   - 待 23810 产出强存档后，补做“真实前史 vs 错配前史 vs 清空”三组对照，再定摘要维度与接入方案。

### 暂缓（不进主线）

- 候选动态粗排 / Top-K 精排（护住“神之一手”；仅留作强 `router4` 存档后的 Mac 离线公平研究）。
- 历史流路线 B（纯本局流，仅作路线 A 对照）。
- 军师 Triton 内核 Split-C / 逐元素融合（收益较小，排在 P2～P5 之后）。
- 旧存档整排轮换 Cohort（会改变同桌组合相关性，暂不做）。
- 渐进/不对称循环深度（仅适用于共享权重 Loop 分支）。

### 明确否决

- 每卡减少进程数（4→2→1 实测慢 16%～41%）。
- 全栈 BF16 混合精度训练及 FP8。
- 全 GPU 规则引擎（C++ 规则引擎仅占整步 1%）。
- 异步采样-学习解耦（IMPALA / V-trace 重写）。
- 16 字节位图直传显存 + GPU 现场展开。
- `fused Adam` 优化器微调。
- `--window` 截断历史当提速开关（与 3 层解码器及 `next` 辅助头不兼容且更慢）。

---

## 六、本地产物指针

- Modal 脚本与完整原始日志（6 组 `metrics.jsonl`、`gpu.csv`、`summary.txt`、`precision_breakdown.json`）：`.work/speed-diag-2026-12-05/`
- Mac `u36000` 跨局历史对照脚本与汇总：`.work/speed-diag-2026-12-05/u36000_history_ablation.py`、`.work/speed-diag-2026-12-05/u36000_history_ablation.json`
