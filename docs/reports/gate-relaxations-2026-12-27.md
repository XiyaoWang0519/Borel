# 数值门槛、显卡限制和整块编译变更台账

适用基点 `80a4470e36e609fa2aac742b7bf3b36760481241`。本次只在 Linux CPU 上核对代码、模拟续训和计算图。没有提交训练、访问集群或使用真实存档。引擎摘要仍是 `2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6`。所有训练开关默认值、旧存档缺省值、完整合法出法集 `full_face_multisets_v2` 和[自我对弈边界](../DESIGN.md)保持原样。测速程序的默认误差门槛按下表调整。

**使用建议**　可以在获准的设备上试验快速预设加整块编译。先看实际启用的精度、重编译、显存和同步，再看同起点整次更新每秒决策数。CPU 通过不保证 CUDA 编译、图回放、跨卡同步或提速。校验精度时区分三个问题：软件能否启动、同一批牌的输出和梯度是否接近、长期自我对弈结果是否一致。

**续训参数补记**　[启动器](../../scripts/velocity/borel2_run.py)支持在两种 TF32 预设下配合编译显式指定 `--snapshot-probability 0.25` 或 `--gae-lambda 0.90`，也可用 `--set` 指定同名下划线字段。未指定时沿用存档，实际变化由训练器在续训更新点写入 `config_changes`。新训练默认值仍为 `snapshot_probability=0.5`、`gae_lambda=0.95`、`compile_learner=False`。

**显存补记**　以 `25a7a97` 为基点，采样图、梯度裁剪和 Adam 在同一训练进程内[共用捕获流和临时显存池](../../train/README.md#borel-2-cuda-graph-memory)。跨图使用的结果都写到池外。学习阶段的编译和前反向图独立管理。保留原来的计算形状、逐位校验和回退条件。[混合回放测试](../../tests/test_history_graph_pool.py)需要 CUDA 才能比较显存；本机只核对了 CPU 路径和模拟捕获，尚未测量快速预设的显存或速度变化。

## 门槛总表

文件均相对仓库根目录。行号指本次变更后的入口，方法名用于后续追查。旧版可用 `git show 80a4470:<路径>` 核对。

| 编号 | 文件与入口 | 原条件 | 现条件 | 状态 |
|---|---|---|---|---|
| G1 | [bench/learner_fusion_bench.py](../../bench/learner_fusion_bench.py) 108 `parity`、140 `thresholds`、158 `parity_checks`、`main` | 所有精度共用最大差 5e-5、余弦 > 0.9999、零翻转 | 分精度检查五项，见下表，显式参数优先 | 已松绑 |
| G2a | [bench/borel2_wall.py](../../bench/borel2_wall.py) 70 `measure`、235 `compare`、`main` | 只收 IEEE | 传 `--allow-tf32` 可收同一精度的 TF32 记录 | 已松绑 |
| G2b | [bench/borel2_trajectory.py](../../bench/borel2_trajectory.py) 82 `record`、148 `_read`、164 `compare`、`_install`、`main` | 只录 IEEE，比较要求精度记录一致 | 录制和比较各自显式放行 TF32，保留确定性与逐位核对 | 已松绑 |
| G3a | [train/history_summary_pages.py](../../train/history_summary_pages.py) 69 `require_page_stack` | 通过 G3c 后还限 L40S | 只查 G3c，保留新形状的逐位核验 | 已松绑 |
| G3b | [train/history_candidate_ffn.py](../../train/history_candidate_ffn.py) 136 `enable_hidden_forward`、147 `enable_hidden_grad` | 前向额外限 L40S，反向用 G3c | 都用 G3c | 已松绑 |
| G3c | [train/history_candidate_gate.py](../../train/history_candidate_gate.py) 87 `require_gate_stack` | 只准 L40S/L4 和指定的两个软件版本 | NVIDIA CUDA、SM89+、可导入 Triton | 已松绑 |
| G3d | [train/history_small_attention.py](../../train/history_small_attention.py) 147 `enable_small_attention` | 独立重复旧 G3c | 复用新 G3c，仍限 IEEE | 已松绑 |
| G3e | [scripts/velocity/borel2.sh](../../scripts/velocity/borel2.sh) 81 `probe_device` | 正式硬件、软件和共享卡可见计算单元检查 | 不变，无环境变量绕过 | 保留原锁 |
| G4a | [train/config/validation.py](../../train/config/validation.py) 22 `validate_updates` | 整块编译拒绝 BF16 | 允许两代模型编译 BF16 投影 | 已松绑 |
| G4b | 同上 `validate_updates` | 融合归一化拒绝 BF16，融合或编译拒绝 FP8、固定学习图 | 不变 | 保留原锁 |
| G4c | [scripts/velocity/borel2_run.py](../../scripts/velocity/borel2_run.py) 106 `fast_tf32_switches`、277 `main`，以及 [borel2.sh](../../scripts/velocity/borel2.sh) 149 参数分发 | Python 仍启用三个编译时绕过的小内核，外层脚本拒绝编译开关 | 透传启停选项，编译时显式关闭三个小内核 | 已松绑 |
| G4d | [train/config/validation.py](../../train/config/validation.py) `_check_training_kernels` | `learner_head_grad`、`learner_head_stats` 与 TF32 互斥 | 两者均可与 TF32 合用 | 已松绑 |
| G4e | 同上 83 `_check_training_kernels` | `learner_small_attention` 与 TF32 互斥 | 不变 | 保留原锁 |
| G4f | 同上 257 `_check_batches_and_ppo` | 跨批平衡要求候选预算为正，且一次容得下整批场次 | 不变，四场方案用自适应切分 | 保留原锁 |
| G4g | 同上 `check_run`、`_check_training_kernels` | 额外价值更新不共享 Adam，重叠求和要求四轮、宽 384、关闭固定学习图 | 不变 | 保留原锁 |
| G4h | [learner_fusion.py](../../train/common/learner_fusion.py) `_compiled` | 按 Inductor 默认值分析合并访存 | 仅 PyTorch 2.11 的 CUDA 学习图关闭该分析 | 兼容修复 |
| G4i | [precision.py](../../train/common/precision.py) `_Projection.forward` | 原地加偏置 | 编译时返回独立的加法结果 | BF16 梯度修复 |

## G1　同一批完整合法出法的数值检查

原判定如下。旧 `--max-diff-tol` 默认 `5e-5`。

```python
if not (result["max_abs_diff"] <= args.max_diff_tol and result["grad_cosine"] > .9999
        and result["argmax_flips"] == 0):
    raise SystemExit("parity check failed")
```

新判定为 `parity_passed=all(checks.values())`。每行均须通过。前四个命令行选项缺省为 `None`，只为未指定的值选择下表门槛。

| 数值与选项 | IEEE FP32 | TF32 |
|---|---:|---:|
| 策略对数概率和价值的最大绝对差 `--max-diff-tol` | ≤ 5e-4 | ≤ 0.02 |
| 梯度方向余弦 `--min-grad-cosine` | ≥ 0.9999 | ≥ 0.999 |
| 每个决策两组概率差的绝对值之和减半，再取平均 `--max-tv-mean` | ≤ 1e-4 | ≤ 1e-3 |
| 梯度差的长度除以基线长度，分母至少 1e-12，`--max-grad-rel-l2` | ≤ 1e-3 | ≤ 0.01 |
| 第一选择翻转 | `argmax_flips <= 0` | `non_tie_argmax_flips <= 0` |

始终按原始候选边界分行。参考侧前两名对数概率之差等于原始分数差，达到 `--tie-margin`（默认 0.05）计入 `non_tie_count`。只有一个出法时没有第二名。两种翻转数均输出。另报 `policy_p99`（只含策略对数概率绝对差的第 99 百分位）、`grad_rel_l2`、`thresholds`、`checks` 和总判定。梯度放大但方向不变时，余弦可能仍接近 1，故同时查相对长度。

任务附带的 R2 摘要记录了 TF32 整块编译梯度余弦 0.99999941、平均概率距离 8.36e-5、128 行中零翻转、局部计时比 7.03 倍，另一次独立 Triton 归一化最大差 0.00423。基点未附这两次的原始 JSON、重复区间及完整新指标，无法据此追认通过或推算整步速度。既有[工程方案](borel2-engineering-speed-2026-12-20.md)给出整步比较背景。

**回归信号**　若 `non_tie_count` 为零，TF32 翻转检查没有覆盖分差大的选择。继续看全部翻转、概率距离和梯度；任一门槛失败都先打印 JSON 再非零退出。[测试](../../tests/test_learner_fusion_compile.py)用一对接近的出法、恰在边界的一对和强制出法核对，另测显式覆盖与失败输出。原有 CPU、CUDA 单元测试精度未放宽。

**回退 G1**　在本次提交的干净副本执行 `git diff -U0 4874058^ 4874058 | git apply --index -R --unidiff-zero`，恢复旧程序并移除两项新增测试。仅传旧最大差不能恢复旧余弦不等式和全部判定。

## G2　测速和轨迹分开

**G2a**　原条件含 `not cfg["tf32"]` 和 `row["float32_precision"] == "ieee"`。现用 `allow_tf32 or not cfg["tf32"]`，要求每个进程每一行（包括预热）满足 `row["float32_precision"] == precision`，有精度记录的清单也须吻合。成对合并前检查 `base.stats["precision"] == opt.stats["precision"] == layout["precision"]`。单段和汇总都写 `precision`。缺进程、计时带分析器、轨迹审计目录仍拒绝。检查 [test_tf32_opt_in_and_no_mixed_pool](../../tests/test_borel2_wall.py)，尤其注意同一对混算、跨起点混算和非主进程精度漂移。回退用 `python -m bench.borel2_wall --single DIR`，去掉 `--allow-tf32` 即恢复默认限制。

**G2b**　原录制要求 `not trainer.config.tf32 and torch.are_deterministic_algorithms_enabled()`。现在单独检查 `allow_tf32 or not trainer.config.tf32`，确定性算法仍必需。每次更新的实报精度必须与配置一致。所有进程的记录和比较结果写 `precision`，旧的无标记行只能作 IEEE 解释。启动各进程时传递录制许可。比较仍检查同起点、同精度、逐次指标、状态和完整存档，微小差异也会列出且返回失败。没有另设猜测性的 TF32 轨迹容差。不要把这段带额外同步的时间拿来测速。若出现精度不符，先核对环境变量与训练配置，参见[使用方法](../../bench/README.md#deterministic-borel-2-validation)。[test_tf32_diagnostic_keeps_exact_mismatch_detection](../../tests/test_borel2_trajectory.py)模拟精度标签并篡改一个指标。回退用 `record` 和 `compare` 都去掉 `--allow-tf32`，以 IEEE 配置重新录制。

## G3　显卡和软件版本

G3c 旧条件如下，G3d 原来独立写了一遍。

```python
if (device.type != "cuda" or triton is None or triton.__version__ != "3.6.0"
        or torch.__version__ != "2.11.0+cu128"
        or torch.cuda.get_device_name(device) not in ("NVIDIA L40S", "NVIDIA L4")):
```

G3a、G3b 前向另有 `if torch.cuda.get_device_name(device) != "NVIDIA L40S":`。删除这一层后，四处均由 `require_gate_stack(device, option)` 执行下列拒绝检查。SM89 表示 CUDA 计算能力 8.9，和一张卡有多少个计算单元是两回事。

```python
if (device.type != "cuda" or torch.version.hip is not None or triton is None
        or torch.cuda.get_device_capability(device) < (8, 9)):
    raise ValueError(f"{option} requires NVIDIA CUDA SM89+ and Triton")
```

四份实现都按行、页、注意力头或矩阵分块编号启动。源码中没有固定 142 个计算单元、显式申请只适合 L40S 的大块共享内存或绑定 PyTorch 2.11 私有 C++ 接口。FFN 用到 ATen 的 `leaky_relu_backward` 算子和 Triton 的 TF32 转换指令。实际占用的共享内存和寄存器由编译器决定，本机没有测出占用量，也未验证所有新版算子接口和舍入顺序。

| 编号 | 核对依据和异常信号 | 验证与一行回退 |
|---|---|---|
| G3a | `_gather` 和 `_store` 按 64 个位置一页读写。保留 1,440 行边界、地址范围和 `PageRun.check` 首次逐位比较。若 `summary_page_rejected` 增多，检查新形状是否频繁退回普通路径。 | [test_summary_pages_config_and_stack、test_summary_pages_padding_frontiers](../../tests/test_history_summary_pages.py)。去掉预设后用 `--resume-set rollout_summary_pages=false`。 |
| G3b | 前向按 128×64、反向按 64×64 分块，保留 8,192–32,768 行、宽 384、斜率 0.01、16 字节对齐和钩子检查。若只在特定行数出现梯度差，先查矩阵累加顺序。 | [test_projection_requires_sm89、test_hidden_switch_and_stack](../../tests/test_history_candidate_ffn.py)。用 `--resume-set learner_hidden_forward=false --resume-set learner_hidden_grad=false`。 |
| G3c | `_Gate` 对连续数组每块处理 1,024 个元素，前向显式融合乘加，反向复用端点差。共享检查还覆盖 [候选分块报告](../../train/history_candidate_report.py)和[采样融合残差](../../train/history_grouped_graph.py)。观察门权重梯度、长出法列表差异和编译错误。 | [test_gate_runtime_setting_and_stack](../../tests/test_history_candidate_gate.py)、[test_candidate_split_stack_pin](../../tests/test_history_tf32.py)。用 `--resume-set learner_candidate_gate=false --resume-set candidate_split_report=false --resume-set rollout_fused_residual=false`。 |
| G3d | `_apply` 和 `_pair` 每个决策、每个头一个程序。保留 128–512 个决策、形状和步幅限制。换库后检查四个输入梯度及第一选择。 | [test_option_is_runtime_only_and_requires_verified_cuda](../../tests/test_history_small_attention.py) 和上面的版本模拟测试。用 `--resume-set learner_small_attention=false`。 |

以上回退参数用于普通训练器。预设会重新选择开关，停用整套实验可按 G4c 回退。模拟测试让 PyTorch 2.14.1、Triton 3.8.0 和计算能力 8.9、9.0 通过，拒绝 7.5、8.6 和缺 Triton。旧的特定设备逐位测试继续保留各自的参考环境。

**G3e**　正式作业仍检查 `torch.__version__ != "2.11.0+cu128" or triton.__version__ != "3.6.0"`、L40S、至少 44,000 MiB、设备数量和矩阵乘结果。共享卡预设仍拒绝 `device.multi_processor_count != 142`，以便识别共享进程受限。未加入 `BOREL2_ALLOW_NONSTANDARD_STACK`。本机预检不需要绕过正式检查。

## G4　编译、训练开关和分批

### G4a、G4b　编译时保留 BF16 投影

旧条件为 `if (cfg.compile_learner or cfg.fused_layer_norm) and (cfg.amp_bf16 or cfg.fp8_ffn):`。现在分开检查。

```python
if cfg.fused_layer_norm and (cfg.amp_bf16 or cfg.fp8_ffn):
    raise ValueError("fused_layer_norm requires FP32 or TF32")
if cfg.compile_learner and cfg.fp8_ffn:
    raise ValueError("compile_learner does not support fp8_ffn")
```

[路由投影](../../train/history_candidate_router.py) 113 `_module_layer` 旧代码是 `linear = F.linear if torch.compiler.is_compiling() else precision.linear`。合并键和值时会绕过 BF16。现用 `return precision.linear(x, weight, bias, mode=getattr(module, "_learner_precision", None))`。[accelerated](../../train/common/learner_fusion.py) 在捕获前临时给每轮候选和已准备的线性层绑定精度，退出后恢复。[linear、_forward](../../train/common/precision.py) 没有显式模式时仍读当前作用域。大投影只把乘法输入转成 BF16，输出、参数和梯度保留 FP32。

**如何复核**　用 PyTorch 2.16.0+cpu、单线程、种子 5，调用 [models(version, False)、batch(2, 3, "cpu")、step、gradients](../../bench/learner_fusion_bench.py)，先 `precision.prepare`，再在相同 `precision.scope(Precision(amp_bf16=True))` 下比较普通执行和 `accelerated(pair, fused_layer_norm=False, compile_learner=True)`。旧路径直接调用计算模块以隔离配置拒绝。Borel 2 原先前向最大差约 1.12e-5、梯度最大差约 0.0024，修复后两项均为 0。只检查这一批，没有抽样区间。零断图本身不能排除精度被跳过。

[test_compiled_bf16_projections](../../tests/test_learner_fusion_compile.py) 两代都用至少 192 维的真实投影，检查输出区别于普通单精度、和未编译 BF16 对齐、图数与退出后恢复。若出现断图、类型错误或梯度偏差，回退 G4a 用 `--resume-set compile_learner=false`。融合归一化的 BF16 路径、FP8 缩放及失败回退、固定地址学习图与编译组合未验证，继续拒绝。

### G4c、G4g　快速预设与整块编译

原来 `controls = l40s_switches(base, gpus, ranks)` 会同时开启三个小内核，Python 入口随后才覆盖编译标记。外层脚本没有匹配编译选项，会落到 `*) gz_die "unexpected Borel 2 option $1" ;;`。现在增加 `--compile-learner|--no-compile-learner) options+=("$1"); shift ;;`，Python 预设增加下列处理。

```python
if compile_learner is None:
    compile_learner = config.compile_learner
if compile_learner:
    controls.update(learner_candidate_gate=False, learner_hidden_grad=False,
                    learner_hidden_forward=False)
```

[router_core](../../train/actor/scoring.py) 编译完整出法打分。基点的 `_module_layer`、`_round_forward` 和[点数编码](../../train/history_rank_encoder.py) 已经在编译时绕过 `_CandidateFFN`、`_Gate`、`_ParallelNorm`、`_QK` 和 `_Value`。这些自定义反向实现中有地址对齐、张量尺寸分支或直接启动 Triton 的操作。此次让预设记录与实际路径一致，未观察到它们必然断图。普通快速预设仍开前三个选项。

| 预设中逐项追查的开关 | 编译时处理 |
|---|---|
| `rollout_grouped_graph`、`rollout_rank_graph`、`rollout_append_graph`、`rollout_decoder_graph`、`rollout_summary_graph`、`rollout_short_graph` | 六项保留。采样不在学习编译作用域内。 |
| `rollout_host_bytes`、`rollout_adaptive_trim`、`rollout_compact_context`、`rollout_fused_readout`、`rollout_reserve_slots`、`rollout_router_columns`、`rollout_summary_pages` | 保留。分别涉及上传、缓存、读出、快照布局和每局摘要。 |
| `candidate_tiled_feedback`、`candidate_split_report`、`learner_candidate_partials`、`learner_grid_init_partials`、`learner_review_partials`、`grid_review_shared` | 保留。[注册算子](../../train/common/compiled_attention.py) `guanzero::router`、`guanzero::grid` 及其反向接收参数。形状和空间预算仍控制实际分派，BF16 下分块报告退回普通实现。`guanzero::tiled` 仍由原来的注意力选项选择。 |
| `learner_prefetch`、`learner_reuse_labels`、`checkpoint_copy`、`checkpoint_overlap` | 保留。数据准备和存档均在编译块外。 |
| `learner_adam_graph`、`learner_clip_graph`、`microbatch_adaptive` | 保留。联合更新后额外的价值更新走 `_critic_step`，不用共享 Adam。 |
| `ddp_overlap_router`、`ddp_fused_local_sum`、`ddp_shared_snapshots` | 多进程保留重叠求和。同卡多进程再开后两项，关 `ddp_shared_router`。`ddp_shared_adam` 默认关，额外价值更新时禁止。 |

[RouterGradientOverlap.watch](../../train/history_router_reduce.py) 在最后一次反向前为原始参数注册累加完成钩子。同一流上所有早期参数到齐才启动，缺项或异流延迟到 `average`。传输等事件，主线程在裁剪前等待工作线程和剩余求和。[test_compiled_router_publishes_complete_gradients](../../tests/test_history_router_reduce.py) 使用完整宽度、真实 Dynamo、真实钩子和线程，模拟 CUDA 流和单进程通信。检查只提前发布一次、每个梯度与普通执行吻合。未实测跨卡 NCCL。后续观察 `router_reductions` 的延迟次数、各进程参数一致性、显存及重编译次数。

[test_fast_compile_four_match_preflight](../../tests/test_borel2_run.py) 先用 `tf32_switches` 构造原预设的四场配置，写入带校验摘要的模拟存档和相邻清单。存档含校验所需结构和占位模型，不可训练。另以独立 Python 进程对 `--gpus 1 --ranks 1` 和 `--gpus 2 --ranks 8` 分别运行以下本地预检。两次均从模拟第 42 次更新读取，保留每批八场、每次最多四场，关闭跨批平衡，策略学一遍，价值学两遍，无训练输出目录。

```sh
"$PY" -m scripts.velocity.borel2_run --seed 627 --updates 82 --gpus "$G" --ranks "$R" \
  --preset l40s-tf32-fast --compile-learner --resume-four-matches --actor-epochs 1 --critic-epochs 2 \
  --resume "$CKPT" --checkpoint-sha256 "$SHA" --allow-source-change --output "$OUT" --check-only
```

**回退 G4c**　同一快速预设改传 `--no-compile-learner`，恢复三个普通执行小内核。若需完整还原实验前配置，从原始存档按原来 `--preset l40s-tf32 --resume-four-matches` 做预检，不沿用实验后的学习遍数。

### G4d、G4e　归一化和短注意力

实际实现是 [train/history_parallel_norm.py](../../train/history_parallel_norm.py) 的 `_head_forward` 与 `_input_grad`。删除 `if (c.learner_head_grad or c.learner_head_stats) and c.tf32:`。两者都只用 FP32 逐元素计算和归约，不调用 TF32 矩阵乘。保留设备、宽度、行数和对齐条件。关注均值、逆标准差或输入梯度差异。[test_opt_in_is_runtime_only、test_head_norm_tf32_matches_native](../../tests/test_history_parallel_norm.py) 分别检查配置和 CUDA 数值，后者本机跳过。回退 G4d 用 `--resume-set learner_head_grad=false --resume-set learner_head_stats=false`。

仍保留 `if c.learner_small_attention and c.tf32:`。短注意力直接以固定顺序 FP32 乘加替换了允许 TF32 的矩阵乘，基线的乘法输入可能已经舍入。未取得同一批输入的前向、反向和优化器对照，无法确认这种混用符合预期。

### G4f　跨批平衡和四场切分

保留 `c.balance_candidates and (c.microbatch_candidates <= 0 or 0 < c.microbatch_matches < c.minibatch_matches)` 的拒绝条件。[balance_full_batches](../../train/common/buffer.py) 按整批总量在批次间交换整场，改变哪些场一起更新。即使八场总量更接近，也不能保证每四场受益。[HistoryLearner._chunks](../../train/history_learner.py) 先按场次和候选预算切分，`microbatch_adaptive=True` 再按决策拆超大单场，保留每次决策全部合法出法和辅助项分母。未发现越界依据，也没有证明跨批交换在这种布局下有益或保持相同更新组合。沿用四场切分时关跨批平衡。[分批回归](../../tests/test_history_microbatch.py)覆盖拒绝、整场交换和自适应分批梯度。

### G4h　PyTorch 2.11 动态长度的 Triton 分块

**故障证据**　以 `3e241e06` 为修复基点。作业 27863 使用两张 L40S、PyTorch 2.11.0+cu128 和 Triton 3.6.0。逐份检查本机未入库的 `.work/velocity-compile-bench-20261227/download/results/{Compile,Fast+Compile}/rank*.err`。Compile 的 2、4、7 号进程和 Fast+Compile 的 2、4 号进程都在 [decode_round_states](../../train/history_round_summary.py) 第 488 行调用 `HistoryActor.encode_stream` 时失败。其余 11 份仅有启动信息。五份调用栈均从 `simd.py:1837` 的 `analyze_memory_coalescing` 到 `tiling_utils.py:271` 的 `get_pw_red_splits`，没有记录触发时的实际输入尺寸。

**本机复现**　PyTorch 2.11.0+cpu 配 Triton 3.6.0，给 CPU 张量选择 Inductor 的 Triton 调度器，在生成设备代码前截停。用真实的四层、宽 128 因果编码器，给 6 段各 163 个事件加起始标记。归一化按宽度归约，随后逐位置计算逆标准差。调度器把位置数展开成 `E*L + E`，逐位置节点保留 `E*(L+1)`。2.11 用表达式结构判断相等，误把归约后的节点当成还含通道维的节点，断言把 984 与 125952 比较。本机记录两种表达式的估值都是 984，`statically_known_equals` 返回真。去掉显式动态标记并恢复默认形状推断也复现。本机安装的 2.14.1、2.16.0 源码已在这里使用 `statically_known_equals`。

**处理**　两个预设共用的 `torch.compile` 仅在 CUDA 且版本为 2.11.x 时传入 `options={"triton.coalesce_tiling_analysis": False}`。2.11 的 `compile_fx` 会将选项也应用于延迟编译的反向图。这样所有学习块都跳过这项可选分析，继续使用 Inductor 的融合和常规分块。`prefer_nd_tiling` 的判断晚于断言。保留 `fullgraph=True`、`dynamic=True`、动态标记、模型计算和默认关闭的编译开关。

**其他入口**　另用本机临时探针（未入库）检查两代模型的 8 个类、10 个不同方法。取 [models(version, True)](../../bench/learner_fusion_bench.py)，将 3 步牌例的公开事件重复成两局，依次用 2 场 64 行 34 个事件、3 场 128 行 326 个事件、4 场 256 行 652 个事件。对前反向 FX 图用 `cpu_backend="triton"` 调度，记录融合组和旧分析触发的断言，在发射内核前停止，用 FX 图继续计算。首次复制整个解码图模块时探针遇到 CPU 和 meta 设备不匹配，改为只复制 FX 图后从解码器继续检查。

- Borel 2 的单层小编码器没有复现，四层原宽度编码器复现。其余六个方法 `RankFieldPrivateEncoder.forward`、`RoundSummarizer.forward`、`PrivateCrossDecoder.forward`、`BeliefGrid.forward`、`router_core` 和 `HistoryCritic.forward` 在所测小模型调度中未触发。
- Borel 3 的 `PublicHistory.public_stack`、`summary_stack` 和 `Borel3Actor._score` 均复现，位置数分别包含加 1、5 和 64。关闭分析后，调度器仍生成多节点融合组。三批共零断图，打分图重编译一次。最长合法列表有 921 个出法，64 行时每块上限 1024，128 行时降到 512，需从一块改成两块。旧分析记录断言后继续调度时也有这次重编译。该探针不执行 GPU 内核。

**复核**　[两个回归](../../tests/test_learner_fusion_compile.py)分别检查 2.11 的实际融合调度和 Borel 2 七个学习图的前向、反向及复用。后者用合成的两局公开历史，保留原宽度的公开编码器，其余块缩小。常规 CPU 路径用 `aot_eager`，只有 2.11 调度专项经过 Triton。用种子 7 单线程另跑长历史回归，对每批普通执行和编译执行的 `step`、`gradients` 分别取最大绝对差。三批均为 7 张图，零断图、零重编译。下表是固定输入的差值，无抽样区间，未达到逐位一致。没有重新运行显卡作业，不能据此确认 L40S 数值、内核数量或吞吐。

| CPU 环境 | 输出最大差（34、326、652 事件） | 梯度最大差（同序） |
|---|---|---|
| 2.11.0 | 0、4.77e-7、4.77e-7 | 1.49e-8、2.24e-8、1.68e-8 |
| 2.16.0 | 0、2.38e-7、4.77e-7 | 1.49e-8、2.24e-8、3.73e-8 |

以下命令在两个 Python 环境各执行一次。2.11 的包若装在独立目录，需将 PyTorch 和 Triton 所在目录放在 `PYTHONPATH` 最前面。

```bash
export PYTHONPATH=python:oracle:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" -m pytest -n 4 --dist=load --maxschedchunk=1 -v tests/test_learner_fusion_compile.py tests/test_borel2_run.py tests/test_history_config.py tests/test_history_router_reduce.py
```

**回退 G4h**　运行时可用 `--no-compile-learner`。若要恢复旧分块策略，移除 `_compiled` 中 2.11 的选项及对应专项测试。保留长历史回归，在目标版本复核两种预设。

### G4i　双版本复核发现的 BF16 梯度丢失

**单独复现**　G4h 的四文件专项在 2.16.0+cpu 上 155 通过、11 跳过。在 2.11.0+cpu 上 154 通过、10 跳过，另有两项 `test_compiled_bf16_projections` 失败。用 `3e241e06` 的编译入口分别重跑，两代模型同样通过前向对照，梯度最大差分别为 0.101548 和 0.411460。这里用的是 CPU 的 `aot_eager`，没有进入 Triton，不能用它解释 27863 的报错。

种子 5，创建带偏置的 `nn.Linear(192, 192)`，用 `precision.prepare` 和 `_learner_precision` 开启 BF16 投影。输入为需要梯度的 `torch.randn(2, 192)`，对输出取 ReLU 再求和。2.11 的 Dynamo 图将原地加偏置前后的两个别名 `out` 和 `add_` 都列入自定义前向的返回值，反向只读取第一个输出的梯度。用 `torch.compile(fullgraph=True, dynamic=True)` 的 `eager` 和 `aot_eager` 后端，输出和都是 90.291626，但输入、权重、偏置梯度全零。只把 `out.add_(bias)` 改成返回 `out + bias`，三项梯度绝对最大值恢复为普通执行的 1.585928、4.009392、2。去掉 `needs_input_grad` 判断不能消除错误。

**处理和回退**　[投影](../../train/common/precision.py)只在编译时使用非原地加法，保留普通执行的内存复用和原有 FP32 反向。沿用两代模型的完整梯度断言。若需停用该组合，用 `--no-compile-learner` 或关闭 BF16。若要恢复旧实现，删除 `_Projection.forward` 中 `torch.compiler.is_compiling()` 的分支，先在目标版本复核梯度。

```bash
"$PY" -m pytest -n 2 --dist=load --maxschedchunk=1 -v tests/test_learner_fusion_compile.py::test_compiled_bf16_projections tests/test_precision.py
```

**修复后复核**　2.11 的单层例子另用 `eager`、`aot_eager` 和 CPU `inductor` 复测，输出和三项梯度均与普通执行逐位相同。上述精度专项在两个版本各 10 通过、5 项 CUDA 测试跳过，包含原先失败的两个完整模型用例。G4i 后只重跑受影响的专项和标准检查。标准检查 440 通过、44 跳过，C++ 85 例和独立规则对照 14 组通过，随机和贪心各 2,000 局零失败。引擎摘要与页首一致。

## 测试与复核

### 改过断言的已有测试

| 文件 | 测试与变动 |
|---|---|
| [test_learner_fusion_compile.py](../../tests/test_learner_fusion_compile.py) | `test_precision_guard` 两代都接受编译加 BF16，分别拒绝融合归一化加 BF16、编译加 FP8。未改数值断言。 |
| [test_history_candidate_gate.py](../../tests/test_history_candidate_gate.py) | `test_gate_runtime_setting_and_stack` 的 CPU 拒绝提示从 L40S 改为 SM89。 |
| [test_history_small_attention.py](../../tests/test_history_small_attention.py) | `test_option_is_runtime_only_and_requires_verified_cuda` 同样更新提示，仍要求 TF32 报错。 |
| [test_history_candidate_ffn.py](../../tests/test_history_candidate_ffn.py) | `test_reject_projection_on_other_device` 改名 `test_projection_requires_sm89`，改查 8.6 拒绝、8.9 启用。 |
| [test_history_summary_pages.py](../../tests/test_history_summary_pages.py) | `test_summary_pages_config_and_stack` 从拒绝 L4 改为接受模拟 8.9，保留 CPU 和错误布局拒绝。 |
| [test_history_tf32.py](../../tests/test_history_tf32.py) | `test_candidate_split_stack_pin` 改查能力边界、非默认卡、不同软件版本和缺少 Triton，覆盖分块报告和短注意力。 |
| [test_history_parallel_norm.py](../../tests/test_history_parallel_norm.py) | `test_opt_in_is_runtime_only` 从拒绝改为接受 TF32 下的头部归一化选项。 |
| [test_borel2_run.py](../../tests/test_borel2_run.py) | `test_slurm_script_stages_and_forwards_preset` 在模拟快速预设中加上编译选项并检查透传，其他分支断言默认关闭。 |

### 新增回归测试

- G1　`test_precision_aware_parity_checks`、`test_parity_cli_overrides`。
- G2　`test_tf32_opt_in_and_no_mixed_pool`、`test_tf32_diagnostic_keeps_exact_mismatch_detection`。
- G3　原测试增加参数组和检查，见上表。
- G4　`test_compiled_bf16_projections`、`test_fast_compile_four_match_preflight`、`test_compiled_router_publishes_complete_gradients`、`test_head_norm_tf32_matches_native`。

### 本机复现

从仓库根目录使用 Python 3.12。以下是 Bash 命令。两组专项分别为 32 通过、9 跳过和 239 通过、114 跳过。另测完整宽度 Borel 3，普通和编译 BF16 在修复前后都给出前向最大差 0、梯度最大差约 1.46e-11。两代模型分别捕获 6 和 3 个图，本次输入均无断图和重编译。

```bash
export PYTHONPATH=python:oracle:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" -m pytest -n 4 --dist=worksteal -v tests/test_learner_fusion_compile.py tests/test_history_router_reduce.py
"$PY" -m pytest -n 2 --dist=worksteal -q tests/test_history_{config,tf32,summary_pages,candidate_ffn,candidate_gate,small_attention,parallel_norm,microbatch,candidate_report}.py tests/test_borel2_{run,trajectory,wall,learner_opt}.py tests/test_precision.py tests/test_speed_tracks_integration.py
"$PY" -m pytest -n 2 --dist=worksteal -q tests/test_borel3.py tests/test_borel3_fast.py tests/test_history_{ddp,grouped_graph,learner_attention,summary_graph}.py
./scripts/check.sh
"$PY" scripts/check_docs.py
"$PY" -c 'from infra.history_artifacts import engine_digest; print(engine_digest())'
```

额外调用方检查 63 通过、22 跳过。上述三组专项合计 334 通过、145 跳过。标准检查另有 440 通过、44 跳过，和专项有重合，不相加。C++ 85 个用例、独立规则对照 14 组均通过，随机和贪心两个驱动各 2,000 局、零失败。文档检查 313 个 Markdown、274 篇报告，零问题，73 条本机工作目录链接未检查。CUDA、真实显卡版本差异和多卡通信仍需在对应环境验证。

### 整组代码回退

运行时停用单项的办法见各节。若要同时撤回实现和对应测试，以下命令用于本分支的干净副本。先核对后续修改，再重新跑检查并同步使用指南。引擎摘要未变，源代码摘要会变，已有训练存档仍需按原流程核验来源。已在临时索引中倒序撤销下列五组代码补丁，恢复的代码树与基点完全一致。

| 范围 | 命令 |
|---|---|
| G1 | 见 G1 节单行命令。直接单独撤销会与 G4a 在测试文件末尾冲突。已用临时索引验证单行命令保留 G4a 的测试，仅适用于本次代码版本。 |
| G2a、G2b | `git revert --no-edit 6681708` |
| G3a 至 G3d | `git revert --no-edit d007125` |
| G4a、G4d | `git revert --no-edit e8049b6` |
| G4c | `git revert --no-edit 269d583` |
| 全部代码及测试，按依赖倒序 | `git revert --no-edit 269d583 e8049b6 d007125 6681708 4874058` |
