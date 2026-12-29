# 采样缓存怎样少留一份数据并避免重试时重复学习

2026 年 12 月 29 日（多伦多） · [原始计数与复核程序](data/borel2-rollout-buffer-2026-12-29/) · [采样缓存实现](../../train/common/buffer.py)

**128 桌的八段采样中，合并后保留的这部分主机数组少了约一半。** 训练把每次决策暂存成小块，采够一段才合成连续数组。以前合并完两套都留着。现在两份目录共用同一套数组，新算的出法位置、旧价值等另放。合并过程中仍可能同时有新旧数据，未测进程峰值、显存或整轮速度。

| 每段结束时 | 改前 MiB | 改后 MiB |
|---|---:|---:|
| 合并后、完成回报计算 | 158.2–286.5 | 79.1–143.3 |
| 保留未完局、供下一段使用 | 107.8–131.1 | 53.9–65.6 |

范围是八次实测的最小值和最大值。逐段按实际数组底层分配去重，包含观察、训练专用暗牌标签、候选和行索引，排除参数、事件流、训练目标和临时数组。这批数据每行占 2,095 字节，每种出法另占 154 字节，合并时另算的候选起点每行 8 字节。占用可以逐项算清，改前只把前两项计两次。

## 一次失败为何能让四行变成六行

先收两行，再交一批有错的两行，被拒后修正重试一次。`7f233eb` 在校验可选列和局号前就往轨迹追加了行号。缓存实际只有四行，在四个例子里分别读出 6、6、5、6 个样本。重复的行还会改变时序上的训练目标。`d01780c` 先验证整步再登记行号，一局两个队的回报也先一起检查。四个反例全部回到 `[0, 2, 1, 3]` 的按轨迹次序。触发条件包括出错后**在原对象上重试**。没有证据显示正式任务发生过这种重试。

## 正常学习是否一致

- 以 Sketch u36000 在本机单线程 CPU 上按概率出牌。种子 3294800000 和 3294800001，各从 128 桌开始，连采四段，每段 64 步。启用公开历史缓存和字节输入，同一份实时决策交给两版缓存。每段用同一组固定随机价值计算优势和回报，不更新模型。共收集 65,536 次决策，结束 784 局，新增 63,638 行，其中 54,886 行来自已结束的牌局。逐段核对轨迹、输入、学习行号、优势、回报、下家应对和下次领出标签，以及结转后的数据，数组逐字节相同。没有把八段当作独立重复来推断速度。
- 另在 CPU 上用仓库的牌面网格、进还贡学习、VRPO 三个小配置，分别跑两次更新。对照选牌、两套网络、优化器状态、随机数状态、保留行和训练记录，排除时间、速度、显存和采样分项计数。共核对 4,826 个数组，逐字节一致。未在排队的训练任务中换包。

## 整理训练目标要花多长时间

另一处开销出现在采样结束后。每队各有一串长短不同的决定，训练时要从最后一次往前算每一手值多少（广义优势估计，GAE）。`cd7a48d` 为此逐条把行号转换两次。`bcbacd5` 用已经按时间排好的同一份行号一起读取、一起写回。短轨迹空出来的格子只引用已结束的记录，掩码排除这些格子。实际公式、未完局结转、双贡的同时行动和 VRPO 路径都没改。

用[小对试验的原始首局](borel2-passes-2026-12-29.md)重放 16,384 副 Sketch 自打的牌。每 1,024 副一组，核对终局名次、级数、出法及队内先后次序，四席有多个选择时均算学习行。16 组共 32,768 条轨迹、1,189,971 行。对每行给定相同的模拟价值（标准正态，种子为 2026122993 加从零开始的组号），折扣系数 1，λ 为 0.95。每组各预热一遍，再交替先后测六对，第一对偶数组旧版先、奇数组新版先。第 0 组另做过接线试跑，试跑的时间不计。所有学习行号、数值、终止标志和训练目标逐字节相同。

只计已经整理好数据的 `finalize`，每次进程 CPU 平均 **65.34 毫秒降至 27.79 毫秒**。按两版合计时间之比，减少 **57.47% [53.28%, 62.11%]**。按组保留六对计时，成对重抽 10,000 次取 95% 百分位，NumPy `default_rng(2026122993)`。这段不含发牌、出牌、整理观察和网络更新，不能据此推算训练每秒多打几手。

用复核命令再次从原始记录发牌。这次是 61.74 到 29.11 毫秒，减少 52.84% [47.93%, 56.74%]。16 组输出的字节摘要都与第一次一致。这是同一批牌的重复计时，不扩大样本量。

另造 256 组长短不一、穿插读写的轨迹。297,572 行里有 74,208 行来自未完局，用非数值占位。已完成的记录中有 2,222 对模拟双贡或双还贡。包含整批均未完成和单行轨迹，三种折扣、四种 λ。两版每行结果逐字节一致，未完成行没有产生学习目标。再按上面的三个小训练配置各跑两次更新，共 4,826 个数组一致。首次把输出目录名误作输入目录，在加载旧版前报错，改用绝对路径后重新完整运行。

## 复核

在仓库根目录运行第一条检查，不需要权重。它用逐段行数和候选数重算存储量，核对结转关系、故障样例和训练对照计数。重跑需要构建好扩展的 `d01780c` 源码和训练环境，本次使用 Linux、Python 3.12.3、NumPy 2.5.5、PyTorch 2.16.0+cpu。小训练复现可直接使用仓库的测试配置。

```sh
D=docs/reports/data/borel2-rollout-buffer-2026-12-29
python "$D/recheck.py"

export PYTHONPATH=python:oracle:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
T=$(mktemp -d)
mkdir "$T/old" "$T/new"
git show 7f233eb:train/common/buffer.py > "$T/old/buffer.py"
git show d01780c:train/common/buffer.py > "$T/new/buffer.py"
for v in old new
do
  python "$D/failure.py" "$T/$v" | diff -u "$D/failure-$v.txt" -
done
python "$D/ppo_equal.py" "$T" | grep '"name"' | diff -u "$D/updates.jsonl" -
```

完整采样另需本机模型。将 `SKETCH` 指向检查点，文件 SHA-256 为 `789419b6b6eacc10aae1282e32dbe6a54ef872c3f262897a0e50b6376c7d8d84`。重跑比对原始记录，排除 CPU 计时。

```sh
python "$D/comparison.py" "$SKETCH" "$T/old/buffer.py" "$T/new/buffer.py" > "$T/streams.jsonl"
python "$D/recheck.py" --replay "$T/streams.jsonl"
```

### 整理回报的追加对照

[逐组计时和数值摘要](data/borel2-rollout-buffer-2026-12-29/returns.jsonl)只需 NumPy 即可复算。后续命令使用 `bcbacd5` 的项目环境和上面的 `D`、`PYTHONPATH`、单线程设置。无需权重。复跑时间有波动，逐组只比计数和全部输出的字节摘要。

```sh
python "$D/returns.py" "$D/returns.jsonl"
python "$D/returns.py" "$D/replay.jsonl" --compare "$D/returns.jsonl"
A=docs/reports/data/borel2-passes-2026-12-29
U=$(mktemp -d)
mkdir "$U/old" "$U/new"
git show cd7a48d:train/common/buffer.py > "$U/old/buffer.py"
git show bcbacd5:train/common/buffer.py > "$U/new/buffer.py"
python "$D/returns.py" "$U/rows.jsonl" --run "$A/rounds.zip" "$U/old/buffer.py" "$U/new/buffer.py" --compare "$D/returns.jsonl"
python "$D/target_cases.py" "$U/old/buffer.py" "$U/new/buffer.py" | diff -u "$D/synthetic.json" -
python "$D/ppo_equal.py" "$U" | grep '"name":' | diff -u "$D/updates.jsonl" -
grep '"name":' "$D/retry.jsonl" | diff -u "$D/updates.jsonl" -
```
