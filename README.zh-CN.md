<p align="center">
  <img src="docs/assets/banner-2026-12-08b-zh.svg" alt="Borel：只靠自我博弈学会掼蛋。三档：Sketch 6.9M 参数，已完成；Lemma 43.3M 和 Theorem 92.2M，训练中" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

<p align="center">
  <a href="https://github.com/XiyaoWang0519/Borel/actions/workflows/ci.yml"><img src="https://github.com/XiyaoWang0519/Borel/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="docs/assets/badge-license.svg" alt="MIT License"></a>
  <a href="https://github.com/XiyaoWang0519/Borel/releases/tag/models"><img src="docs/assets/badge-models.svg" alt="Download models"></a>
</p>

<p align="center"><b>Borel 是研究多智能体强化学习的开源掼蛋平台。</b><br>
四名玩家两两组队。看不到队友的手牌，模型能否只靠自我对弈学会配合？</p>

仓库提供 C++20 规则引擎、基于 PPO 的 Transformer 自我对弈训练代码、可下载的模型权重和换座评测工具。你可以直接用训练好的模型研究它如何猜牌、如何配合不同的队友，也可以从零训练自己的模型。

最小的模型 **Sketch** 在 [20,000 副牌的换座评测](#评测结果)中击败了 DanLM v1。

<p align="center"><a href="#上手对局">在浏览器里打牌</a> · <a href="#比较两个模型版本">比较两个模型版本</a> · <a href="docs/TRAINING.md#2-entry-points">训练模型</a> · <a href="docs/STATUS.md">训练进度</a></p>

<h3 align="center">感谢我们的算力赞助方</h3>

<table align="center">
  <tr>
    <td align="center" valign="top" width="50%">
      <br><a href="https://www.velocityincubator.com/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/sponsor-velocity-dark.png"><img src="docs/assets/sponsor-velocity-light.png" alt="滑铁卢大学 Velocity" height="44"></picture></a><br><br>
      <b>滑铁卢大学 Velocity GPU 集群</b><br><br>
      训练了 Borel 1 Sketch，正在训练 Borel 1 Lemma。<br>本项目几乎所有模型都在这里训练。<br><br>
    </td>
    <td align="center" valign="top" width="50%">
      <br><a href="https://www.cloudrift.ai/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/sponsor-cloudrift-dark.png"><img src="docs/assets/sponsor-cloudrift-light.png" alt="CloudRift" height="44"></picture></a><br><br>
      <b>AI Builder Grant</b><br><br>
      为我们最大的模型 Borel 1 Theorem<br>提供训练用的 GPU。<br><br>
    </td>
  </tr>
</table>

<p align="center">没有他们，就没有 Borel。衷心感谢。</p>

<p align="center">
  <img src="docs/assets/play-table-2026-12-08-zh.png" alt="浏览器对局牌桌：你执底家手牌，其余三家由 Borel 操控；支持中英文切换、记牌器与可选的 Borel 视角，展示模型推断的其余三家手牌、本局己方胜率及它对当前手牌的出牌建议" width="100%">
</p>

## 评测结果

[DanLM](https://github.com/dashidhy/DanLM#updates) 在 2026 年 4 月登顶过 Botzone 掼蛋榜。我们用 **Borel 1 Sketch** 和 DanLM v1 对打，双方都不开搜索。每个存档都打同一批 20,000 副牌，每副交换手牌再打一次。己方升的级数减去对方升的级数，就是净升级数。

| Sketch 存档 | 自我对弈决策数 | 对 DanLM v1 每局净升级数（95% 区间） | 单局胜率 |
|---|---:|---:|---:|
| [`u33728`](https://github.com/XiyaoWang0519/Borel/releases/download/models/u33728.slim.pt) · 可下载 | 22.10 亿 | +0.198 [+0.182, +0.214] | 52.84% |
| `u36000` · 终版 | 23.59 亿 | **+0.200** [+0.184, +0.215] | 52.03% |

终版赢的局数略少。把同一副牌的结果逐一相减，每局净升级数与下载版没有测出差别。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/progress-2026-12-13-zh-dark.svg">
    <img src="docs/assets/progress-2026-12-13-zh-light.svg" alt="Sketch 对 DanLM v1 的每局净升级数从 1.46 亿次决策时的 −0.66 升到 23.59 亿次时的 +0.20。" width="100%">
  </picture>
</p>

训练到 10.97 亿次决策时，Sketch `u16740` 还和练了 128.09 亿次的旧模型 `u195450` [直接对打了 4,000 副](docs/reports/h2h-u16740-u195450-2026-12-03.md)，每局净赢 **0.145 级** [0.109, 0.181]。

[Sketch 评测](docs/reports/greedy-fresh-u33728-2026-12-05.md) · [换搭档后谁更强](docs/reports/local-ladder-2026-12-14.md) · [全部实验报告](docs/reports/README.md)

## Borel 模型家族

模型以数学家 Émile Borel 命名，他正是在研究不完全信息牌类游戏时奠定了数学博弈论。模型规模按数学证明的阶梯命名：

| 模型 | 参数量 | 定位 | 结构 | 状态 |
|---|---:|---|---|---|
| **Borel 1 Sketch** | 6.9M | 概念验证 | 历史 Transformer（[架构图](#它是如何学习的)） | 已完成：对DanLM v1 每局净胜 +0.20 级 |
| **Borel 1 Lemma** | 43.3M | 正式规模的主力模型 | 加入按点数组织的牌面视图，以及多轮候选出牌比对（[DESIGN.md](docs/DESIGN.md)） | 正在滑铁卢大学 Velocity 集群训练 |
| **Borel 1 Theorem** | 92.2M | 旗舰模型 | 与 Lemma 结构相同，规模更大 | 正在 CloudRift 训练 |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/XiyaoWang0519/Borel/raw/live/training-zh-dark.svg">
    <img src="https://github.com/XiyaoWang0519/Borel/raw/live/training-zh-light.svg" alt="Lemma 和 Theorem 的训练量与对 DanLM v1 的每局净升级数，附 Sketch 的历史记录。" width="100%">
  </picture>
</p>

## 上手对局

本地运行需要 Python 3.11 或 3.12（含 PyTorch）、CMake 与 Ninja。

```sh
git clone https://github.com/XiyaoWang0519/Borel.git && cd Borel
python -m pip install -r requirements-dev.txt -r requirements-train.txt
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(command -v python)"
cmake --build build -j
curl -LO https://github.com/XiyaoWang0519/Borel/releases/download/models/u33728.slim.pt
PYTHONPATH=python:oracle:. python -m play.server --host 127.0.0.1 --checkpoint u33728.slim.pt
```

启动后访问 <http://localhost:18688>。牌桌提供：

- 中文和英文界面，以及记牌器；
- **Borel 视角**（`V`）：Borel 猜的其余三家手牌、本局己方胜率，以及它在你位置上会怎么出；一局结束后标出哪些牌猜对了；
- 快捷键：`H` 提示、`Enter` 出牌、`Space` 过牌。

想在公网上和朋友对局，见 [play/README.md](play/README.md)。

## 比较两个模型版本

想看看多练一段时间有什么变化？完成[上手对局](#上手对局)中的构建并下载 Sketch 后，在仓库根目录再下载一个较早的版本，让两队在 CPU 上交手。

```sh
curl -fLO https://github.com/XiyaoWang0519/Borel/releases/download/models/u16740.slim.pt
PYTHONPATH=python:oracle:. python -m eval.lineage_eval \
  --candidate u33728.slim.pt --baseline u16740.slim.pt \
  --deals 8 --seed 42 --output sketch.json
```

每副牌打两局，第二局双方交换座位，减少发牌运气的影响。终端会显示较新版本平均每局比旧版多升了几级，以及 95% 置信区间。`sketch.json` 记录了模型、代码和牌组的校验值，便于复核。

8 副牌只够检查流程。要判断实力差距，请增大 `--deals`。想单独考察配合能力，可以[固定队友和对手](eval/README.md#local-ladder)，只换一个座位上的模型。

## 掼蛋为什么难

两副牌、108 张、四人两队；对家互为队友，每人 27 张牌，竞速出完手牌，下一局开始前败方需向胜方进贡。对 AI 而言，这同时叠加了三个难题：

- **不完全信息。** 其余三家手牌不可见，只能从历史出牌中持续推断。
- **无声配合。** 队友之间无法交流，却必须在对抗同样默契的对手时打出协同。
- **庞大且结构化的动作空间。** 逢人配、炸弹与多样的牌型组合，使单个局面的合法出牌数可达数百种。

## 它是如何学习的

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/loop-2026-12-08b-zh-dark.svg">
    <img src="docs/assets/loop-2026-12-08b-zh-light.svg" alt="自我博弈闭环：训练从随机权重开始；四家互相对打；公开出牌和隐藏手牌送进 PPO 更新；过去的版本留下来当对手。对局时策略可以直接出牌，也可以加搜索" width="100%">
  </picture>
</p>

- **规则引擎。** `gd_core`，一套由 C++20 实现的高速规则引擎，逐条对应 [RULES.md](docs/RULES.md) 中的规范。
- **神经网络。** 一个 Transformer 读取整场比赛的公开事件序列，并对当前每个合法动作打分。训练时附加辅助预测头，学习预测下一手出牌、每张未知牌的归属以及本局最终胜负与级差。
- **强化学习。** 使用 PPO 与自身及自身历史版本自我博弈。整个系统唯一的固定规则是两局之间的进贡选牌。
- **搜索。** 上表的分数都由模型直接出牌测得。残局搜索单独评测。

<details>
<summary><b>Borel 1 Sketch 网络架构</b></summary>

```mermaid
flowchart LR
    HIST["牌局历史<br/>每次出牌、过牌与进贡<br/>编码为一个公开 token"] --> ENC["因果 Transformer<br/>4 层 · 宽度 128 · 8 头"]
    OWN["己方手牌 +<br/>牌桌公开状态"] --> PRIV["私有特征 MLP<br/>3 × 512"]
    PRIV -->|查询 + 座位| DEC["Cross-attention 解码器<br/>4 个查询槽 · 3 层"]
    ENC -->|历史编码| DEC
    PRIV --> TRUNK["决策主干<br/>640 → 1024 → 512"]
    DEC -->|历史读取| TRUNK
    CAND["每个合法动作 +<br/>出牌后剩余手牌"] --> CMLP["候选动作 MLP<br/>2 × 128"]
    CMLP --> CTX["候选上下文<br/>跨所有动作取 max"]
    TRUNK -->|决策状态| SCORE["打分网络<br/>768 → 1024 → 1024 → 1"]
    CMLP --> SCORE
    CTX --> SCORE
    SCORE --> PI["π(a | s)<br/>对合法动作做 softmax"]
    ENC -.-> NEXT["下一个公开事件"]
    TRUNK -.-> BEL["牌面推断：未知牌归属<br/>终局预测：本局净收益"]
    SCORE -.->|所选动作| LEAD["下一轮谁领出<br/>对手的应对动作"]
    CRIT["Critic<br/>完整状态 + 隐藏手牌<br/>+ 座位快照标记"] --> V["V(s)"]
    subgraph TRAIN["仅训练时运行 · 只有 Critic 能看到隐藏手牌"]
        NEXT
        BEL
        LEAD
        CRIT
        V
    end

    classDef input fill:#ffffff,stroke:#56616b,color:#0b0c0d
    classDef core fill:#eaf0f6,stroke:#3d86cf,color:#0b0c0d
    classDef head fill:#7db4ea,stroke:#1f66ad,color:#0b0c0d
    classDef aux fill:#f5f8fb,stroke:#3f6b46,color:#0b0c0d
    class HIST,OWN,CAND,PI input
    class ENC,DEC,PRIV,TRUNK,CMLP,CTX core
    class SCORE head
    class NEXT,BEL,LEAD,CRIT,V aux
    style TRAIN fill:none,stroke:#3f6b46,stroke-dasharray:4 3
```

</details>

## 为什么结果可信

- **独立的规则基准（Oracle）。** `oracle/gd_reference.py` 与 C++ 引擎完全独立实现。两者在 100,000 次 `interpret` 牌型识别、全部 37,636 对 `beats` 大小比较以及 10,000 手合法动作生成上 0 差异。
- **大规模模糊测试。** 累计跑完 10,000,008 局、735,492,869 次决策，每一步均校验全部不变量；UBSan 下连续运行 100,002 局无异常。
- **与外部引擎的规则一致性。** 与DanLM v1 自带引擎对拍 70 局，进贡、出完顺序与升级结算 0 偏差。
- **经外部裁判验证的合法动作集。** 训练所用的候选出牌集在 650 副随机手牌（499,337 个动作）上与引擎全量列表完全一致，并在外部平台自有裁判下无报错跑完 39 整局（[审计报告](docs/reports/play-information-2026-11-29.md)）。
- **配对比较。** 比较候选时用相同的牌和搭档，估算误差时把同组两局放在一起。[专题和报告](docs/README.md)也保留了没见效的尝试。

<details>
<summary><b>工程优化：让自我博弈跑得更快</b></summary>

<br>

采样收集阶段的瓶颈在 Python 主线程而非 GPU，因此大部分加速工作聚焦于压缩每次决策的主机端开销。每一项优化都与原路径逐项对齐：算术不变的路径要求按位一致，存在数值近似的路径则给出实测误差边界（TF32 矩阵乘在 8,453 次决策中未改变任何非平票选择）。

| 优化项 | 实测收益 | 硬件 | 报告 |
|---|---|---|---|
| 输入打包 + 快照解码器 KV cache + 完整 PPO 更新启用 TF32 | 单次更新 **1.30x**（11.08 → 8.52 s） | 2× L40S | [topics/speed.md](docs/topics/speed.md) |
| 4 轮候选动作交互层的 Triton 算子 | 单次更新 **1.31x**（14.50 → 11.05 s）；单卡峰值显存 32.6 → 23.2 GB | 2× L40S | [topics/speed.md](docs/topics/speed.md) |
| 采样阶段 CUDA Graphs + 批处理注意力 + Triton KV-cache 算子 | 吞吐 **3.48x**（1,030 → 3,587 decisions/s），全部 30 份回放 FP32 按位一致 | RTX 4090 | [history-cuda-throughput-2026-09-28](docs/reports/history-cuda-throughput-2026-09-28.md) |
| 用因果 SDPA + 批处理 KV cache 替代稠密注意力 | 完整更新吞吐 **1.76x**；GPU 预留显存 24.74 GB → 0.145 GB | RTX 4090 | [history-stack-cuda-2026-09-26](docs/reports/history-stack-cuda-2026-09-26.md) |
| 完整 PPO 更新中的分页 Triton 注意力（可选） | 吞吐 **1.40x**（5,982 → 8,403 decisions/s） | L40S | [paged-attention-prototype-2026-10-18](docs/reports/paged-attention-prototype-2026-10-18.md) |
| 批处理搜索推演：C++ 环境 + 共享前缀 KV cache | 单次搜索提速 **2.9x**（4.5 s → 1.57 s），Q 表按位一致 | RTX 4090 | [batched-rollout-design-2026-10-18](docs/reports/batched-rollout-design-2026-10-18.md) |
| 单卡 4 个独立采样进程并发 | 吞吐 **1.78x**（1,871 → 3,324 decisions/s）；GPU 利用率 55% → 82% | RTX 4090 | [history-actor-ranks-2026-09-28](docs/reports/history-actor-ranks-2026-09-28.md) |
| Learner 长度分组 + 分页填充注意力 + 分页 KV cache（可选） | 单次训练更新 **1.71x**；Learner 提速 2.4x | Apple M4 Pro CPU | [training-stack-refactor-2026-09-29](docs/reports/training-stack-refactor-2026-09-29.md) |
| C++ 规则引擎、随机对局与规范动作生成 | 单核 **190,533** decisions/s；12 线程 **1,839,581** decisions/s | Apple Silicon，14 核 | [M0](docs/reports/M0.md) |

**一次被否决的方案。** `torch.profiler` 显示单步采样约有 300 次 kernel 启动。我们尝试过进程内两阶段流水线，结果反而让采样慢了 1.4–2.2 倍，因为拆分 batch 使每次决策的主机端开销翻倍（[perf-pipeline-2026-09-25](docs/reports/perf-pipeline-2026-09-25.md)）。这次失败直接催生了真正奏效的两个改动：用 CUDA Graphs 削减单步 kernel 启动次数，以及拆分为独立的采样进程。

**性能评测方法。** 同机交替顺序（例如 `ABDEEDBA`）做配对 A/B 测试并丢弃预热阶段；开启确定性 CUDA 算法（实测发现 CUDA `index_add_` 存在非确定性）比对回放摘要以验证按位一致性；使用 `torch.profiler`、`cProfile` 与 `nvidia-smi` 定位热点。吞吐、数值一致性与棋力分开报告：更快的组件从不被等同于更强的棋手。

</details>

## 开放问题

1. **自我对弈还能走多远？** 我们分别按相同训练时间和相同决策数比较 Lemma 和 Theorem。哪一个上限更高，还没有答案。
2. **AI 能否在整场比赛中摸透对手习惯？** 部分模型已会对前几局的出牌历史作出反应，但这种能力尚未被证明能转化为胜率优势（[专题页](docs/topics/history-use.md)）。
3. **什么时候值得往后多算几手？** 两家走完后，剩下那家的手牌可以完全确定。[残局实验](docs/reports/endgame-2026-12-14.md)测了抢到三游有多少次能改变两局合计的结果。

## 构建与测试

```sh
python -m pip install -r requirements-dev.txt -r requirements-train.txt
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(command -v python)"
cmake --build build -j
./build/cpp/tests/gd_tests          # C++ 单元测试
python -m pytest -q tests           # Python 测试套件与规则基准交叉校验
./scripts/check.sh                  # 以上全部，外加模糊测试与文档检查
```

| 目录 | 内容 |
|---|---|
| `cpp/` | `gd_core` C++20 规则引擎、单元测试与模糊测试器 |
| `python/gd/` | pybind11 绑定包（`gd._gd_core`） |
| `oracle/` | 独立的 Python 规则基准，仅用于测试 |
| `train/` | 自我博弈 PPO 训练器与 Transformer 模型 |
| `eval/` | 复式发牌评测框架、外部 AI 桥接与测试时搜索 |
| `play/` | 浏览器牌桌，支持与模型搭档并同台对局 |
| `tests/`, `bench/` | 测试套件与吞吐基准测试 |
| `scripts/`, `infra/` | 一键检查、标准评测与集群辅助工具 |
| `docs/` | [规则规范](docs/RULES.md)、[系统设计](docs/DESIGN.md)、[训练指南](docs/TRAINING.md)、[专题总结与实验报告](docs/README.md) |

## 模型权重

推理权重发布在 [`models` release](https://github.com/XiyaoWang0519/Borel/releases/tag/models)。可通过 `eval.policies.load_policy(path)` 加载、用 `play.server --checkpoint` 启动对局，或用 `scripts/eval_danlm.sh CHECKPOINT OUTPUT` 对DanLM v1 进行标准评测。

| 文件 | 模型 | 自博弈决策数 | 对DanLM v1 每局净升级数 [95% 置信区间] |
|---|---|---:|---:|
| `u33728.slim.pt` | **Borel 1 Sketch** | 2.21B | **+0.198** [+0.182, +0.214] |
| `u16740.slim.pt` | Borel 1 Sketch（训练中期） | 1.10B | −0.056 [−0.09, −0.02] |

<details>
<summary>早期研究权重：2026 年 11 月 29 日规则修订前训练</summary>

<br>

| 文件 | 自博弈决策数 | 对DanLM v1 每局净升级数 | 复现用的提交 |
|---|---:|---:|---|
| `u195450.slim.pt` | 12.8B | −0.131 | `0fe5b3d` |
| `u234993.slim.pt` | 15.4B | −0.154 | `0fe5b3d` |
| `m7-u73780.slim.pt` | 4.84B | −0.33 | `0fe5b3d` |

</details>

## 致谢

我们要特别感谢两家赞助方。

**滑铁卢大学（University of Waterloo）** 和它的 **Velocity GPU 集群**从项目开始就一直支撑着我们：包括 Borel 1 Sketch 在内，本项目几乎所有模型都在 Velocity 上训练，Borel 1 Lemma 现在也在那里训练。

**[CloudRift](https://www.cloudrift.ai/)** 通过 **AI Builder Grant** 支持本项目，为我们最大的模型 Borel 1 Theorem 提供训练用的 GPU。

衷心感谢两方让这项工作成为可能。

## 引用

```bibtex
@software{guanzero2026,
  author = {Wang, Xiyao},
  title  = {Borel: a Guandan agent learned from self-play},
  year   = {2026},
  url    = {https://github.com/XiyaoWang0519/Borel}
}
```

## 许可证

代码基于 [MIT License](LICENSE) 开源，release 中的模型权重采用相同许可证。
