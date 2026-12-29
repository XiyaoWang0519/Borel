<p align="center">
  <img src="docs/assets/borel-cover-zh.svg" alt="Borel · 只靠自我对弈，从零学会掼蛋" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

<p align="center">
  <a href="https://github.com/XiyaoWang0519/Borel/actions/workflows/ci.yml"><img src="https://github.com/XiyaoWang0519/Borel/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="docs/assets/badge-license.svg" alt="MIT License"></a>
  <a href="https://github.com/XiyaoWang0519/Borel/releases/tag/models"><img src="docs/assets/badge-models.svg" alt="Download models"></a>
</p>

<p align="center"><a href="#棋力评测">棋力评测</a> · <a href="#borel-2-训练进度">Borel 2</a> · <a href="#上手对局">打一场牌</a> · <a href="#模型权重">下载模型</a> · <a href="#构建与测试">构建与测试</a> · <a href="docs/reports/README.md">实验记录</a></p>

Borel 是训练和评测掼蛋 AI 的开源平台。打掼蛋时，搭档坐在你对面。你看得见他出过什么牌，却看不见他手里还剩什么。**只靠自我对弈，能学会什么时候该抢牌权，什么时候该让搭档走吗？**

**Borel 2** 正在从零训练。**Borel 1** 已收官，旗舰模型 **Theorem `u68722`** 正在参加 [Botzone 天梯](https://botzone.org.cn/game/ranklist/65490c16ec1ab1389702dced)。

<h3 align="center">感谢我们的算力赞助方</h3>

<table align="center">
  <tr>
    <td align="center" valign="top" width="50%">
      <br><a href="https://www.velocityincubator.com/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/sponsor-velocity-dark.png"><img src="docs/assets/sponsor-velocity-light.png" alt="滑铁卢大学 Velocity" height="44"></picture></a><br><br>
      <b>滑铁卢大学 Velocity GPU 集群</b><br><br>
      训练了 Sketch 和 Lemma，正在训练 Borel 2。<br>本项目几乎所有模型都在这里训练。<br><br>
    </td>
    <td align="center" valign="top" width="50%">
      <br><a href="https://www.cloudrift.ai/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/sponsor-cloudrift-dark.png"><img src="docs/assets/sponsor-cloudrift-light.png" alt="CloudRift" height="44"></picture></a><br><br>
      <b>AI Builder Grant</b><br><br>
      为我们最大的模型 Borel 1 Theorem<br>提供了训练用的 GPU。<br><br>
    </td>
  </tr>
</table>

<p align="center">没有他们，就没有 Borel。衷心感谢。</p>

## 棋力评测

**对 DanLM v1，Theorem 和 Lemma 每局净赢的级数很接近。两队直接打到过 A，Theorem 赢得更多。** 两队交手 1,152 场，Theorem 赢了 627 场。另用独立发牌的单局直接对打，两队的净升级数分不出高下。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmark-finals-zh-dark.svg">
  <img src="docs/assets/benchmark-finals-zh-light.svg" alt="最终存档对 DanLM v1 每局净升级数分别为 Theorem +0.792、Lemma +0.761、Sketch +0.227。整场对打中，Theorem 对 Lemma 胜率 54.4%，Theorem 对 Sketch 为 81.9%，Lemma 对 Sketch 为 82.4%。" width="100%">
</picture>

每队两席用同一个模型，双方都不开搜索。单局评测把同一副牌换座打两遍，净升级数是己方升级数减去对方升级数。整场从打 2 开始，按同一个随机种子交换双方再打一场。[成绩、区间和数据](docs/reports/borel1-round-and-match-2026-12-22.md) · [换搭档评测](docs/reports/local-ladder-2026-12-14.md)

## Borel 2 训练进度

每到一个评测点，我们就让 Borel 2 和 [DanLM v1](https://github.com/dashidhy/DanLM) 打同一批 4,000 副牌，每副换座再打一次。横轴每过一格，训练决策数翻倍。第一代曲线保留当时的评测点，最终存档的统一复测见[上方对比](#棋力评测)。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/XiyaoWang0519/Borel/raw/live/training-zh-dark.svg">
  <img src="https://github.com/XiyaoWang0519/Borel/raw/live/training-zh-light.svg" alt="Borel 2 实时训练进度和对 DanLM v1 的每局净升级数，与 Borel 1 三款模型的历史曲线对照。" width="100%">
</picture>

[训练现状](docs/STATUS.md) · [评测安排](docs/TRAINING.md#borel-2-live-figure) · [训练配置](docs/TRAINING.md#3-the-live-recipe)

### 它是如何学习的

Borel 2 有 4,100 万个参数。轮到它时，它会比较所有合法出法，能过牌时也会考虑过。它只看自己的手牌和公开信息，本局逐手读，之前的牌局按座位读每局摘要。

- **看牌面。** 四家各有 15 个点数，排成 60 格。另有 8 个位置从公开记录里提取信息。
- **比出法。** 模型把可选的出法放在一起比较四轮。第一轮和第三轮结束后，再分别回看各家的出牌记录。
- **从输赢里学。** 我们用 PPO 训练模型，让它和自己及过去的版本打牌。训练时，裁判能看四家手牌。出牌网络只凭玩家能看到的信息，练习预测裁判对局面的判断。奖励按本局团队净升级数计算。

[模型设计](docs/DESIGN.md) · [训练代码](train/README.md#borel-2-reference-training) · [双卡测速](docs/topics/training-speed.md)

## 上手对局

你坐一席，另外三家由 AI 出牌。按 `V` 看模型坐在你的位置会怎样猜另外三家的牌，打完一局再对照它猜对了哪些。浏览器示例用公开下载的 **Sketch `u33728`**。

<p align="center">
  <img src="docs/assets/play-table-2026-12-08-zh.png" alt="浏览器对局牌桌：你执底家手牌，其余三家由 Borel 操控；支持中英文切换、记牌器与可选的 Borel 视角，展示模型推断的其余三家手牌、本局己方胜率及它对当前手牌的出牌建议" width="100%">
</p>

<details>
<summary>在本机启动牌桌</summary>

本地运行需要 Python 3.11 或 3.12（含 PyTorch）、CMake 与 Ninja。

```sh
git clone https://github.com/XiyaoWang0519/Borel.git && cd Borel
python -m pip install -r requirements-dev.txt -r requirements-train.txt
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(command -v python)"
cmake --build build -j
curl -fLO https://github.com/XiyaoWang0519/Borel/releases/download/models/u33728.slim.pt
PYTHONPATH=python:oracle:. python -m play.server --host 127.0.0.1 --checkpoint u33728.slim.pt
```

打开 <http://localhost:18688>。`H` 看提示，`Enter` 出牌，空格过牌。[牌桌操作和分享](play/README.md)

</details>

## 模型权重

[下载页](https://github.com/XiyaoWang0519/Borel/releases/tag/models)提供两个 Sketch 存档，方便试玩和本地对打。首页评测用的是三款模型的[最终存档](docs/TRAINING.md#0-today)。

[Sketch `u33728`](https://github.com/XiyaoWang0519/Borel/releases/download/models/u33728.slim.pt) · [Sketch `u16740`](https://github.com/XiyaoWang0519/Borel/releases/download/models/u16740.slim.pt)

<details>
<summary>在 CPU 上比较两个下载版</summary>

想看看多练一段时间有什么变化？完成[上手对局](#上手对局)中的构建并下载 Sketch 后，在仓库根目录再下载一个较早的版本，让两队在 CPU 上交手。

```sh
curl -fLO https://github.com/XiyaoWang0519/Borel/releases/download/models/u16740.slim.pt
PYTHONPATH=python:oracle:. python -m eval.lineage_eval \
  --candidate u33728.slim.pt --baseline u16740.slim.pt \
  --deals 8 --seed 42 --output sketch.json
```

每副牌打两局，第二局双方交换座位，减少发牌运气的影响。终端会显示较新版本平均每局比旧版多升了几级，以及 95% 置信区间。`sketch.json` 记录了模型、代码和牌组的校验值，便于复核。

8 副牌只够检查流程。要判断实力差距，请增大 `--deals`。想单独考察配合能力，可以[固定队友和对手](eval/README.md#local-ladder)，只换一个座位上的模型。

</details>

## 构建与测试

下载仓库后，在根目录运行以下命令。

```sh
python -m pip install -r requirements-dev.txt -r requirements-train.txt
PY=python ./scripts/check.sh          # 编译并运行日常检查
PY=python ./scripts/check.sh --full   # 需要时运行全量测试和更长的模糊测试
```

我们用[独立的 Python 实现](oracle/gd_reference.py)核对 [C++20 规则引擎](docs/RULES.md)。规则、暗牌隔离和模型测试见[测试目录](tests/README.md)。评测时，同一副牌换座打出的两局放在一起估计误差。

[训练](train/README.md) · [评测](eval/README.md) · [性能测试](bench/README.md) · [实验报告](docs/reports/README.md) · [文档地图](docs/README.md) · [归档规定](docs/reports/README.md#怎样维护这份索引)

## 引用

项目以数学家 Émile Borel 命名。他通过研究不完全信息的纸牌游戏，为博弈论奠定了基础。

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
