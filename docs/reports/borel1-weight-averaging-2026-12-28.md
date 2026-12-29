# Borel 1 平均近期两份存档，能赢过单份存档吗？

2026-12-28（多伦多） · [逐副成绩和版本标识](data/borel1-weight-averaging-2026-12-28.json) · [权重平均工具](../../eval/README.md#model-soup)

**换一批牌复验，两款模型都没有确认收益。** 初筛时，两份等权平均在三种方案中得分最高。Theorem 换牌复验后几乎打平，Lemma 的结果仍容许明显的输或赢。[Borel 2 上的两次正结果](borel2-sample-efficiency-2026-12-26.md#权重平均)不能直接推广到第一代。

## 同一训练线内对打

三种方案依次为最近两份等权、三份等权、三份按从早到晚 1∶2∶3 加权。每款先在相同的牌上筛选，按每局净赢级数最高选出一个，平分按上述顺序。只让入选方案另拿新牌，和参与平均的最后一份存档对打。正数表示平均版多赢。方括号为按副重抽的 95% 区间。

| 模型 | 参与筛选的存档，从早到晚 | 初筛副数 | 两份等权 | 三份等权 | 三份加权 | 两份等权独立复验 |
|---|---|---:|---:|---:|---:|---|
| Theorem | u67580、u68200、u68722 | 96 | +0.130 | +0.016 | −0.130 | 512 副，−0.006 [−0.083, +0.072] |
| Lemma | u70432、u70680、u71052 | 32 | +0.328 | +0.266 | +0.219 | 128 副，+0.055 [−0.098, +0.203] |

初筛只用来选方案，不并入复验。Theorem 是主试验，初筛种子 2026122807，复验用 2026122811 至 2026122814，各 128 副合算。Lemma 是补充试验，初筛与复验分别用 2026122821、2026122822。两款的初筛成绩都受择优影响。

**版本须分清。** 本次 Lemma 的对照是 u71052。[收官对打](borel1-round-and-match-2026-12-22.md)用的是 Lemma u68722，不能用这次结果替换。Theorem u68722 的本机输入与[收官版](data/borel1-round-and-match-2026-12-22.json.gz)文件摘要不同，出牌策略标识相同。数据中的 `input_sha256` 指本次实际输入。

## 分别对 DanLM v1

同副、同座相减，再按副估计差值。下列三项都是补充比较。Lemma 的第一组在直接对打后才加测，看到正结果后又追加了第二组，因此分开报告。

| 平均版减单份版 | 标准牌序号（从 0 起） | 每局净级差 [95% 区间] |
|---|---|---:|
| Theorem | 0–63 | +0.0625 [−0.2188, +0.3361] |
| Lemma | 0–63 | +0.2891 [+0.0469, +0.5313] |
| Lemma 追加 | 64–127 | +0.1016 [−0.1330, +0.3359] |

标准牌种子 2026111001，进贡比例参数 0.5。只取了这一小段，未测完整 4,000 副、整场过 A 或天梯表现。

## 复核范围和方法

12 月 29 日从[本机原件](../../.work/borel1-soup-20261228-0750/)整理。两份 `plan.json` 的摘要与各自的 `selection.json` 相符。核对了六份平均模型的文件摘要、输入回执与权重，按种子重建牌集核对顺序，检查同一款模型的初筛和复验没有重牌。从每副换座两局的回报重算，零剔除。未重新对打。部分原始输入是当时的临时文件，随库只保留标识和分数。

计划指定提交 `94fdf6b`，评测回执的源码摘要前缀为 `42e508b5b4d9`。输入存档记录的引擎为 `83392eeff526`，本次两边统一使用 `2dc636ab06cb`。[直接对打](../../eval/lineage_eval.py)用 CPU、单线程、批量 64、历史缓存，选最高分出法，无进贡历史。[对 DanLM](../../eval/danlm/pure_arena.py)使用一个 CPU 进程、单线程，双方按各自方式换牌。

从仓库根目录复算。每个 `pair_scores` 元素是换座两局的平均净级数。各比较独立调用[按副重抽函数](../../eval/pair_stats.py)，区间只反映抽牌波动，未校正多项比较。

```python
import json
from pathlib import Path
import numpy as np
from eval.pair_stats import bootstrap_interval

data = json.loads(Path("docs/reports/data/borel1-weight-averaging-2026-12-28.json").read_text())
for name, run in data["models"].items():
    scores = np.concatenate([part["pair_scores"] for part in run["confirm"]])
    print(name, scores.mean(), bootstrap_interval(scores, 20261228, 10000))
    for pair in run["danlm"]:
        diff = np.subtract(pair["average"]["pair_scores"], pair["baseline"]["pair_scores"])
        print(name, pair["offset"], diff.mean(), bootstrap_interval(diff, 20261228, 10000))
```
