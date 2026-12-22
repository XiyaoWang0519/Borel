"""Render the public curve from counters and completed standard DanLM evaluations."""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

DEALS = 4000
SEED = 2026111001
STEP = 65536
WEIGHTS = "5341d7316bac1ead4098c796ea03f7e38fb47f001cc647a52be3ed0d15cd7244"
TRACES = Path(__file__).resolve().parents[1] / "docs/assets/borel1-live-traces.svg"


def threshold(previous: int) -> int:
    return max(1400, (11 * previous + 9) // 10)


def select(updates: list[int], previous: int, trained: int) -> int | None:
    return max((u for u in updates if threshold(previous) <= u <= trained), default=None)


def point(report: dict, receipt: dict, engine: str) -> list:
    """Call after pure_arena.merge has checked the original deals and scores."""
    u = receipt["updates"]
    expected = dict(deals=DEALS, scored_deals=DEALS, seed=SEED, tribute_fraction=.5,
                    engine_digest=engine, checkpoint_sha256=receipt["slim_sha256"],
                    danlm_weights_sha256=WEIGHTS, referee="gd (house rules)")
    if (any(report.get(k) != v for k, v in expected.items())
            or report.get("deal_offset", 0) != 0 or receipt["decisions"] != u * STEP):
        raise ValueError("not a standard curve point")
    m = report["levels_per_round"]
    lo, hi = report["levels_per_round_ci95"]
    if not -3 <= lo <= m <= hi <= 3:
        raise ValueError("invalid interval")
    return [u, m, lo, hi]


def render(data: dict, zh: bool, dark: bool) -> str:
    """Keep the original Borel 1 vector traces, including the measured error bars."""
    def tr(en, cn):
        return cn if zh else en

    bg, fg, muted, line, accent = (
        ("#101924", "#eef4ff", "#b3c4d6", "#2c3b50", "#ffab73") if dark else
        ("#f8fafc", "#13283b", "#506479", "#dae3eb", "#bb4313"))
    old = ["#7d8892", "#1f66ad", "#345a3a"]
    colors = ["#a7b3c3", "#8fc9ff", "#90cc9c"] if dark else old
    u = data["update"]
    pts = data["evals"]
    last = 0
    for n, mean, low, high in pts:
        if not threshold(last) <= n <= u or not -3 <= low <= mean <= high <= 3:
            raise ValueError("invalid curve order or score")
        last = n
    when = datetime.fromtimestamp(data["time"], ZoneInfo("America/Toronto")).strftime("%Y-%m-%d %H:%M")
    title = tr("Borel 2 · Self-play", "Borel 2 · 自我对弈")
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 600" width="900" height="600" role="img">',
             f'<title>{title} · u{u} · {when} Toronto</title>',
             f'<rect width="900" height="600" rx="12" fill="{bg}"/>']
    add = parts.append

    def label(x, y, value, size=14, color=muted, anchor="start", weight=400):
        add(f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(str(value))}</text>')

    label(32, 44, title, 25, fg, weight=700)
    label(868, 43, tr("Toronto  ", "多伦多  ") + when, 14, muted, "end")
    add(f'<path d="M32 63H868 M32 157H868" stroke="{line}"/>')
    fields = [(32, tr("Updates", "更新次数"), f"{u:,}"),
              (210, tr("Self-play decisions", "自博弈决策"), f"{u * STEP:,}"),
              (456, tr("Learning samples", "有效学习样本"), format(data["samples"], ",")),
              (692, tr("Latest save", "最新存档"), f"u{data['saved']:,}")]
    for x, name, val in fields:
        label(x, 94, name)
        label(x, 131, val, 24, accent if x == 32 else fg, weight=700)
    label(32, 197, tr("Net levels per round vs DanLM v1", "对 DanLM v1 每局净升级数"), 19, fg, weight=700)
    label(868, 196, tr("Bars show 95% intervals", "竖线表示 95% 区间"), 13, muted, "end")
    for i, name in enumerate(["Sketch", "Lemma", "Theorem", "Borel 2"]):
        x = 42 + i * 205
        color = (colors + [accent])[i]
        add(f'<circle cx="{x}" cy="230" r="5" fill="{color}"/>')
        label(x + 13, 235, name, 15, color, weight=700)
    # Source plot at live@b410224. The log axis doubles every 83.5 pixels.
    # Its zero is y=460.8, with 109 pixels per level. Preserve the geometry.
    bottom = min([-0.8] + [lo for _, _, lo, _ in pts])
    top = max([1.2] + [hi for _, _, _, hi in pts])
    step = .4 if top - bottom <= 2.8 else .8
    a, b = math.floor(bottom / step), math.ceil(top / step)
    scale = 232 / ((b - a) * step)

    def sy(v):
        return 265 + (b * step - v) * scale

    def sx(dec):
        return 76 + 96 * math.log2(dec / 62500000)

    for i in range(a, b + 1):
        y = sy(i * step)
        add(f'<path d="M76 {y}H844" stroke="{muted if i == 0 else line}"/>')
        label(63, y + 5, f"{step*i:+.1f}" if i else "0", 13, muted, "end")
    for i, tick in enumerate(["62.5M", "125M", "250M", "500M", "1B", "2B", "4B", "8B", "16B"]):
        x = 76 + i * 96
        add(f'<path d="M{x} 265V497" stroke="{line}"/>')
        label(x, 519, tick, 13, muted, "middle")
    traces = "\n".join(TRACES.read_text().splitlines()[1:-1])
    for old_color, color in zip(old, colors):
        traces = traces.replace(old_color, color)
    add(f'<g transform="translate(76 {sy(0)}) scale({96/83.5} {scale/109}) translate(-76 -460.8)">')
    add(traces)
    add('</g>')
    if pts:
        path = " ".join(f"{sx(n*STEP):.2f},{sy(m):.2f}" for n, m, _, _ in pts)
        add(f'<polyline points="{path}" fill="none" stroke="{accent}" stroke-width="3"/>')
        for n, m, lo, hi in pts:
            x = sx(n * STEP)
            add(f'<path d="M{x} {sy(lo)}V{sy(hi)}" stroke="{accent}" stroke-width="2"/>')
            add(f'<circle cx="{x}" cy="{sy(m)}" r="4" fill="{accent}"/>')
    label(450, 544, tr("Self-play decisions · logarithmic scale", "自博弈决策次数 · 对数坐标"), 13, muted, "middle")
    if pts:
        n, m, lo, hi = pts[-1]
        status = f"Borel 2  ·  u{n:,}    {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]"
    else:
        status = tr("First score after u1,400", "第 1,400 次更新后首次评测")
    if data.get("evaluating"):
        status += tr("   ·   Evaluating ", "   ·   评测中 ") + f"u{data['evaluating']:,}"
    label(32, 580, status, 14, accent, weight=700)
    label(868, 580, tr("4,000 deals · seats swapped", "4,000 副牌 · 双方换座"), 14, muted, "end")
    add("</svg>")
    return "\n".join(parts) + "\n"


def publish_files(data: dict, out: Path) -> None:
    for lang in ("en", "zh"):
        for theme in ("light", "dark"):
            svg = render(data, lang == "zh", theme == "dark")
            (out / f"training-{lang}-{theme}.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    publish_files(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
