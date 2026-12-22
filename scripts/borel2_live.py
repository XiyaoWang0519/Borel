"""Render the public curve from counters and completed standard DanLM evaluations."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

if __package__:
    from . import live_figures as live
else:
    import live_figures as live

rf = live.rf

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
    previous = rf.GLYPHS
    try:
        rf.GLYPHS = json.loads(TRACES.with_name("live-glyphs.json").read_text())
        rf.GLYPHS.update(json.loads(TRACES.with_name("borel2-glyphs.json").read_text()))
        return _render(data, zh, dark)
    finally:
        rf.GLYPHS = previous


def _render(data: dict, zh: bool, dark: bool) -> str:
    """Keep the original Borel 1 vector traces, including the measured error bars."""
    def tr(en, cn):
        return cn if zh else en

    lang = "zh" if zh else "en"
    t = live.T[lang]
    c = rf.THEMES["dark" if dark else "light"]
    bg, fg, muted, line = (c[k] for k in ("raised", "ink", "muted", "hairline"))
    accent = "#ffad77" if dark else "#b54616"
    old = ["#7d8892", "#1f66ad", "#345a3a"]
    colors = ["#7a858f", c["string_ink"], c["leaf"]] if dark else old
    u = data["update"]
    pts = data["evals"]
    last = 0
    for n, mean, low, high in pts:
        if not threshold(last) <= n <= u or not -3 <= low <= mean <= high <= 3:
            raise ValueError("invalid curve order or score")
        last = n
    when = t["updated"].format(when=live._when(data["time"], lang))
    title = tr("Borel 2, training now", "Borel 2 正在训练")
    parts = [f'<rect width="880" height="625" rx="3" fill="{bg}"/>']
    add = parts.append

    def label(value, x, y, style, color=fg, anchor="start"):
        add(rf.text(value, x, y, style, color, anchor))

    label(title, 32, 48, "headline")
    label(when, 848, 47, "unit", muted, "end")
    add(f'<path d="M32 68.5H848 M32 167.5H848" stroke="{line}"/>')
    fields = [(32, tr("Updates", "更新次数"), f"{u:,}"),
              (210, t["decisions"], f"{u * STEP:,}"),
              (454, tr("Learning samples", "有效学习样本"), f"{data['samples']:,}"),
              (696, tr("Latest save", "最新存档"), f"u{data['saved']:,}")]
    for x, name, val in fields:
        label(name, x, 103, "head", muted)
        label(val, x, 138, "value")
    label(t["strength"], 32, 205, "head")
    label(t["yaxis"], 32, 229, "axis", muted)
    for i, name in enumerate(["Sketch", "Lemma", "Theorem", "Borel 2"]):
        x = 44 + i * 209
        color = (colors + [accent])[i]
        add(rf.string(x, 267, 16, 1 if i < 3 else .5, color, seed=3 + i, up=True))
        label(name, x + 20, 273, "name", color)

    # The source at live@b410224 doubles every 83.5 pixels, with zero
    # at 460.8 and 109 pixels per level. Retain its measured intervals.
    bottom = min([-0.8] + [lo for _, _, lo, _ in pts])
    top = max([1.2] + [hi for _, _, _, hi in pts])
    step = .4 if top - bottom <= 2.8 else .8
    a, b = math.floor(bottom / step), math.ceil(top / step)
    scale = 218 / ((b - a) * step)

    def sy(v):
        return 310 + (b * step - v) * scale

    span = max(8, math.ceil(math.log2(max(1, u * STEP) / 62500000)))
    dx = 744 / span

    def sx(dec):
        return 76 + dx * math.log2(dec / 62500000)

    for i in range(a, b + 1):
        y = sy(i * step)
        if i:
            add(f'<path d="M76 {y}H820" stroke="{line}"/>')
        label(f"{step*i:+.1f}".replace("-", "−") if i else "0", 66, y + 4,
              "tick", muted if i else fg, "end")
    for i in range(span + 1):
        x = 76 + i * dx
        add(f'<path d="M{x} 310V528" stroke="{line}" opacity=".6"/>')
        label(live._fmt_tick(.0625 * 2**i), x, 550, "tick", muted, "middle")
    add(f'<path d="M76 {sy(0)}H820" stroke="{fg}" stroke-width="1.5"/>')
    label(t["decisions"] + tr(" (log scale)", "（对数坐标）"), 448, 581, "axis", muted, "middle")
    traces = "\n".join(TRACES.read_text().splitlines()[1:-1])
    for old_color, color in zip(old, colors):
        traces = traces.replace(old_color, color)
    add(f'<g transform="translate(76 {sy(0)}) scale({dx/83.5} {scale/109}) translate(-76 -460.8)">')
    add(traces)
    add('</g>')
    if pts:
        path = live._curve([(sx(n * STEP), sy(m)) for n, m, _, _ in pts])
        add(f'<path d="{path}" fill="none" stroke="{accent}" stroke-width="2.2"/>')
        for n, m, lo, hi in pts:
            x = sx(n * STEP)
            add(f'<path d="M{x} {sy(lo)}V{sy(hi)}" stroke="{accent}" stroke-width="1.5" opacity=".55"/>')
            add(f'<circle cx="{x}" cy="{sy(m)}" r="3.2" fill="{accent}"/>')
        add(f'<circle cx="{x}" cy="{sy(m)}" r="6.2" fill="none" stroke="{accent}" stroke-width="1.4"/>')
        status = f"u{n:,}   {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]".replace("-", "−")
    else:
        status = tr("First evaluation from u1,400", "首次评测从 u1,400 开始")
    label(status, 848, 205, "series", accent, "end")
    if data.get("evaluating"):
        label(tr("Evaluating ", "评测中 ") + f"u{data['evaluating']:,}", 848, 229, "axis", muted, "end")
    desc = " / ".join([when, *(f"{k} {v}" for _, k, v in fields), t["yaxis"], status])
    return rf.svg(880, 625, title, desc, parts)


def publish_files(data: dict, out: Path) -> None:
    for lang in ("en", "zh"):
        for theme in ("light", "dark"):
            svg = render(data, lang == "zh", theme == "dark")
            (out / f"training-{lang}-{theme}.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    publish_files(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
