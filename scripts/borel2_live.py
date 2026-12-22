"""Render the public curve from counters and completed standard DanLM evaluations."""
from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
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
    names = ["Sketch", "Lemma", "Theorem", "Borel 2"]
    widths = [1.4, 2, 2, 2.9]
    radii = [2.4, 3.8, 2.6, 3.4]
    dash = ' stroke-dasharray="5 5"'
    for i, name in enumerate(names):
        x = 44 + i * 209
        color = (colors + [accent])[i]
        add(f'<path d="M{x-12} 267h26" stroke="{color}" stroke-width="{widths[i]}"'
            f'{dash if i == 1 else ""}/>')
        add(f'<circle cx="{x+1}" cy="267" r="{radii[i]}" fill="{bg if i == 1 else color}" '
            f'stroke="{color}" stroke-width="{1.5 if i == 1 else 0}"/>')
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
    dx = 640 / span

    def sx(dec):
        return 76 + dx * math.log2(dec / 62500000)

    for i in range(a, b + 1):
        y = sy(i * step)
        if i:
            add(f'<path d="M76 {y}H716" stroke="{line}"/>')
        label(f"{step*i:+.1f}".replace("-", "−") if i else "0", 66, y + 4,
              "tick", muted if i else fg, "end")
    for i in range(span + 1):
        x = 76 + i * dx
        add(f'<path d="M{x} 310V528" stroke="{line}" opacity=".6"/>')
        label(live._fmt_tick(.0625 * 2**i), x, 550, "tick", muted, "middle")
    add(f'<path d="M76 {sy(0)}H716" stroke="{fg}" stroke-width="1.5"/>')
    label(t["decisions"] + tr(" (log scale)", "（对数坐标）"), 396, 581, "axis", muted, "middle")
    # Paint the dashed line over the solid one. Green dots remain visible
    # through the blue rings even at exactly coincident observations.
    layers = [[], [], []]
    green_dots = []
    ends = []
    for node in ET.parse(TRACES).getroot():
        kind = node.tag.split("}")[-1]
        node.tag = kind
        key = "stroke" if "stroke" in node.attrib else "fill"
        i = old.index(node.attrib[key])
        node.set(key, colors[i])
        if kind == "path":
            node.set("stroke-width", str(widths[i]))
            if i == 1:
                node.set("stroke-dasharray", "5 5")
            # The original paths retain hundredths of a pixel, enough for
            # the two-decimal scores displayed on the source chart.
            px, py = map(float, node.attrib["d"].split()[-1].split(","))
            ends.append((76 + (px - 76) * dx / 83.5, (460.8 - py) / 109, i))
        elif kind == "circle" and key == "fill":
            node.set("r", str(radii[i]))
            if i == 1:
                node.attrib.update({"fill": bg, "stroke": colors[i], "stroke-width": "1.5"})
            elif i == 2:
                green_dots.append(ET.tostring(node, encoding="unicode"))
                continue
        layers[i].append(ET.tostring(node, encoding="unicode"))
    add(f'<g transform="translate(76 {sy(0)}) scale({dx/83.5} {scale/109}) translate(-76 -460.8)">')
    for i in (0, 2, 1):
        add(f'<g id="{names[i]}">')
        parts.extend(layers[i])
        add('</g>')
    add('<g id="Theorem-points">')
    parts.extend(green_dots)
    add('</g></g>')
    if pts:
        path = live._curve([(sx(n * STEP), sy(m)) for n, m, _, _ in pts])
        add(f'<path d="{path}" fill="none" stroke="{accent}" stroke-width="{widths[3]}"/>')
        for n, m, lo, hi in pts:
            x = sx(n * STEP)
            add(f'<path d="M{x} {sy(lo)}V{sy(hi)}" stroke="{accent}" stroke-width="1.5" opacity=".55"/>')
            add(f'<circle cx="{x}" cy="{sy(m)}" r="{radii[3]}" fill="{accent}"/>')
        add(f'<circle cx="{x}" cy="{sy(m)}" r="6.2" fill="none" stroke="{accent}" stroke-width="1.4"/>')
        ends.append((x, m, 3))
        status = f"u{n:,}   {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]".replace("-", "−")
    else:
        status = tr("First evaluation from u1,400", "首次评测从 u1,400 开始")
    label(status, 848, 205, "series", accent, "end")
    if data.get("evaluating"):
        label(tr("Evaluating ", "评测中 ") + f"u{data['evaluating']:,}", 848, 229, "axis", muted, "end")
    # Stagger labels in the right margin without moving the measurements.
    captions = []
    previous_y = 290
    for j, (x, score, i) in enumerate(sorted(ends, key=lambda end: -end[1])):
        y = sy(score)
        row = min(max(previous_y + 21, y), 526 - 21 * (len(ends) - j - 1))
        previous_y = row
        color = (colors + [accent])[i]
        caption = f"{names[i]} {score:+.2f}".replace("-", "−")
        captions.append(caption)
        add(f'<path d="M{x+10:.1f} {y:.1f}L{x+24:.1f} {row:.1f}H735" '
            f'fill="none" stroke="{color}" stroke-width="1" opacity=".55"/>')
        label(caption, 742, row + 5, "series", color)
    desc = " / ".join([when, *captions, *(f"{k} {v}" for _, k, v in fields), t["yaxis"], status])
    return rf.svg(880, 625, title, desc, parts)


def publish_files(data: dict, out: Path) -> None:
    for lang in ("en", "zh"):
        for theme in ("light", "dark"):
            svg = render(data, lang == "zh", theme == "dark")
            (out / f"training-{lang}-{theme}.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    publish_files(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
