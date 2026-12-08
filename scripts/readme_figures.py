"""Draw the README figures in the owner's design system (December 8, 2026).

Writes, into OUT_DIR, one SVG per figure, language and theme:

  banner-2026-12-08-{en,zh}.svg                 sky band, one theme
  stats-2026-12-08-{en,zh}-{light,dark}.svg      headline numbers
  progress-2026-12-08-{en,zh}-{light,dark}.svg   strength against training
  loop-2026-12-08-{en,zh}-{light,dark}.svg       the self-play loop

The README picks the theme with <picture> and prefers-color-scheme.

Design system: white, black and sky blue with tree green as the companion;
Newsreader for display and reading, Instrument Sans for interface text,
IBM Plex Mono for labels and numbers; the "string" (a short hand-drawn line
that closes into a ring) replaces the dot as the smallest graphic unit.

GitHub shows SVGs as images, which cannot load web fonts, so every piece of
text is converted to outlines here. That needs fontTools and uharfbuzz, which
are not project dependencies, and the font files:

  python -m venv /tmp/fontenv && /tmp/fontenv/bin/pip install fonttools uharfbuzz
  # From github.com/google/fonts (ofl/): Newsreader[opsz,wght].ttf,
  # InstrumentSans[wdth,wght].ttf, IBMPlexMono-Regular.ttf, IBMPlexMono-Medium.ttf,
  # NotoSerifSC[wght].ttf, NotoSansSC[wght].ttf
  /tmp/fontenv/bin/python scripts/readme_figures.py FONT_DIR docs/assets

The numbers are the tables of docs/reports/strength-summary-2026-11-29.md and,
for Borel 1 Sketch (the November 30 run), the greedy-fresh-u*.md reports
through docs/reports/greedy-fresh-u33728-2026-12-05.md.
GitHub caches images by name: give a changed figure a new file name.
"""
from __future__ import annotations

import math
import random
import sys
from html import escape
from pathlib import Path

import uharfbuzz as hb
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen

STAMP = "2026-12-08"

# ---------------------------------------------------------------- tokens

THEMES = {
    "light": {
        "paper": "#ffffff", "raised": "#f5f8fb", "sunk": "#eaf0f6",
        "ink": "#0b0c0d", "muted": "#56616b", "hairline": "#d9e1e8",
        "sky": "#7db4ea", "on_sky": "#0b0c0d", "string": "#3d86cf",
        "string_ink": "#1f66ad", "leaf": "#3f6b46", "leaf_ink": "#345a3a",
    },
    "dark": {
        "paper": "#0b0c0d", "raised": "#17191b", "sunk": "#000000",
        "ink": "#f4f6f8", "muted": "#9ba6b0", "hairline": "#2a2e32",
        "sky": "#7db4ea", "on_sky": "#0b0c0d", "string": "#8bbdee",
        "string_ink": "#9cc8f2", "leaf": "#7fae86", "leaf_ink": "#93bd99",
    },
}

# ---------------------------------------------------------------- type

FONT_FILES = {
    "serif": "Newsreader[opsz,wght].ttf",
    "sans": "InstrumentSans[wdth,wght].ttf",
    "mono": "IBMPlexMono-Regular.ttf",
    "mono500": "IBMPlexMono-Medium.ttf",
    "cjk_serif": "NotoSerifSC[wght].ttf",
    "cjk_sans": "NotoSansSC[wght].ttf",
}
_faces: dict[str, tuple[hb.Face, set[int]]] = {}
FONT_DIR = Path(".")


def _face(key: str) -> tuple[hb.Face, set[int]]:
    if key not in _faces:
        path = FONT_DIR / FONT_FILES[key]
        if not path.exists():  # GitHub raw downloads keep the brackets percent-encoded
            path = FONT_DIR / FONT_FILES[key].replace("[", "%5B").replace("]", "%5D")
        blob = hb.Blob.from_file_path(str(path))
        face = hb.Face(blob)
        _faces[key] = (face, set(face.unicodes))
    return _faces[key]


# Text styles from the design system: (family, size px, weight, letter spacing em, opsz).
STYLES = {
    "display_xl": ("serif", 92, 380, -0.02, 72),
    "display": ("serif", 44, 400, -0.015, 60),
    "headline": ("serif", 22, 440, -0.01, 24),
    "body_lg": ("serif", 21, 400, 0.0, 16),
    "loop_center": ("serif", 34, 400, -0.01, 36),
    "title": ("sans", 15, 600, 0.0, None),
    "ui": ("sans", 13, 450, 0.0, None),
    "caption": ("sans", 12.5, 450, 0.0, None),
    "value": ("sans", 12.5, 600, 0.0, None),
    "label": ("mono500", 11, 500, 0.08, None),
    "tick": ("mono", 11, 400, 0.0, None),
}
CJK = {"serif": "cjk_serif", "sans": "cjk_sans", "mono": "cjk_sans", "mono500": "cjk_sans"}


def _runs(s: str, fam: str) -> list[tuple[str, str]]:
    _, latin = _face(fam)
    out: list[tuple[str, str]] = []
    for ch in s:
        key = fam if (ord(ch) in latin or ch == " ") else CJK[fam]
        if out and out[-1][0] == key:
            out[-1] = (key, out[-1][1] + ch)
        else:
            out.append((key, ch))
    return out


def _font(key: str, size: float, weight: float, opsz: float | None) -> hb.Font:
    face, _ = _face(key)
    font = hb.Font(face)
    axes = {a.tag for a in face.axis_infos}
    var = {}
    if "wght" in axes:
        var["wght"] = weight
    if "opsz" in axes:
        var["opsz"] = opsz if opsz is not None else min(max(size, 6), 72)
    if "wdth" in axes:
        var["wdth"] = 100
    if var:
        font.set_variations(var)
    return font


def text(s: str, x: float, y: float, style: str, fill: str, anchor: str = "start",
         size: float | None = None, weight: float | None = None) -> str:
    """Outline `s` with its baseline at y. Returns an SVG <path>."""
    fam, sz, wt, ls, opsz = STYLES[style]
    sz = size or sz
    wt = weight or wt
    if style == "label":
        s = s.upper()
    glyphs = []  # (font, gid, x offset px, y offset px)
    pen_x = 0.0
    for key, run in _runs(s, fam):
        font = _font(key, sz, wt, opsz)
        upem = font.face.upem
        scale = sz / upem
        buf = hb.Buffer()
        buf.add_str(run)
        buf.guess_segment_properties()
        hb.shape(font, buf, {"kern": True, "liga": True})
        for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
            glyphs.append((font, info.codepoint, pen_x + pos.x_offset * scale,
                           -pos.y_offset * scale, scale))
            pen_x += pos.x_advance * scale + ls * sz
    width = pen_x - (ls * sz if s else 0)
    x0 = x - (width / 2 if anchor == "middle" else width if anchor == "end" else 0)
    pen = SVGPathPen(None, ntos=lambda v: f"{v:.1f}".rstrip("0").rstrip("."))
    for font, gid, gx, gy, scale in glyphs:
        tp = TransformPen(pen, (scale, 0, 0, -scale, x0 + gx, y + gy))
        font.draw_glyph_with_pen(gid, tp)
    d = pen.getCommands()
    return f'<path fill="{fill}" d="{d}"/>' if d else ""


def text_width(s: str, style: str, size: float | None = None) -> float:
    fam, sz, wt, ls, opsz = STYLES[style]
    sz = size or sz
    if style == "label":
        s = s.upper()
    w = 0.0
    for key, run in _runs(s, fam):
        font = _font(key, sz, wt, opsz)
        buf = hb.Buffer()
        buf.add_str(run)
        buf.guess_segment_properties()
        hb.shape(font, buf, {"kern": True})
        w += sum(p.x_advance for p in buf.glyph_positions) * sz / font.face.upem + ls * sz * len(run)
    return w - ls * sz


# ---------------------------------------------------------------- strings


def _stroke(pts: list[tuple[float, float]], w: float, taper: float = 0.25) -> str:
    """A pen stroke along pts: swells in the middle, lifts at both ends."""
    n = len(pts)
    left, right = [], []
    for i, (x, y) in enumerate(pts):
        a = pts[max(i - 1, 0)]
        b = pts[min(i + 1, n - 1)]
        dx, dy = b[0] - a[0], b[1] - a[1]
        ln = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / ln, dx / ln
        s = i / (n - 1)
        half = w / 2 * (taper + (1 - taper) * math.sin(math.pi * s) ** 0.6)
        left.append((x + nx * half, y + ny * half))
        right.append((x - nx * half, y - ny * half))
    ring = left + right[::-1]
    return "M" + " L".join(f"{px:.2f},{py:.2f}" for px, py in ring) + " Z"


def string(cx: float, cy: float, length: float, stage: float, fill: str, seed: int,
           w: float = 1.7, up: bool | None = None) -> str:
    """One string centred on (cx, cy).

    stage 0..1: below 0.2 a rippled open line, 0.2..0.8 an arc that bends
    up to a half-circle, from 0.8 a closed ring of diameter `length`.
    """
    rng = random.Random(seed)
    if up is None:
        up = rng.random() < 0.5
    sign = -1 if up else 1
    pts: list[tuple[float, float]] = []
    if stage >= 0.8:  # closed: a circle, finished a little past its start
        r = length / 2
        a0 = rng.uniform(0, 2 * math.pi)
        over = rng.uniform(0.28, 0.45)
        k = 72
        for i in range(k + 1):
            t = a0 + (2 * math.pi + over) * i / k
            rr = r * (1 + 0.025 * math.sin(3 * t + seed) + 0.04 * i / k)
            pts.append((cx + rr * math.cos(t), cy + rr * math.sin(t)))
        return f'<path fill="{fill}" d="{_stroke(pts, w, 0.15)}"/>'
    if stage < 0.2:  # open: a level line with a few small irregular ripples
        amp = length * 0.05 * (1 - stage / 0.2 * 0.6)
        f1, f2 = rng.uniform(1.4, 2.2), rng.uniform(2.8, 3.8)
        p1, p2 = rng.uniform(0, 6.3), rng.uniform(0, 6.3)
        k = 28
        for i in range(k + 1):
            s = i / k
            y = amp * (0.65 * math.sin(2 * math.pi * f1 * s + p1) + 0.35 * math.sin(2 * math.pi * f2 * s + p2))
            pts.append((cx - length / 2 + length * s, cy + y * math.sin(math.pi * s) ** 0.5))
        return f'<path fill="{fill}" d="{_stroke(pts, w)}"/>'
    theta = math.pi * (stage - 0.2) / 0.6  # bend: same chord, growing sagitta
    theta = max(theta, 0.05)
    r = length / (2 * math.sin(theta / 2))
    sag = r * (1 - math.cos(theta / 2))
    k = 32
    for i in range(k + 1):
        a = -theta / 2 + theta * i / k
        x = cx + r * math.sin(a)
        y = cy + sign * (r * math.cos(a) - r * math.cos(theta / 2) - sag / 2)
        pts.append((x, y))
    return f'<path fill="{fill}" d="{_stroke(pts, w)}"/>'


def ring_path(cx: float, cy: float, r: float, fill: str, w: float, seed: int,
              start: float = -2.2, over: float = 0.35) -> str:
    """A large hand-drawn ring (the self-play loop)."""
    pts = []
    k = 240
    for i in range(k + 1):
        t = start + (2 * math.pi + over) * i / k
        rr = r * (1 + 0.006 * math.sin(3 * t + seed) + 0.012 * i / k)
        pts.append((cx + rr * math.cos(t), cy + rr * math.sin(t)))
    return f'<path fill="{fill}" d="{_stroke(pts, w, 0.1)}"/>'


def open_line(x0: float, y0: float, x1: float, y1: float, fill: str, w: float, seed: int) -> str:
    rng = random.Random(seed)
    p1, p2 = rng.uniform(0, 6.3), rng.uniform(0, 6.3)
    L = math.hypot(x1 - x0, y1 - y0)
    nx, ny = -(y1 - y0) / L, (x1 - x0) / L
    pts = []
    k = 60
    for i in range(k + 1):
        s = i / k
        o = 2.2 * (0.6 * math.sin(2 * math.pi * 2.1 * s + p1) + 0.4 * math.sin(2 * math.pi * 3.7 * s + p2)) * math.sin(math.pi * s)
        pts.append((x0 + (x1 - x0) * s + nx * o, y0 + (y1 - y0) * s + ny * o))
    return f'<path fill="{fill}" d="{_stroke(pts, w)}"/>'


# ---------------------------------------------------------------- figures


def svg(w: int, h: int, title: str, desc: str, body: list[str]) -> str:
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        'role="img" aria-labelledby="t d">',
        f'<title id="t">{escape(title)}</title>',
        f'<desc id="d">{escape(desc)}</desc>',
        *[b for b in body if b],
        "</svg>",
    ]) + "\n"


T = {
    "en": {
        "banner_title": "Borel by GuanZero: learning Guandan by self-play",
        "banner_desc": "Borel, on the way to SGI: Super Guandan Intelligence. Thirteen columns of strings for "
                       "the levels 2 to A, open lines on the left closing into rings on the right.",
        "kicker": "GuanZero",
        "tagline": "On the way to SGI: Super Guandan Intelligence.",
        "tiers": "Sketch · Lemma · Theorem",
        "kind": "Self-play Transformer",
        "levels": "levels 2 to A",
        "stats_title": "Borel 1 Sketch, the 6.9M-parameter proof of concept",
        "stats_desc": "12x fewer self-play decisions than our earlier best checkpoint, and stronger than it; "
                      "+0.20 levels per round against the strongest published agent, up from -2.05; "
                      "52.8% of rounds won; +0.15 levels per round head-to-head against our earlier best.",
        "stats_head": "Borel 1 Sketch · 6.9M parameters · proof of concept",
        "stats": [
            ("12×", ["fewer self-play decisions", "than our earlier best,", "and stronger than it"]),
            ("+0.20", ["levels per round against", "the strongest published", "agent, up from −2.05"]),
            ("52.8%", ["of rounds won against", "the strongest published", "agent, no search"]),
            ("+0.15", ["levels per round", "head-to-head against", "our earlier best"]),
        ],
        "prog_title": "Against the strongest published Guandan agent",
        "prog_sub": "Net levels per round on duplicate deals · policy alone, no search · log scale",
        "prog_desc": "Net levels per round against self-play decisions on a logarithmic axis. Main line: -2.05 at 172M "
                     "to -0.13 at 12.8B. Wider decision network: -2.29 at 33M to -0.48 at 2.33B. New recipe: -0.99 at "
                     "33M to -0.28 at 479M. Borel 1 Sketch: -0.66 at 146M, -0.06 at 1.10B, +0.20 at 2.21B and 2.36B; "
                     "each doubling of training added 0.16 to 0.28 levels.",
        "legend": ["Borel 1 Sketch", "new recipe (Nov 27)", "wider decision network", "main line"],
        "equal": "equal strength",
        "gap": "12× less training",
        "xaxis": "self-play decisions",
        "doubling": "Borel 1 Sketch: each doubling of training added +0.16 to +0.28 levels",
        "loop_title": "The self-play loop",
        "loop_desc": "Four seats play on the C++20 rules engine; game records feed a PPO update of the policy and "
                     "auxiliary heads; new versions join the snapshot pool of opponents; test-time search uses "
                     "the same policy at play time.",
        "center": "self-play",
        "center_sub": "from random weights, no human games",
        "nodes": [
            ("1", "Self-play", "four seats on the C++20 rules engine"),
            ("2", "Game records", "every move, reward and hidden hand"),
            ("3", "PPO update", "policy and auxiliary heads"),
            ("4", "Snapshot pool", "past versions become opponents"),
        ],
        "side": ("At play time", "Test-time search", "the same policy looks ahead"),
    },
    "zh": {
        "banner_title": "GuanZero 的 Borel：靠自我博弈学会掼蛋",
        "banner_desc": "Borel，通往 SGI（超级掼蛋智能）的路上。十三列弦对应 2 到 A 的级数，左边是张开的线，往右逐渐闭合成环。",
        "kicker": "GuanZero · 掼蛋",
        "tagline": "通往 SGI 的路上：超级掼蛋智能。",
        "tiers": "Sketch · Lemma · Theorem",
        "kind": "自我博弈 Transformer",
        "levels": "级数 2 到 A",
        "stats_title": "Borel 1 Sketch：6.9M 参数的概念验证模型",
        "stats_desc": "自我博弈决策量只有此前最强版本的十二分之一，且更强；对公开最强的掼蛋 AI 每局 +0.20 级（此前 −2.05）；"
                      "胜率 52.8%；与此前最强版本正面对决每局 +0.15 级。",
        "stats_head": "Borel 1 Sketch · 6.9M 参数 · 概念验证",
        "stats": [
            ("12×", ["自我博弈决策量", "只有此前最强版本的 1/12，", "而且更强"]),
            ("+0.20", ["对公开最强的掼蛋 AI", "每局净升级数，", "此前为 −2.05"]),
            ("52.8%", ["对公开最强的掼蛋 AI", "的单局胜率，", "不用搜索"]),
            ("+0.15", ["与此前最强版本", "正面对决的", "每局净升级数"]),
        ],
        "prog_title": "对公开最强的掼蛋 AI",
        "prog_sub": "复式发牌的每局净升级数 · 只用策略，不搜索 · 对数坐标",
        "prog_desc": "每局净升级数随自我博弈决策数（对数坐标）的变化。主线：172M 时 −2.05，12.8B 时 −0.13。加宽决策网络："
                     "33M 时 −2.29，2.33B 时 −0.48。新配方：33M 时 −0.99，479M 时 −0.28。Borel 1 Sketch：146M 时 −0.66，"
                     "1.10B 时 −0.06，2.21B 和 2.36B 时 +0.20；训练量每翻一倍提升 0.16 到 0.28 级。",
        "legend": ["Borel 1 Sketch", "新配方（11 月 27 日）", "加宽决策网络", "主线"],
        "equal": "实力相当",
        "gap": "训练量少 12 倍",
        "xaxis": "自我博弈决策数",
        "doubling": "Borel 1 Sketch：训练量每翻一倍，提升 0.16 到 0.28 级",
        "loop_title": "自我博弈闭环",
        "loop_desc": "四个座位在 C++20 规则引擎上对局；对局记录送入 PPO，更新策略和辅助预测头；新版本进入历史快照池充当对手；"
                     "对局时可选的搜索复用同一个策略。",
        "center": "自我博弈",
        "center_sub": "从随机权重开始，不用人类对局",
        "nodes": [
            ("1", "自我博弈", "四个座位在 C++20 规则引擎上对局"),
            ("2", "对局记录", "每一步、奖励和隐藏手牌"),
            ("3", "PPO 更新", "策略和辅助预测头"),
            ("4", "快照池", "过去的版本成为对手"),
        ],
        "side": ("对局时", "搜索", "同一个策略向前推演"),
    },
}

RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]


def banner(lang: str) -> str:
    t = T[lang]
    c = THEMES["light"]
    W, H = 1200, 380
    ink = c["on_sky"]
    b = [f'<rect width="{W}" height="{H}" fill="{c["sky"]}"/>']
    b.append(text(t["kicker"], 72, 92, "label", ink, size=13))
    b.append(text("Borel", 66, 188, "display_xl", ink))
    b.append(text(t["tagline"], 72, 240, "body_lg", ink))
    b.append(text(t["tiers"], 72, 306, "label", ink, size=12))
    b.append(text(t["kind"], 72, 326, "label", ink, size=12))
    # The field: 13 columns (levels 2..A) of strings closing left to right.
    pitch, L = 37, 25
    x0 = W - 72 - pitch * 12
    rows = [118, 160, 202, 244]
    rng = random.Random(7)
    for ci in range(13):
        for ri, y in enumerate(rows):
            p = ci / 12 + (ri - 1.5) * 0.045 + rng.uniform(-0.03, 0.03)
            stage = min(max(p, 0.0), 1.0)
            b.append(string(x0 + ci * pitch, y, L, stage, ink, seed=ci * 31 + ri * 7 + 3, w=1.8))
    for ci, r in enumerate(RANKS):
        b.append(text(r, x0 + ci * pitch, 300, "tick", ink, "middle", size=12))
    b.append(text(t["levels"], x0 + 12 * pitch + 6, 326, "label", ink, "end", size=11))
    return svg(W, H, t["banner_title"], t["banner_desc"], b)


def stats(lang: str, theme: str) -> str:
    t = T[lang]
    c = THEMES[theme]
    W, H = 880, 214
    b = [f'<rect width="{W}" height="{H}" rx="3" fill="{c["raised"]}"/>']
    b.append(text(t["stats_head"], 32, 40, "label", c["string_ink"]))
    b.append(f'<rect x="32" y="56" width="{W - 64}" height="1" fill="{c["hairline"]}"/>')
    col = (W - 64) / 4
    for i, (num, lines) in enumerate(t["stats"]):
        x = 32 + col * i + 4 + (12 if i else 0)
        b.append(text(num, x, 118, "display", c["ink"]))
        for j, ln in enumerate(lines):
            b.append(text(ln, x, 146 + j * 18, "caption", c["muted"]))
        if i:
            b.append(f'<rect x="{32 + col * i:.1f}" y="80" width="1" height="104" fill="{c["hairline"]}"/>')
    return svg(W, H, t["stats_title"], t["stats_desc"], b)


# (self-play decisions in millions, net levels per round)
MAIN = [
    (171.9, -2.045), (203, -2.009), (232, -2.006), (258, -1.992), (283, -1.989),
    (305, -1.962), (321.3, -1.957), (431, -1.905), (528, -1.791), (654.6, -1.729),
    (989.2, -1.558), (1328.0, -1.356), (1828.5, -1.151), (2332.3, -0.869),
    (2836.1, -0.665), (3331.8, -0.546), (3835.7, -0.497), (4331.4, -0.425),
    (4835.2, -0.334), (5331, -0.376), (5690, -0.312), (6501.2, -0.257),
    (7287.7, -0.256), (8525, -0.188), (10174.3, -0.196), (12067.8, -0.204),
    (12809.0, -0.131), (15400.5, -0.154),
]
WIDE = [(32.5, -2.294), (260, -1.923), (1300, -1.009), (1734, -0.766), (2332, -0.476)]
NEW = [(32.5, -0.993), (300.7, -0.440), (354.2, -0.331), (479.5, -0.276)]
SKETCH = [(146.3, -0.655), (300.7, -0.411), (341.3, -0.359), (349.4, -0.348), (577.0, -0.219),
          (1097.0, -0.056), (1325, 0.019), (1690, 0.093), (1812, 0.124),
          (1877, 0.089), (2040, 0.113), (2210, 0.198), (2359.3, 0.200)]


def progress(lang: str, theme: str) -> str:
    t = T[lang]
    c = THEMES[theme]
    W, H = 880, 590
    X0, X1, Y0, Y1 = 84, 836, 150, 520
    YTOP, YBOT = 0.35, -2.45
    LMIN, LMAX = math.log10(20), math.log10(22000)

    def px(x: float) -> float:
        return X0 + (math.log10(x) - LMIN) / (LMAX - LMIN) * (X1 - X0)

    def py(y: float) -> float:
        return Y0 + (YTOP - y) / (YTOP - YBOT) * (Y1 - Y0)

    # Colours: Borel 1 Sketch leads in deep blue; older runs recede.
    if theme == "light":
        col = {"s": c["string_ink"], "n": c["leaf"], "w": "#7d8892", "m": "#7d8892"}
    else:
        col = {"s": c["string_ink"], "n": c["leaf"], "w": "#7a858f", "m": "#7a858f"}
    dashes = {"w": "5 4"}  # the two older runs share a grey; the wider network is dashed
    width = {"s": 2.6, "n": 1.8, "w": 1.8, "m": 1.8}
    b = [f'<rect width="{W}" height="{H}" rx="3" fill="{c["raised"]}"/>']
    b.append(text(t["prog_title"], 32, 46, "headline", c["ink"]))
    b.append(text(t["prog_sub"], 32, 70, "caption", c["muted"]))
    lx = 32
    for key, name in zip("snwm", t["legend"]):
        b.append(f'<path d="M{lx},97 h24" stroke="{col[key]}" stroke-width="{width[key]}" '
                 f'stroke-dasharray="{dashes.get(key, "none")}"/>')
        b.append(text(name, lx + 30, 101, "ui", c["ink"] if key == "s" else c["muted"]))
        lx += 30 + text_width(name, "ui") + 28
    for y in (-0.5, -1.0, -1.5, -2.0):
        b.append(f'<rect x="{X0}" y="{py(y):.1f}" width="{X1 - X0}" height="1" fill="{c["hairline"]}"/>')
        b.append(text(f"{y:.1f}".replace("-", "−"), X0 - 10, py(y) + 4, "tick", c["muted"], "end"))
    for x, lab in ((30, "30M"), (100, "100M"), (300, "300M"), (1000, "1B"), (3000, "3B"), (10000, "10B")):
        b.append(f'<rect x="{px(x):.1f}" y="{Y0}" width="1" height="{Y1 - Y0}" fill="{c["hairline"]}" opacity=".6"/>')
        b.append(text(lab, px(x), Y1 + 22, "tick", c["muted"], "middle"))
    b.append(f'<rect x="{X0}" y="{Y1}" width="{X1 - X0}" height="1" fill="{c["muted"]}"/>')
    b.append(text(t["xaxis"], X1, Y1 + 50, "ui", c["muted"], "end"))
    z = py(0)
    b.append(f'<rect x="{X0}" y="{z - 0.75:.1f}" width="{X1 - X0}" height="1.5" fill="{c["ink"]}"/>')
    b.append(text("0", X0 - 10, z + 4, "tick", c["ink"], "end"))
    b.append(text(t["equal"], X0 + 8, z + 18, "ui", c["muted"]))
    # u16740 (1.10B) beat the main line's best u195450 (12.8B) head-to-head.
    gy = py(-0.131)
    x_from, x_to = px(1097.0) + 8, px(12809.0) - 10
    dash = "".join(f'<rect x="{x:.1f}" y="{gy - 0.75:.1f}" width="5" height="1.5" fill="{col["s"]}"/>'
                   for x in [x_from + i * 9 for i in range(int((x_to - x_from - 6) // 9))])
    b.append(dash)
    b.append(f'<path fill="{col["s"]}" d="M{x_to + 2:.1f},{gy:.1f} l-8,-4.5 l0,9 z"/>')
    b.append(text(t["gap"], px(2300), gy + 22, "value", col["s"], "middle"))

    def series(points: list[tuple[float, float]], key: str) -> None:
        d = " L".join(f"{px(x):.1f},{py(y):.1f}" for x, y in points)
        b.append(f'<path d="M{d}" fill="none" stroke="{col[key]}" stroke-width="{width[key]}" '
                 f'stroke-dasharray="{dashes.get(key, "none")}" stroke-linejoin="round" stroke-linecap="round"/>')
        r = 3.6 if key == "s" else 3.0
        for i, (x, y) in enumerate(points):  # points are small closed strings
            b.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="{r}" fill="{c["raised"]}" '
                     f'stroke="{col[key]}" stroke-width="{1.6 if key == "s" else 1.3}"/>')

    series(MAIN, "m")
    series(WIDE, "w")
    series(NEW, "n")
    series(SKETCH, "s")

    def lab(x: float, y: float, dx: float, dy: float, s: str, key: str, anchor: str = "start") -> None:
        b.append(text(s, px(x) + dx, py(y) + dy, "value", c["muted"] if key in "mw" else col[key], anchor))

    lab(*SKETCH[-1], 10, -8, "+0.20", "s")
    lab(*SKETCH[0], 6, 22, "−0.66", "s")
    lab(*NEW[0], 0, -12, "−0.99", "n", "middle")
    lab(*NEW[-1], 0, 22, "−0.28", "n", "middle")
    lab(*WIDE[-1], 10, 5, "−0.48", "w")
    lab(*WIDE[0], -10, 4, "−2.29", "w", "end")
    lab(*MAIN[0], 0, 22, "−2.05", "m", "middle")
    lab(12809.0, -0.131, 0, 24, "−0.13", "m", "middle")
    b.append(text(t["doubling"], px(24), Y0 - 14, "value", col["s"]))
    return svg(W, H, t["prog_title"], t["prog_desc"], b)


def loop(lang: str, theme: str) -> str:
    t = T[lang]
    c = THEMES[theme]
    W, H = 880, 440
    cx, cy, r = 440, 232, 140
    b = [f'<rect width="{W}" height="{H}" rx="3" fill="{c["raised"]}"/>']
    b.append(ring_path(cx, cy, r, c["string"], 2.4, seed=5))
    # Direction marks: small chevrons, clockwise, between the nodes.
    for ang in (-45, 45, 135, 225):
        a = math.radians(ang)
        x, y = cx + r * math.cos(a), cy + r * math.sin(a)
        tx, ty = -math.sin(a), math.cos(a)  # clockwise tangent
        nx, ny = math.cos(a), math.sin(a)
        p1 = (x - tx * 9 + nx * 6, y - ty * 9 + ny * 6)
        p2 = (x - tx * 9 - nx * 6, y - ty * 9 - ny * 6)
        b.append(f'<path d="M{p1[0]:.1f},{p1[1]:.1f} L{x:.1f},{y:.1f} L{p2[0]:.1f},{p2[1]:.1f}" fill="none" '
                 f'stroke="{c["string"]}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>')
    b.append(text(t["center"], cx, cy + 6, "loop_center", c["ink"], "middle"))
    b.append(text(t["center_sub"], cx, cy + 32, "caption", c["muted"], "middle"))
    # North and south sit on the ring; east and west sit just outside it.
    for i, (num, head, sub) in enumerate(t["nodes"]):
        w = max(text_width(head, "title"), text_width(sub, "caption")) + 36
        if i == 0:
            x, y = cx, cy - r
        elif i == 2:
            x, y = cx, cy + r
        elif i == 1:
            x, y = cx + r + 18 + w / 2, cy
            b.append(f'<rect x="{cx + r:.1f}" y="{cy - 0.75}" width="18" height="1.5" fill="{c["string"]}"/>')
        else:
            x, y = cx - r - 18 - w / 2, cy
            b.append(f'<rect x="{cx - r - 18:.1f}" y="{cy - 0.75}" width="18" height="1.5" fill="{c["string"]}"/>')
        b.append(f'<rect x="{x - w / 2:.1f}" y="{y - 31}" width="{w:.1f}" height="62" rx="3" '
                 f'fill="{c["paper"]}" stroke="{c["hairline"]}"/>')
        b.append(text(num, x - w / 2 + 12, y - 12, "label", c["string_ink"], size=10))
        b.append(text(head, x, y - 2, "title", c["ink"], "middle"))
        b.append(text(sub, x, y + 18, "caption", c["muted"], "middle"))
    # Test-time search: off the loop, joined by an open string.
    sx, sy = 742, 74
    kick, head, sub = t["side"]
    w = max(text_width(head, "title"), text_width(sub, "caption")) + 36
    b.append(open_line(cx + 120, cy - r + 6, sx - w / 2 - 6, sy + 6, c["leaf"], 1.8, seed=11))
    b.append(f'<rect x="{sx - w / 2:.1f}" y="{sy - 38}" width="{w:.1f}" height="76" rx="3" '
             f'fill="{c["paper"]}" stroke="{c["hairline"]}"/>')
    b.append(text(kick, sx, sy - 16, "label", c["leaf_ink"], "middle", size=10))
    b.append(text(head, sx, sy + 6, "title", c["ink"], "middle"))
    b.append(text(sub, sx, sy + 26, "caption", c["muted"], "middle"))
    return svg(W, H, t["loop_title"], t["loop_desc"], b)


def main() -> None:
    global FONT_DIR
    if len(sys.argv) != 3:
        sys.exit("usage: readme_figures.py FONT_DIR OUT_DIR")
    FONT_DIR = Path(sys.argv[1])
    out = Path(sys.argv[2])
    files = {}
    for lang in ("en", "zh"):
        files[f"banner-{STAMP}-{lang}.svg"] = banner(lang)
        for theme in ("light", "dark"):
            files[f"stats-{STAMP}-{lang}-{theme}.svg"] = stats(lang, theme)
            files[f"progress-{STAMP}-{lang}-{theme}.svg"] = progress(lang, theme)
            files[f"loop-{STAMP}-{lang}-{theme}.svg"] = loop(lang, theme)
    for name, body in files.items():
        (out / name).write_text(body, encoding="utf-8")
        print(f"{name}  {len(body) // 1024} KB")


if __name__ == "__main__":
    main()
