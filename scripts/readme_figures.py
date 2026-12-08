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

STAMP = "2026-12-08b"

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
# Outline cache for machines without the fonts (scripts/live_figures.py):
# "style|size|weight|text" -> [width, path d at the origin]. GLYPHS set means
# read from it; RECORD set means write every outline drawn into it.
GLYPHS: dict[str, list] | None = None
RECORD: dict[str, list] | None = None


def _face(key: str) -> tuple[hb.Face, set[int]]:
    import uharfbuzz as hb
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
    "hero": ("serif", 112, 380, -0.025, 72),
    "tagline": ("sans", 20, 450, 0.0, None),
    "tier": ("serif", 24, 400, 0.0, 24),
    "param": ("mono500", 14, 500, 0.0, None),
    "headline": ("serif", 24, 440, -0.01, 24),
    "name": ("serif", 20, 440, 0.0, 20),
    "head": ("sans", 15, 500, 0.0, None),
    "big": ("serif", 58, 400, -0.015, 60),
    "num": ("serif", 46, 400, -0.01, 48),
    "unit": ("sans", 15, 450, 0.0, None),
    "axis": ("sans", 13, 500, 0.0, None),
    "tick": ("mono", 12, 400, 0.0, None),
    "series": ("sans", 14, 600, 0.0, None),
    "node": ("sans", 16, 600, 0.0, None),
    "entry": ("sans", 14, 500, 0.0, None),
    "value": ("serif", 20, 440, 0.0, 20),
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
    import uharfbuzz as hb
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


def _shape(s: str, style: str, sz: float, wt: float) -> list[float | str]:
    """Outline `s` at the origin with harfbuzz. Returns [width, path d]."""
    import uharfbuzz as hb
    from fontTools.pens.svgPathPen import SVGPathPen
    from fontTools.pens.transformPen import TransformPen
    fam, _, _, ls, opsz = STYLES[style]
    glyphs = []  # (font, gid, x offset px, y offset px, scale)
    pen_x = 0.0
    for key, run in _runs(s, fam):
        font = _font(key, sz, wt, opsz)
        scale = sz / font.face.upem
        buf = hb.Buffer()
        buf.add_str(run)
        buf.guess_segment_properties()
        hb.shape(font, buf, {"kern": True, "liga": True})
        for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
            glyphs.append((font, info.codepoint, pen_x + pos.x_offset * scale,
                           -pos.y_offset * scale, scale))
            pen_x += pos.x_advance * scale + ls * sz
    width = pen_x - (ls * sz if s else 0)
    pen = SVGPathPen(None, ntos=lambda v: f"{v:.2f}".rstrip("0").rstrip("."))
    for font, gid, gx, gy, scale in glyphs:
        font.draw_glyph_with_pen(gid, TransformPen(pen, (scale, 0, 0, -scale, gx, gy)))
    return [round(width, 2), pen.getCommands()]


def _key(s: str, style: str, sz: float, wt: float) -> str:
    return f"{style}|{sz:g}|{wt:g}|{s}"


def _outline(s: str, style: str, size: float | None, weight: float | None) -> tuple[float, list]:
    """Width and [(dx, path d)] pieces of `s` set in `style`, baseline at 0."""
    _, sz, wt, ls, _ = STYLES[style]
    sz = size or sz
    wt = weight or wt
    if style == "label":
        s = s.upper()
    if GLYPHS is None:
        out = _shape(s, style, sz, wt)
        if RECORD is not None:
            RECORD[_key(s, style, sz, wt)] = out
        return out[0], [(0.0, out[1])]
    hit = GLYPHS.get(_key(s, style, sz, wt))
    if hit:
        return hit[0], [(0.0, hit[1])]
    pieces, x = [], 0.0  # not cached whole: set it letter by letter (no kerning)
    for ch in s:
        w, d = GLYPHS[_key(ch, style, sz, wt)]
        if d:
            pieces.append((x, d))
        x += w + ls * sz
    return x - (ls * sz if s else 0), pieces


def text(s: str, x: float, y: float, style: str, fill: str, anchor: str = "start",
         size: float | None = None, weight: float | None = None) -> str:
    """Outline `s` with its baseline at y. Returns SVG <path> elements."""
    width, pieces = _outline(s, style, size, weight)
    x0 = x - (width / 2 if anchor == "middle" else width if anchor == "end" else 0)
    return "".join(f'<path fill="{fill}" transform="translate({x0 + dx:.2f} {y:.2f})" d="{d}"/>'
                   for dx, d in pieces if d)


def text_width(s: str, style: str, size: float | None = None, weight: float | None = None) -> float:
    return _outline(s, style, size, weight)[0]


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
        "banner_title": "Borel: Guandan, learned from self-play alone",
        "banner_desc": "Borel learns Guandan from self-play alone, in three sizes: Sketch, 6.9M parameters, "
                       "finished (one closed ring); Lemma, 43.3M, training (six bending arcs); Theorem, 92.2M, "
                       "training (thirteen open lines). One string stands for about 7M parameters.",
        "tagline": "Guandan, learned from self-play alone",
        "stats_title": "Borel 1 Sketch in four numbers",
        "stats_desc": "Borel 1 Sketch, 6.9M parameters, after 2.21B self-play decisions: +0.20 net levels per round "
                      "and 52.8% of rounds won against the strongest published Guandan agent; against our earlier "
                      "best checkpoint, 12 times less training and +0.15 net levels per round head-to-head.",
        "decisions": "2.21B decisions",
        "vs_ref": "Against the strongest published agent",
        "vs_old": "Against our earlier best",
        "units": ["net levels per round", "rounds won", "less training", "net levels per round"],
        "old_num": "12×",
        "prog_title": "Borel 1 Sketch overtakes the strongest published Guandan agent",
        "prog_desc": "Net levels per round against the strongest published Guandan agent, by self-play decisions "
                     "on a log scale. Borel 1 Sketch rises from −0.66 at 146M decisions to +0.20 at 2.21B. Our "
                     "earlier best line needed 12.8B decisions to reach −0.13, a level Borel 1 Sketch passed at 1.10B.",
        "yaxis": "Net levels per round",
        "xaxis": "Self-play decisions",
        "ref": "Strongest published agent",
        "old": "Earlier best",
        "gap": "12× less training",
        "loop_title": "The self-play loop",
        "loop_desc": "Training starts from random weights. Four seats play each other; the public moves and the "
                     "hidden hands feed a PPO update; past versions stay on as opponents. At play time the policy "
                     "plays directly or with optional search.",
        "loop": ["Four-seat self-play", ["Public moves", "and hidden hands"], "PPO update",
                 ["Past versions", "as opponents"]],
        "entry": "Random weights",
        "direct": "Plays directly",
        "search": "Optional search",
    },
    "zh": {
        "banner_title": "Borel：只靠自我博弈学会掼蛋",
        "banner_desc": "Borel 只靠自我博弈学会掼蛋，分三档：Sketch 6.9M 参数，已完成（一个闭合的环）；Lemma 43.3M，"
                       "训练中（六条弯起的弧）；Theorem 92.2M，训练中（十三条张开的线）。一根弦约代表 7M 参数。",
        "tagline": "只靠自我博弈，从零学会掼蛋",
        "stats_title": "Borel 1 Sketch 的四个数字",
        "stats_desc": "Borel 1 Sketch，6.9M 参数，22.1 亿次自我博弈决策：对公开最强的掼蛋 AI 每局净升 0.20 级、"
                      "单局胜率 52.8%；对此前最强版本，训练量只要十二分之一，正面对决每局净升 0.15 级。",
        "decisions": "22.1 亿次决策",
        "vs_ref": "对公开最强的掼蛋 AI",
        "vs_old": "对此前最强版本",
        "units": ["每局净升级", "单局胜率", "的训练量", "每局净升级"],
        "old_num": "1/12",
        "prog_title": "Borel 1 Sketch 超过了公开最强的掼蛋 AI",
        "prog_desc": "对公开最强掼蛋 AI 的每局净升级数，横轴是自我博弈决策数（对数坐标）。Borel 1 Sketch 从 146M 时的 "
                     "−0.66 升到 2.21B 时的 +0.20。此前最强的一条线要 12.8B 才到 −0.13，Borel 1 Sketch 在 1.10B 就超过了。",
        "yaxis": "每局净升级",
        "xaxis": "自我博弈决策数",
        "ref": "公开最强的掼蛋 AI",
        "old": "此前最强",
        "gap": "训练量少 12 倍",
        "loop_title": "自我博弈闭环",
        "loop_desc": "训练从随机权重开始。四家互相对打；公开出牌和隐藏手牌送进 PPO 更新；过去的版本留下来当对手。"
                     "对局时策略可以直接出牌，也可以加搜索。",
        "loop": ["四家自我博弈", ["公开出牌", "与隐藏手牌"], "PPO 更新", ["过去的版本", "留下当对手"]],
        "entry": "随机权重",
        "direct": "直接出牌",
        "search": "可选搜索",
    },
}

# Model ladder: (name, parameters, strings on the grid, stage, bend up)
LADDER = [("Sketch", "6.9M", 1, 1.0), ("Lemma", "43.3M", 6, 0.5), ("Theorem", "92.2M", 13, 0.06)]


def banner(lang: str) -> str:
    t = T[lang]
    c = THEMES["light"]
    W, H = 1200, 380
    ink = c["on_sky"]
    b = [f'<rect width="{W}" height="{H}" fill="{c["sky"]}"/>']
    b.append(text("Borel", 64, 204, "hero", ink))
    b.append(text(t["tagline"], 72, 252, "tagline", ink))
    # The ladder: one string is about 7M parameters; a closed ring is a finished model.
    for i, (name, params, n, stage) in enumerate(LADDER):
        cy = 128 + 70 * i
        b.append(text(name, 540, cy + 8, "tier", ink))
        b.append(text(params, 732, cy + 5, "param", ink, "end"))
        for k in range(n):
            b.append(string(768 + 29 * k, cy, 20, stage, ink, seed=17 * i + k * 5 + 3, w=2.0, up=True))
    return svg(W, H, t["banner_title"], t["banner_desc"], b)


def stats(lang: str, theme: str) -> str:
    t = T[lang]
    c = THEMES[theme]
    W, H = 880, 236
    b = [f'<rect width="{W}" height="{H}" rx="3" fill="{c["raised"]}"/>']
    b.append(string(42, 31, 16, 1.0, c["string"], seed=4, w=1.8))
    b.append(text("Borel 1 Sketch", 62, 38, "name", c["ink"]))
    b.append(text("6.9M", 62 + text_width("Borel 1 Sketch", "name") + 12, 37, "param", c["muted"]))
    b.append(text(t["decisions"], W - 32, 37, "unit", c["muted"], "end"))
    b.append(f'<rect x="32" y="58" width="{W - 64}" height="1" fill="{c["hairline"]}"/>')
    b.append(f'<rect x="460" y="80" width="1" height="132" fill="{c["hairline"]}"/>')
    b.append(text(t["vs_ref"], 32, 96, "head", c["string_ink"]))
    b.append(text(t["vs_old"], 492, 96, "head", c["muted"]))
    nums = [("+0.20", 32, "big", c["string_ink"]), ("52.8%", 256, "num", c["ink"]),
            (t["old_num"], 492, "num", c["ink"]), ("+0.15", 682, "num", c["ink"])]
    for (num, x, style, fill), unit in zip(nums, t["units"]):
        b.append(text(num, x, 166, style, fill))
        b.append(text(unit, x + 2, 196, "unit", c["ink"] if style == "big" else c["muted"]))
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
SKETCH = [(146.3, -0.655), (300.7, -0.411), (341.3, -0.359), (349.4, -0.348), (577.0, -0.219),
          (1097.0, -0.056), (1325, 0.019), (1690, 0.093), (1812, 0.124),
          (1877, 0.089), (2040, 0.113), (2210, 0.198), (2359.3, 0.200)]


def progress(lang: str, theme: str) -> str:
    t = T[lang]
    c = THEMES[theme]
    W, H = 880, 520
    X0, X1, Y0, Y1 = 76, 744, 112, 440
    YTOP, YBOT = 0.4, -2.2
    LMIN, LMAX = math.log10(100), math.log10(20000)

    def px(x: float) -> float:
        return X0 + (math.log10(x) - LMIN) / (LMAX - LMIN) * (X1 - X0)

    def py(y: float) -> float:
        return Y0 + (YTOP - y) / (YTOP - YBOT) * (Y1 - Y0)

    grey = "#7d8892" if theme == "light" else "#7a858f"
    blue = c["string_ink"]
    b = [f'<rect width="{W}" height="{H}" rx="3" fill="{c["raised"]}"/>']
    b.append(text(t["prog_title"], 32, 48, "headline", c["ink"]))
    b.append(text(t["yaxis"], X0, 92, "axis", c["muted"]))
    for y in (-0.5, -1.0, -1.5, -2.0):
        b.append(f'<rect x="{X0}" y="{py(y):.1f}" width="{X1 - X0}" height="1" fill="{c["hairline"]}"/>')
        b.append(text(f"{y:.1f}".replace("-", "−"), X0 - 10, py(y) + 4, "tick", c["muted"], "end"))
    for x, lab in ((100, "100M"), (300, "300M"), (1000, "1B"), (3000, "3B"), (10000, "10B")):
        b.append(f'<rect x="{px(x):.1f}" y="{Y0}" width="1" height="{Y1 - Y0}" fill="{c["hairline"]}" opacity=".6"/>')
        b.append(text(lab, px(x), Y1 + 24, "tick", c["muted"], "middle"))
    b.append(f'<rect x="{X0}" y="{Y1}" width="{X1 - X0}" height="1" fill="{c["muted"]}"/>')
    b.append(text(t["xaxis"], X1, Y1 + 56, "axis", c["muted"], "end"))
    z = py(0)
    b.append(f'<rect x="{X0}" y="{z - 0.75:.1f}" width="{X1 - X0}" height="1.5" fill="{c["ink"]}"/>')
    b.append(text("0", X0 - 10, z + 4, "tick", c["ink"], "end"))
    b.append(text(t["ref"], X0 + 8, z - 10, "axis", c["ink"]))
    # Borel 1 Sketch passed the earlier best's peak (-0.13 at 12.8B) at 1.10B.
    gy = py(-0.131)
    x_from, x_to = px(1097.0) + 10, px(12809.0) - 8
    b.append(f'<path d="M{x_to:.1f},{gy:.1f} H{x_from + 6:.1f}" stroke="{blue}" stroke-width="1.5" '
             f'stroke-dasharray="5 4" fill="none"/>')
    b.append(f'<path fill="{blue}" d="M{x_from:.1f},{gy:.1f} l8,-4.5 l0,9 z"/>')
    b.append(text(t["gap"], (x_from + x_to) / 2, gy + 24, "series", blue, "middle"))

    def line(points: list[tuple[float, float]], colour: str, w: float) -> None:
        d = " L".join(f"{px(x):.1f},{py(y):.1f}" for x, y in points)
        b.append(f'<path d="M{d}" fill="none" stroke="{colour}" stroke-width="{w}" '
                 'stroke-linejoin="round" stroke-linecap="round"/>')

    line(MAIN, grey, 1.8)
    b.append(f'<circle cx="{px(12809.0):.1f}" cy="{gy:.1f}" r="3" fill="{grey}"/>')
    b.append(text(t["old"], px(MAIN[-1][0]) + 10, py(MAIN[-1][1]) + 18, "series", grey))
    line(SKETCH, blue, 2.6)
    for x, y in SKETCH[:-1]:
        b.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="3.2" fill="{c["raised"]}" '
                 f'stroke="{blue}" stroke-width="1.5"/>')
    ex, ey = px(SKETCH[-1][0]), py(SKETCH[-1][1])
    b.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="7.5" fill="{c["raised"]}"/>')
    b.append(string(ex, ey, 13, 1.0, blue, seed=9, w=2.0))
    b.append(text("Borel 1 Sketch  +0.20", ex + 16, ey - 10, "series", blue))
    return svg(W, H, t["prog_title"], t["prog_desc"], b)


def _arrow(x: float, y: float, ang: float, fill: str, size: float = 8) -> str:
    """A small filled arrowhead pointing along `ang` (radians) with its tip at (x, y)."""
    ca, sa = math.cos(ang), math.sin(ang)
    bx, by = x - ca * size, y - sa * size
    return (f'<path fill="{fill}" d="M{x:.1f},{y:.1f} L{bx - sa * size * .55:.1f},{by + ca * size * .55:.1f} '
            f'L{bx + sa * size * .55:.1f},{by - ca * size * .55:.1f} Z"/>')


def loop(lang: str, theme: str) -> str:
    t = T[lang]
    c = THEMES[theme]
    W, H = 880, 440
    cx, cy, r = 340, 226, 118
    b = [f'<rect width="{W}" height="{H}" rx="3" fill="{c["raised"]}"/>']
    b.append(ring_path(cx, cy, r, c["string"], 2.4, seed=5, start=1.1))
    for ang in (-45, 45, 135, 225):  # clockwise chevrons
        a = math.radians(ang)
        x, y = cx + r * math.cos(a), cy + r * math.sin(a)
        tx, ty = -math.sin(a), math.cos(a)
        nx, ny = math.cos(a), math.sin(a)
        p1 = (x - tx * 9 + nx * 6, y - ty * 9 + ny * 6)
        p2 = (x - tx * 9 - nx * 6, y - ty * 9 - ny * 6)
        b.append(f'<path d="M{p1[0]:.1f},{p1[1]:.1f} L{x:.1f},{y:.1f} L{p2[0]:.1f},{p2[1]:.1f}" fill="none" '
                 f'stroke="{c["string"]}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>')
    # The table: the seat being trained holds a known hand; the other three are unseen.
    seats = [(cx, cy + 40, "own"), (cx, cy - 40, "partner"), (cx - 46, cy, "opp"), (cx + 46, cy, "opp")]
    for x, y, who in seats:
        wd, ht = (26, 16) if who != "opp" else (16, 26)
        if who == "own":
            b.append(f'<rect x="{x - wd / 2:.1f}" y="{y - ht / 2:.1f}" width="{wd}" height="{ht}" rx="2" '
                     f'fill="{c["string"]}"/>')
        else:
            stroke = c["string"] if who == "partner" else c["muted"]
            b.append(f'<rect x="{x - wd / 2:.1f}" y="{y - ht / 2:.1f}" width="{wd}" height="{ht}" rx="2" '
                     f'fill="none" stroke="{stroke}" stroke-width="1.6" stroke-dasharray="4 3"/>')
    top, right, bottom, left = t["loop"]
    b.append(text(top, cx, cy - r - 22, "node", c["ink"], "middle"))
    b.append(text(right[0], cx + r + 20, cy - 4, "node", c["ink"]))
    b.append(text(right[1], cx + r + 20, cy + 18, "node", c["ink"]))
    b.append(text(bottom, cx, cy + r + 36, "node", c["ink"], "middle"))
    b.append(text(left[0], cx - r - 20, cy - 4, "node", c["ink"], "end"))
    b.append(text(left[1], cx - r - 20, cy + 18, "node", c["ink"], "end"))
    # The only way in: random weights.
    a = math.radians(-135)
    tx, ty = cx + (r + 5) * math.cos(a), cy + (r + 5) * math.sin(a)
    ey = ty - 40
    b.append(text(t["entry"], tx - 52, ey + 5, "entry", c["muted"], "end"))
    b.append(open_line(tx - 44, ey, tx - 5, ty - 5, c["muted"], 1.8, seed=21))
    b.append(_arrow(tx, ty, math.atan2(ty - ey, 44), c["muted"]))
    # Play time, right of the divider: the policy plays directly or with search.
    b.append(f'<rect x="626" y="64" width="1" height="312" fill="{c["hairline"]}"/>')
    a = math.radians(-30)
    sx, sy = cx + (r + 4) * math.cos(a), cy + (r + 4) * math.sin(a)
    b.append(f'<path d="M{sx:.1f},{sy:.1f} H690" stroke="{c["string"]}" stroke-width="2" fill="none"/>')
    b.append(_arrow(698, sy, 0, c["string"]))
    b.append(text(t["direct"], 710, sy + 6, "node", c["ink"]))
    b.append(f'<path d="M650,{sy:.1f} C650,{sy + 80:.1f} 656,{sy + 118:.1f} 690,{sy + 118:.1f}" '
             f'stroke="{c["leaf"]}" stroke-width="1.8" stroke-dasharray="5 4" fill="none"/>')
    b.append(_arrow(698, sy + 118, 0, c["leaf"]))
    b.append(text(t["search"], 710, sy + 124, "node", c["leaf_ink"] if theme == "light" else c["leaf"]))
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
