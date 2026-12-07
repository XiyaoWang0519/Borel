"""Draw docs/assets/progress-log-2026-12-07.svg, the README strength chart.

The x axis is logarithmic: progress is judged per doubling of training.

The numbers are the tables of docs/reports/strength-summary-2026-11-29.md and,
for the November 30 run, the greedy-fresh-u*.md reports through
docs/reports/greedy-fresh-u33728-2026-12-05.md.
GitHub caches images by name: give a changed chart a new file name.
"""
from __future__ import annotations

import math
import sys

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
NOV30 = [(146.3, -0.655), (300.7, -0.411), (341.3, -0.359), (349.4, -0.348), (577.0, -0.219),
         (1097.0, -0.056), (1325, 0.019), (1690, 0.093), (1812, 0.124),
         (1877, 0.089), (2040, 0.113), (2210, 0.198), (2359.3, 0.200)]

X0, X1, Y0, Y1 = 76, 820, 110, 500
YTOP, YBOT = 0.35, -2.45  # values at the top and bottom of the plot
LMIN, LMAX = math.log10(20), math.log10(22000)  # x range in millions, log scale


def px(x: float) -> float:
    return X0 + (math.log10(x) - LMIN) / (LMAX - LMIN) * (X1 - X0)


def py(y: float) -> float:
    return Y0 + (YTOP - y) / (YTOP - YBOT) * (Y1 - Y0)


def series(points: list[tuple[float, float]], cls: str) -> list[str]:
    path = " L".join(f"{px(x):.1f},{py(y):.1f}" for x, y in points)
    out = [f'<path class="ln {cls}" d="M{path}"/>']
    out += [f'<circle class="dot {cls}f" cx="{px(x):.1f}" cy="{py(y):.1f}" r="3.5"/>' for x, y in points]
    return out


def label(x: float, y: float, dx: float, dy: float, text: str, anchor: str = "start",
          cls: str = "ink", weight: int = 600, size: float = 12.5) -> str:
    return (f'<text class="{cls}" x="{px(x) + dx:.1f}" y="{py(y) + dy:.1f}" font-size="{size}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{text}</text>')


def main() -> None:
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 574" width="880" height="574" role="img" aria-labelledby="t d">',
        '<title id="t">GuanZero against the strongest published Guandan agent</title>',
        '<desc id="d">Net levels per round on duplicate deals, 0 is equal strength, against self-play decisions on a logarithmic axis. '
        'Main line: −2.05 at 172M to −0.13 at 12.8B and −0.15 at 15.4B. Wider decision network: −2.29 at 33M to −0.48 at 2.33B. '
        'New recipe: −0.99 at 33M, −0.44 at 301M, −0.33 at 354M and −0.28 at 479M. '
        'November 30 run: −0.66 at 146M, −0.22 at 577M, −0.06 at 1.10B, +0.09 at 1.69B, +0.20 at 2.21B and 2.36B; '
        'each doubling of training added 0.16 to 0.28 levels.</desc>',
        '<style>.bg{fill:#fbf8f3}.ink{fill:#1d1a16}.ink2{fill:#5b5650}.mute{fill:#8a847b}'
        '.grid{stroke:#e7e1d7;stroke-width:1}.axis{stroke:#bdb5a8;stroke-width:1}.ref{stroke:#5b5650;stroke-width:1.5}'
        '.ln{stroke-width:2.25;fill:none;stroke-linejoin:round;stroke-linecap:round}'
        '.a{stroke:#8a847b}.af{fill:#8a847b}.b{stroke:#2f5f9e}.bf{fill:#2f5f9e}.c{stroke:#d9967f}.cf{fill:#d9967f}.d{stroke:#c0392b}.df{fill:#c0392b}'
        '.gap{stroke:#c0392b;stroke-width:1.5;stroke-dasharray:4 4}.dot{stroke:#fbf8f3;stroke-width:1.5}'
        'text{font-family:ui-sans-serif,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif}'
        '.serif{font-family:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif}</style>',
        '<rect class="bg" width="880" height="574" rx="14"/>',
        f'<text class="ink serif" x="{X0}" y="34" font-size="19">Against the strongest published Guandan agent</text>',
        f'<text class="ink2" x="{X0}" y="54" font-size="12.5">Net levels per round on duplicate deals · policy alone, no search · each tick to the right is about 3× more training</text>',
    ]
    for x, cls, name in ((76, "d", "November 30 run"), (236, "c", "new recipe (November 27)"),
                         (446, "b", "wider decision network"), (646, "a", "main line")):
        s.append(f'<line class="ln {cls}" x1="{x}" x2="{x + 26}" y1="80" y2="80"/>'
                 f'<circle class="dot {cls}f" cx="{x + 13}" cy="80" r="4"/>'
                 f'<text class="ink2" x="{x + 34}" y="84" font-size="12">{name}</text>')
    for y in (-0.5, -1.0, -1.5, -2.0):  # 0 is drawn below as the reference line
        s.append(f'<line class="grid" x1="{X0}" x2="{X1}" y1="{py(y):.1f}" y2="{py(y):.1f}"/>'
                 f'<text class="mute" x="{X0 - 10}" y="{py(y) + 4:.1f}" font-size="11.5" text-anchor="end">{y:.1f}</text>'.replace(">-", ">−"))
    z = py(0)
    s.append(f'<line class="ref" x1="{X0}" x2="{X1}" y1="{z:.1f}" y2="{z:.1f}"/>'
             f'<text class="mute" x="{X0 - 10}" y="{z + 4:.1f}" font-size="11.5" text-anchor="end">0</text>'
             f'<text class="ink2" x="{X0 + 8}" y="{z + 17:.1f}" font-size="12">equal strength</text>')
    # u16740 (1.10B) beat the main line's best u195450 (12.8B) head-to-head: h2h-u16740-u195450-2026-12-03.md.
    gy = py(-0.131)
    s.append(f'<line class="gap" x1="{px(1097.0) + 6:.1f}" x2="{px(12809.0) - 9:.1f}" y1="{gy:.1f}" y2="{gy:.1f}"/>'
             f'<path class="df" d="M{px(12809.0) - 6:.1f},{gy:.1f} l-8,-4.5 l0,9 z"/>'
             f'<text class="df" x="{px(3700):.1f}" y="{gy + 20:.1f}" font-size="12.5" '
             'text-anchor="middle" font-weight="600">12× less training</text>')
    s.append(f'<line class="axis" x1="{X0}" x2="{X1}" y1="{Y1}" y2="{Y1}"/>')
    for x, t in ((30, "30M"), (100, "100M"), (300, "300M"), (1000, "1B"), (3000, "3B"), (10000, "10B")):
        s.append(f'<line class="grid" x1="{px(x):.1f}" x2="{px(x):.1f}" y1="{Y0}" y2="{Y1}" stroke-dasharray="2 4"/>'
                 f'<line class="axis" x1="{px(x):.1f}" x2="{px(x):.1f}" y1="{Y1}" y2="{Y1 + 5}"/>'
                 f'<text class="mute" x="{px(x):.1f}" y="{Y1 + 20}" font-size="11.5" text-anchor="middle">{t}</text>')
    s.append(f'<text class="ink2" x="{X1}" y="{Y1 + 44}" font-size="12" text-anchor="end">self-play decisions (log scale)</text>')
    # Paired doubling comparisons in greedy-fresh-u33728-2026-12-05.md: +0.163 to +0.275 per doubling.
    s.append(f'<text class="df" x="{px(26):.1f}" y="{py(0) - 22:.1f}" font-size="12.5" font-weight="600">'
             'November 30 run: each doubling of training added +0.16 to +0.28 levels</text>')
    s += series(MAIN, "a") + series(WIDE, "b") + series(NEW, "c") + series(NOV30, "d")
    s += [
        label(*NOV30[-1], 8, -6, "+0.20", cls="df"),
        label(*NOV30[0], 6, 20, "−0.66", cls="df"),
        label(*NEW[0], 0, -10, "−0.99", "middle", cls="cf"),
        label(*NEW[-1], 0, 20, "−0.28", "middle", cls="cf"),
        label(*WIDE[-1], -8, -6, "−0.48", "end", cls="bf"),
        label(*WIDE[0], -8, 4, "−2.29", "end", cls="bf"),
        label(*MAIN[0], 0, 20, "−2.05", "middle"),
        label(12809.0, -0.131, 0, 20, "−0.13", "middle"),
    ]
    s.append("</svg>")
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        f.write("\n".join(s) + "\n")


if __name__ == "__main__":
    main()
