"""Draw docs/assets/progress-linear-2026-12-05.svg, the README strength chart.

The numbers are the tables of docs/reports/strength-summary-2026-11-29.md and,
for the November 30 run, the greedy-fresh-u*.md reports through
docs/reports/greedy-fresh-u33728-2026-12-05.md.
GitHub caches images by name: give a changed chart a new file name.
"""
from __future__ import annotations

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
         (1877, 0.089), (2040, 0.113), (2210, 0.198)]

X0, X1, Y0, Y1 = 76, 820, 110, 370
YTOP = 0.4  # value at the top of the plot
XMAX = 16000


def px(x: float) -> float:
    return X0 + x / XMAX * (X1 - X0)


def py(y: float) -> float:
    return Y0 + (YTOP - y) / (YTOP + 2.4) * (Y1 - Y0)


def series(points: list[tuple[float, float]], cls: str) -> list[str]:
    path = " L".join(f"{px(x):.1f},{py(y):.1f}" for x, y in points)
    out = [f'<path class="ln {cls}" d="M{path}"/>']
    out += [f'<circle class="dot {cls}f" cx="{px(x):.1f}" cy="{py(y):.1f}" r="4"/>' for x, y in points]
    return out


def label(x: float, y: float, dx: float, dy: float, text: str, anchor: str = "start",
          cls: str = "ink", weight: int = 600, size: float = 12.5) -> str:
    return (f'<text class="{cls}" x="{px(x) + dx:.1f}" y="{py(y) + dy:.1f}" font-size="{size}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{text}</text>')


def main() -> None:
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 434" width="880" height="434" role="img" aria-labelledby="t d">',
        '<title id="t">GuanZero against the strongest published Guandan agent</title>',
        '<desc id="d">Net levels per round on duplicate deals, 0 is equal strength, against self-play decisions. '
        'Main line: −2.05 at 172M to −0.13 at 12.8B and −0.15 at 15.4B. Wider decision network: −2.29 at 33M to −0.48 at 2.33B. '
        'New recipe: −0.99 at 33M, −0.44 at 301M, −0.33 at 354M and −0.28 at 479M. '
        'November 30 run: −0.66 at 146M, −0.22 at 577M, −0.06 at 1.10B, +0.09 at 1.69B and +0.20 at 2.21B.</desc>',
        '<style>.bg{fill:#fbf8f3}.ink{fill:#1d1a16}.ink2{fill:#5b5650}.mute{fill:#8a847b}'
        '.grid{stroke:#e7e1d7;stroke-width:1}.axis{stroke:#bdb5a8;stroke-width:1}.ref{stroke:#5b5650;stroke-width:1.5}'
        '.ln{stroke-width:2.25;fill:none;stroke-linejoin:round;stroke-linecap:round}'
        '.a{stroke:#8a847b}.af{fill:#8a847b}.b{stroke:#2f5f9e}.bf{fill:#2f5f9e}.c{stroke:#d9967f}.cf{fill:#d9967f}.d{stroke:#c0392b}.df{fill:#c0392b}'
        '.gap{stroke:#c0392b;stroke-width:1.5;stroke-dasharray:4 4}.dot{stroke:#fbf8f3;stroke-width:1.5}'
        'text{font-family:ui-sans-serif,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif}'
        '.serif{font-family:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif}</style>',
        '<rect class="bg" width="880" height="434" rx="14"/>',
        f'<text class="ink serif" x="{X0}" y="34" font-size="19">Against the strongest published Guandan agent</text>',
        f'<text class="ink2" x="{X0}" y="54" font-size="12.5">Net levels per round on duplicate deals · policy alone, no search</text>',
    ]
    for x, cls, name in ((76, "d", "November 30 run"), (236, "c", "new recipe (November 27)"),
                         (446, "b", "wider decision network"), (646, "a", "main line")):
        s.append(f'<line class="ln {cls}" x1="{x}" x2="{x + 26}" y1="78" y2="78"/>'
                 f'<circle class="dot {cls}f" cx="{x + 13}" cy="78" r="4"/>'
                 f'<text class="ink2" x="{x + 34}" y="82" font-size="12">{name}</text>')
    for y in (-0.5, -1.0, -1.5, -2.0):  # 0 is drawn below as the reference line
        s.append(f'<line class="grid" x1="{X0}" x2="{X1}" y1="{py(y):.1f}" y2="{py(y):.1f}"/>'
                 f'<text class="mute" x="{X0 - 10}" y="{py(y) + 4:.1f}" font-size="11.5" text-anchor="end">{y:.1f}</text>'.replace(">-", ">−"))
    z = py(0)
    s.append(f'<line class="ref" x1="{X0}" x2="{X1}" y1="{z:.1f}" y2="{z:.1f}"/>'
             f'<text class="mute" x="{X0 - 10}" y="{z + 4:.1f}" font-size="11.5" text-anchor="end">0</text>'
             f'<text class="ink2" x="{X1}" y="{z - 7:.1f}" font-size="12" text-anchor="end">equal strength</text>')
    s.append(f'<line class="axis" x1="{X0}" x2="{X1}" y1="{Y1}" y2="{Y1}"/>')
    for x, t in [(0, "0")] + [(1000 * b, f"{b}B") for b in range(2, 17, 2)]:
        s.append(f'<line class="axis" x1="{px(x):.1f}" x2="{px(x):.1f}" y1="{Y1}" y2="{Y1 + 5}"/>'
                 f'<text class="mute" x="{px(x):.1f}" y="{Y1 + 20}" font-size="11.5" text-anchor="middle">{t}</text>')
    s.append(f'<text class="ink2" x="{X1}" y="{Y1 + 46}" font-size="12" text-anchor="end">self-play decisions</text>')
    # The November 30 run is clearly ahead of the reference agent from u25792 (1.69B) on.
    s.append(f'<text class="df" x="{px(2210.0) + 14:.1f}" y="{py(0.198) + 4:.1f}" font-size="12.5" '
             f'font-weight="600">+0.20 · ahead of the reference agent from 1.69B decisions on</text>')
    s += series(MAIN, "a") + series(WIDE, "b") + series(NEW, "c") + series(NOV30, "d")
    s += [
        label(*NEW[0], 12, 4, "−0.99", cls="cf"),
        label(*NEW[-1], 12, 8, "−0.28", cls="cf"),
        label(*WIDE[-1], -8, -6, "−0.48", "end", cls="bf"),
        label(*WIDE[0], 12, 4, "−2.29", cls="bf"),
        label(12809.0, -0.131, 0, 28, "−0.13", "middle"),
    ]
    s.append("</svg>")
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        f.write("\n".join(s) + "\n")


if __name__ == "__main__":
    main()
