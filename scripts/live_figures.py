"""The README's live training figure: Lemma and Theorem while they train.

Three steps, so that the machine that refreshes the figure needs neither the
fonts nor anything beyond the standard library to draw it:

  fetch OUT.json            read both runs from Weights & Biases (needs wandb
                            and WANDB_API_KEY); writes a small series file
  glyphs FONT_DIR DATA.json GLYPHS.json
                            draw once with the real fonts (needs fontTools and
                            uharfbuzz, see readme_figures.py) and store every
                            outline used plus single characters for numbers
  render DATA.json GLYPHS.json OUT_DIR
                            draw training-{en,zh}-{light,dark}.svg, standard
                            library only

scripts/live_push.sh runs fetch and render every five minutes on a training
machine and force-pushes the SVGs as a single commit to the `live` branch;
the README shows them from there. Re-run `glyphs` after changing any fixed
text below and commit docs/assets/live-glyphs.json.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import readme_figures as rf  # noqa: E402

RUNS = {"lemma": "scale-bplus-2026-12-07", "theorem": "scale-c-2026-12-07"}
PROJECT = "guanzero"
SKETCH_B = 2.21  # Borel 1 Sketch's published checkpoint, billions of decisions
KEYS = ["00_overview/decisions_billions", "03_card_reading/belief_loss",
        "03_card_reading/belief_gain_over_baseline", "03_card_reading/lead_accuracy",
        "03_card_reading/lead_over_baseline"]
CHARSET = "0123456789.,:%+−-×/ ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz亿月日时间更新于多伦多"

T = {
    "en": {
        "title": "Lemma and Theorem, training now",
        "desc": "Live training of Borel 1 Lemma (43.3M parameters) and Borel 1 Theorem (92.2M) next to the "
                "finished Borel 1 Sketch (6.9M): self-play decisions so far, how much probability each gives "
                "to the seat that really holds an unseen card, and how often each names the seat that leads "
                "the next trick.",
        "decisions": "Self-play decisions",
        "belief": "Who holds each unseen card",
        "lead": "Who leads the next trick",
        "belief_base": "Split by hand size",
        "lead_base": "Always the likeliest seat",
        "updated": "Updated {when} Toronto time",
        "when": "%b %-d, %H:%M",
    },
    "zh": {
        "title": "Lemma 和 Theorem 正在训练",
        "desc": "Borel 1 Lemma（43.3M 参数）和 Borel 1 Theorem（92.2M）的实时训练情况，旁边是已完成的 Borel 1 Sketch"
                "（6.9M）：已经下了多少步自我博弈；猜一张没见过的牌在谁手里时，给真正持有那家的概率；猜下一墩谁先出的命中率。",
        "decisions": "自我博弈步数",
        "belief": "猜每张没见过的牌在谁手里",
        "lead": "猜下一墩谁先出",
        "belief_base": "按手牌数平均猜",
        "lead_base": "总猜最常见的那家",
        "updated": "多伦多时间 {when} 更新",
        "when": "%-m月%-d日 %H:%M",
    },
}


# ---------------------------------------------------------------- fetch


def fetch(out: Path) -> None:
    import wandb
    api = wandb.Api(timeout=60)
    data = {"time": time.time(), "runs": {}}
    for name, rid in RUNS.items():
        run = api.run(f"{api.default_entity}/{PROJECT}/{rid}")
        rows = run.history(samples=1500, keys=KEYS, pandas=False)
        series = []
        for r in sorted(rows, key=lambda r: r.get("_step", 0)):
            loss = r.get(KEYS[1])
            gain = r.get(KEYS[2])
            lead = r.get(KEYS[3])
            over = r.get(KEYS[4])
            if None in (loss, gain, lead, over):
                continue
            # exp(-cross-entropy): the geometric-mean probability on the true holder.
            series.append([round(r[KEYS[0]], 5), round(math.exp(-loss), 4),
                           round(math.exp(-(loss + gain)), 4), round(lead, 4), round(lead - over, 4)])
        data["runs"][name] = {"state": run.state, "series": series}
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    tmp.replace(out)


# ---------------------------------------------------------------- render


def _smooth(ys: list[float], w: int) -> list[float]:
    out, acc = [], 0.0
    for i, y in enumerate(ys):
        acc += y
        if i >= w:
            acc -= ys[i - w]
        out.append(acc / min(i + 1, w))
    return out


def _fmt_b(v: float, lang: str) -> str:
    if lang == "zh":
        return f"{v * 10:.1f} 亿" if v < 10 else f"{v * 10:.0f} 亿"
    return f"{v * 1000:.0f}M" if v < 1 else f"{v:.2f}B"


def _when(ts: float, lang: str) -> str:
    try:
        from zoneinfo import ZoneInfo
        dt = datetime.fromtimestamp(ts, ZoneInfo("America/Toronto"))
    except Exception:  # no tz database: fall back to the machine's clock
        dt = datetime.fromtimestamp(ts)
    return dt.strftime(T[lang]["when"])


def training(data: dict, lang: str, theme: str) -> str:
    t = T[lang]
    c = rf.THEMES[theme]
    text, string = rf.text, rf.string
    W, H = 880, 520
    grey = "#7d8892" if theme == "light" else "#7a858f"
    col = {"lemma": c["string_ink"], "theorem": c["leaf_ink"] if theme == "light" else c["leaf"]}
    runs = data["runs"]
    b = [f'<rect width="{W}" height="{H}" rx="3" fill="{c["raised"]}"/>']
    b.append(text(t["title"], 32, 48, "headline", c["ink"]))
    b.append(text(t["updated"].format(when=_when(data["time"], lang)), W - 32, 47, "unit", c["muted"], "end"))
    b.append(f'<rect x="32" y="68" width="{W - 64}" height="1" fill="{c["hairline"]}"/>')

    # Self-play decisions: Sketch's whole run as the yardstick, the two live runs so far.
    b.append(text(t["decisions"], 32, 102, "head", c["ink"]))
    done = {n: (runs[n]["series"][-1][0] if runs.get(n, {}).get("series") else 0.0) for n in ("lemma", "theorem")}
    top = max(SKETCH_B, *done.values())
    bx0, bx1 = 236, W - 120
    rows = [("Sketch", "6.9M", SKETCH_B, 1.0, grey), ("Lemma", "43.3M", done["lemma"], 0.5, col["lemma"]),
            ("Theorem", "92.2M", done["theorem"], 0.5, col["theorem"])]
    for i, (name, params, v, stage, fill) in enumerate(rows):
        y = 140 + 38 * i
        b.append(string(44, y - 6, 16, stage, fill, seed=3 + i, w=1.8, up=True))
        b.append(text(name, 64, y, "name", c["ink"]))
        b.append(text(params, bx0 - 16, y - 1, "param", c["muted"], "end"))
        b.append(f'<rect x="{bx0}" y="{y - 11}" width="{bx1 - bx0}" height="8" rx="2" fill="{c["sunk"]}"/>')
        b.append(f'<rect x="{bx0}" y="{y - 11}" width="{max(3.0, (bx1 - bx0) * v / top):.1f}" height="8" '
                 f'rx="2" fill="{fill}"/>')
        b.append(text(_fmt_b(v, lang), W - 32, y, "value", c["ink"], "end"))

    # Two card-reading panels, against self-play decisions.
    panels = [("belief", 1, 2, t["belief_base"], 0.30, 0.50, 4), ("lead", 3, 4, t["lead_base"], 0.20, 0.80, 6)]
    xmax = max(0.05, *done.values())
    for k, (key, col_v, col_b, base_label, lo, hi, steps) in enumerate(panels):
        px0 = 32 + k * 432
        X0, X1, Y0, Y1 = px0 + 40, px0 + 300, 298, 470
        b.append(text(t[key], px0, 270, "head", c["ink"]))

        def sx(x: float) -> float:
            return X0 + x / xmax * (X1 - X0)

        def sy(y: float) -> float:
            return Y1 - (min(max(y, lo), hi) - lo) / (hi - lo) * (Y1 - Y0)

        for j in range(steps + 1):
            yv = lo + (hi - lo) * j / steps
            b.append(f'<rect x="{X0}" y="{sy(yv):.1f}" width="{X1 - X0}" height="1" fill="{c["hairline"]}"/>')
            b.append(text(f"{yv * 100:.0f}%", X0 - 8, sy(yv) + 4, "tick", c["muted"], "end"))
        tick = 10 ** math.floor(math.log10(xmax * 1000)) / 1000
        if xmax / tick < 3:
            tick /= 2
        xv = tick
        while xv <= xmax * 1.001:
            b.append(text(_fmt_b(xv, "en"), sx(xv), Y1 + 20, "tick", c["muted"], "middle"))
            xv += tick
        labels = []
        base_drawn = False
        for name in ("lemma", "theorem"):
            ser = runs.get(name, {}).get("series") or []
            if len(ser) < 2:
                continue
            w = max(3, len(ser) // 40)
            xs = [r[0] for r in ser]
            ys = _smooth([r[col_v] for r in ser], w)
            if name == "lemma" or not base_drawn:
                bs = _smooth([r[col_b] for r in ser], w)
                d = " L".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, bs))
                b.append(f'<path d="M{d}" fill="none" stroke="{grey}" stroke-width="1.5" stroke-dasharray="5 4"/>')
                b.append(text(f"{base_label} {bs[-1] * 100:.0f}%", X1, sy(bs[-1]) + 20, "entry", grey, "end"))
                base_drawn = True
            d = " L".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))
            b.append(f'<path d="M{d}" fill="none" stroke="{col[name]}" stroke-width="2.2" '
                     'stroke-linejoin="round" stroke-linecap="round"/>')
            b.append(f'<circle cx="{sx(xs[-1]):.1f}" cy="{sy(ys[-1]):.1f}" r="3.2" fill="{col[name]}"/>')
            labels.append((sy(ys[-1]), f"{name.title()} {ys[-1] * 100:.0f}%", col[name]))
        # Direct labels at the right edge, pushed apart so they never overlap.
        labels.sort()
        placed: list[float] = []
        for y, s, fill in labels:
            y = max(y, placed[-1] + 18) if placed else y
            placed.append(y)
            b.append(text(s, X1 + 12, y + 5, "entry", fill))
    return rf.svg(W, H, t["title"], t["desc"], b)


def render(data_path: Path, glyph_path: Path | None, out: Path) -> dict[str, str]:
    if glyph_path is not None:
        rf.GLYPHS = json.loads(glyph_path.read_text(encoding="utf-8"))
    data = json.loads(data_path.read_text(encoding="utf-8"))
    files = {}
    for lang in ("en", "zh"):
        for theme in ("light", "dark"):
            files[f"training-{lang}-{theme}.svg"] = training(data, lang, theme)
    out.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (out / name).write_text(body, encoding="utf-8")
    return files


def glyphs(font_dir: Path, data_path: Path, out: Path) -> None:
    rf.FONT_DIR = font_dir
    rf.RECORD = {}
    with tempfile.TemporaryDirectory() as tmp:
        render(data_path, None, Path(tmp))
    styles = {tuple(k.split("|", 3)[:3]) for k in rf.RECORD}
    # Every character of the fixed text too, so a label with a new number in it can be set letter by letter.
    chars = set(CHARSET) | {ch for k in list(rf.RECORD) for ch in k.split("|", 3)[3]}
    for style, size, weight in styles:
        for ch in sorted(chars):
            rf.RECORD[f"{style}|{size}|{weight}|{ch}"] = rf._shape(ch, style, float(size), float(weight))
    out.write_text(json.dumps(rf.RECORD, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{out}: {len(rf.RECORD)} outlines, {out.stat().st_size // 1024} KB")


def main() -> None:
    cmd, *args = sys.argv[1:] or ["help"]
    if cmd == "fetch" and len(args) == 1:
        fetch(Path(args[0]))
    elif cmd == "render" and len(args) == 3:
        render(Path(args[0]), Path(args[1]), Path(args[2]))
    elif cmd == "glyphs" and len(args) == 3:
        glyphs(Path(args[0]), Path(args[1]), Path(args[2]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
