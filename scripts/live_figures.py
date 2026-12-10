"""The README's live training figure: Lemma and Theorem while they train.

Three steps, so that the machine that refreshes the figure needs neither the
fonts nor anything beyond the standard library to draw it:

  fetch OUT.json            read both runs from Weights & Biases (needs wandb
                            and WANDB_API_KEY); writes a small series file
  due                       print each run whose newest checkpoint is due a cloud
                            DanLM evaluation (public HF files, standard library)
  glyphs FONT_DIR DATA.json GLYPHS.json
                            draw once with the real fonts (needs fontTools and
                            uharfbuzz, see readme_figures.py) and store every
                            outline used plus single characters for numbers
  render DATA.json GLYPHS.json OUT_DIR
                            draw training-{en,zh}-{light,dark}.svg, standard
                            library only

scripts/live_push.sh runs fetch and render every five minutes on a training
machine and force-pushes the SVGs as a single commit to the `live` branch;
the README shows them from there. It also runs `due` and pushes a request to
the `eval-request` branch for each run listed, because GitHub's scheduled
triggers rarely fire in this repository. Re-run `glyphs` after changing any fixed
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
TARGET_B = 5.0  # planned length of the Lemma and Theorem runs, billions of decisions
XMIN_B = 0.005  # left end of the log-scale decision axis
XTICKS_B = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
# Strength against DanLM. Cloud evaluations are read from the HF dataset each run
# publishes to (GZ_HF_REPO or ~/.config/gz/hf-upload-repo, public, no token);
# both are 4,000 standard duplicate deals, the same deals the Mac evaluation plays.
EVAL_FOLDERS = {"lemma": ["scale-bplus-2026-12-07/"],
                "theorem": ["scale-c-2026-12-07/", "scale-c-2026-12-07-milestones/"]}
# Measured on the Mac before the cloud evaluation existed: (updates, mean, lo, hi).
EVAL_EXTRA = {"lemma": [(4588, -0.091, -0.126, -0.053)], "theorem": []}
DECISIONS_PER_UPDATE = 65536
SXMIN_B, SY_LO, SY_HI = 0.05, -0.8, 0.4  # strength chart: x from 50M, smallest y range in levels
KEYS = ["00_overview/decisions_billions", "03_card_reading/belief_loss",
        "03_card_reading/belief_gain_over_baseline", "03_card_reading/lead_accuracy",
        "03_card_reading/lead_over_baseline"]
CHARSET = "0123456789.,:%+−-×/ ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz亿月日时间更新于多伦多"

T = {
    "en": {
        "title": "Lemma and Theorem, training now",
        "desc": "Live training of Borel 1 Lemma (43.3M parameters) and Borel 1 Theorem (92.2M) next to the "
                "finished Borel 1 Sketch (6.9M): self-play decisions so far, net levels per round against the "
                "strongest published Guandan agent by self-play decisions, how much probability each gives "
                "to the seat that really holds an unseen card, and how often each names the seat that leads "
                "the next trick.",
        "decisions": "Self-play decisions",
        "strength": "Against the strongest published agent",
        "yaxis": "net levels per round, 4,000 deals, 95% interval",
        "ref": "Even with it",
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
                "（6.9M）：已经下了多少步自我博弈；对公开最强掼蛋 AI 的每局净升级随训练量的变化；猜一张没见过的牌在谁手里时，给真正持有那家的概率；猜下一墩谁先出的命中率。",
        "decisions": "自我博弈步数",
        "strength": "对公开最强的掼蛋 AI",
        "yaxis": "每局净升级，4,000 副牌，95% 区间",
        "ref": "和它打平",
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
    data["evals"] = _fetch_evals(out)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    tmp.replace(out)


def _fetch_evals(out: Path) -> dict:
    """Each run's DanLM evaluations as [decisions in billions, mean, lo, hi], oldest first.

    A folder that cannot be read keeps what the previous data file had for that run."""
    import urllib.error
    import urllib.request
    repo = _hf_repo()
    try:
        old = json.loads(out.read_text(encoding="utf-8")).get("evals", {})
    except Exception:
        old = {}
    evals = {}
    for name, folders in EVAL_FOLDERS.items():
        rows = {u: (m, lo, hi) for u, m, lo, hi in EVAL_EXTRA[name]}
        ok = bool(repo)
        for folder in folders:
            if not ok:
                break
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{folder}eval_danlm_history.json"
            try:
                with urllib.request.urlopen(url, timeout=30) as r:
                    hist = json.loads(r.read().decode())
            except urllib.error.HTTPError as exc:
                if exc.code == 404:  # folder has no evaluation yet
                    continue
                ok = False
                break
            except Exception:
                ok = False
                break
            for row in hist:
                lo, hi = row["levels_per_round_ci95"]
                rows[int(row["updates"])] = (row["levels_per_round"], lo, hi)
        if not ok:
            evals[name] = old.get(name, [])
            continue
        evals[name] = [[round(u * DECISIONS_PER_UPDATE / 1e9, 5), round(m, 4), round(lo, 4), round(hi, 4)]
                       for u, (m, lo, hi) in sorted(rows.items())]
    return evals


# ---------------------------------------------------------------- render


def _hf_repo() -> str:
    import os
    repo = os.environ.get("GZ_HF_REPO", "").strip()
    cfg = Path.home() / ".config" / "gz" / "hf-upload-repo"
    if not repo and cfg.exists():
        repo = cfg.read_text().strip()
    return repo


def _hf_json(repo: str, path: str):
    """A public file of the HF dataset as JSON; None if it does not exist yet."""
    import urllib.error
    import urllib.request
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def due() -> None:
    """Print `name prefix latest last` for each run whose newest slim copy is due a DanLM evaluation.

    Same rule as the plan job of .github/workflows/danlm-eval-bplus-auto.yml: the first
    evaluation at u1400 or later, then each time training has grown by 10% since the
    newest evaluated update (the run's folder and its -milestones folder both count)."""
    repo = _hf_repo()
    if not repo:
        sys.exit("no HF repo: set GZ_HF_REPO or ~/.config/gz/hf-upload-repo")
    for name, rid in RUNS.items():
        try:
            latest = _hf_json(repo, f"{rid}/latest.json")
            if latest is None:
                continue
            upd = int(latest["updates"])
            last = 0
            for folder in (f"{rid}/", f"{rid}-milestones/"):
                for row in _hf_json(repo, f"{folder}eval_danlm_history.json") or []:
                    last = max(last, int(row.get("updates", 0)))
        except Exception as exc:  # network trouble: ask again next round
            print(f"{name}: {exc}", file=sys.stderr)
            continue
        if upd == last:
            continue
        nxt = 1400 if last == 0 else (11 * last + 9) // 10
        if upd >= nxt:
            print(name, f"{rid}/", upd, last)


def _smooth(ys: list[float], w: int) -> list[float]:
    """Trailing mean over at most w points and at most the last fifth of the run so far.

    Samples are spread evenly in decisions, so the second cap keeps the window
    a fixed width on the log axis instead of blurring the early rise."""
    pre = [0.0]
    for y in ys:
        pre.append(pre[-1] + y)
    out = []
    for i in range(len(ys)):
        n = max(1, min(w, (i + 1) // 5))
        out.append((pre[i + 1] - pre[i + 1 - n]) / n)
    return out


def _fmt_b(v: float, lang: str) -> str:
    if lang == "zh":
        return f"{v * 10:.1f} 亿" if v < 10 else f"{v * 10:.0f} 亿"
    return f"{v * 1000:.0f}M" if v < 1 else f"{v:.2f}B"


def _fmt_tick(v: float) -> str:
    return f"{v * 1000:.0f}M" if v < 1 else f"{v:g}B"


def _when(ts: float, lang: str) -> str:
    try:
        from zoneinfo import ZoneInfo
        dt = datetime.fromtimestamp(ts, ZoneInfo("America/Toronto"))
    except Exception:  # no tz database: fall back to the machine's clock
        dt = datetime.fromtimestamp(ts)
    return dt.strftime(T[lang]["when"])


def _strength(b: list[str], evals: dict, t: dict, c: dict, col: dict, grey: str) -> None:
    """Net levels per round against DanLM by self-play decisions (log scale), Sketch's whole run for scale."""
    text = rf.text
    X0, X1, Y0, Y1 = 76, 744, 330, 548
    xmax = TARGET_B
    span = math.log(xmax / SXMIN_B)
    b.append(text(t["strength"], 32, 270, "head", c["ink"]))
    b.append(text(t["yaxis"], 32, 294, "axis", c["muted"]))

    def sx(x: float) -> float:
        return X0 + math.log(max(x, SXMIN_B) / SXMIN_B) / span * (X1 - X0)

    # The y range grows to fit every point and interval, in whole grid steps; the grid
    # coarsens from 0.2 to 0.4 levels once the range is too tall for 0.2 to stay legible.
    ys = [y for _, y in rf.SKETCH] + [v for pts in evals.values() for p in pts for v in p[1:]]
    top, bot = max([SY_HI, *ys]), min([SY_LO, *ys])
    step = 0.2 if top - bot <= 1.4 + 1e-9 else 0.4
    y_hi = step * math.ceil((top + 0.04) / step - 1e-9)
    y_lo = step * math.floor(bot / step + 1e-9)

    def sy(y: float) -> float:
        return Y0 + (y_hi - min(max(y, y_lo), y_hi)) / (y_hi - y_lo) * (Y1 - Y0)

    grid = [round(y_lo + step * i, 2) for i in range(round((y_hi - y_lo) / step) + 1)]
    for y in (g for g in grid if abs(g) > 1e-9):
        b.append(f'<rect x="{X0}" y="{sy(y):.1f}" width="{X1 - X0}" height="1" fill="{c["hairline"]}"/>')
        b.append(text(f"{y:+.1f}".replace("-", "−"), X0 - 10, sy(y) + 4, "tick", c["muted"], "end"))
    for xv in (0.1, 0.3, 1.0, 3.0, xmax):
        b.append(f'<rect x="{sx(xv):.1f}" y="{Y0}" width="1" height="{Y1 - Y0}" fill="{c["hairline"]}" opacity=".6"/>')
        b.append(text(_fmt_tick(xv), sx(xv), Y1 + 22, "tick", c["muted"], "middle"))
    z = sy(0)
    b.append(f'<rect x="{X0}" y="{z - 0.75:.1f}" width="{X1 - X0}" height="1.5" fill="{c["ink"]}"/>')
    b.append(text("0", X0 - 10, z + 4, "tick", c["ink"], "end"))
    b.append(text(t["ref"], X0 + 8, z - 10, "axis", c["ink"]))

    def path(pts: list[tuple[float, float]], colour: str, w: float) -> None:
        d = " L".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        b.append(f'<path d="M{d}" fill="none" stroke="{colour}" stroke-width="{w}" '
                 'stroke-linejoin="round" stroke-linecap="round"/>')

    # Sketch's finished run, thin and grey, for scale.
    sk = [(x / 1000, y) for x, y in rf.SKETCH]
    path(sk, grey, 1.6)
    for x, y in sk:
        b.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="2.4" fill="{grey}"/>')
    labels = [(sy(sk[-1][1]), sx(sk[-1][0]), f"Sketch {sk[-1][1]:+.2f}".replace("-", "−"), grey)]
    for name in ("lemma", "theorem"):
        pts = evals.get(name) or []
        if not pts:
            continue
        for x, m, lo, hi in pts:  # 95% interval of each evaluation
            b.append(f'<rect x="{sx(x) - 0.75:.1f}" y="{sy(hi):.1f}" width="1.5" height="{sy(lo) - sy(hi):.1f}" '
                     f'fill="{col[name]}" opacity=".45"/>')
        path([(x, m) for x, m, _, _ in pts], col[name], 2.2)
        for x, m, _, _ in pts:
            b.append(f'<circle cx="{sx(x):.1f}" cy="{sy(m):.1f}" r="3.2" fill="{col[name]}"/>')
        x, m = pts[-1][0], pts[-1][1]
        labels.append((sy(m), sx(x), f"{name.title()} {m:+.2f}".replace("-", "−"), col[name]))
    # Direct labels right of each line's newest point, pushed apart vertically.
    labels.sort()
    placed: list[float] = []
    for y, x, s, fill in labels:
        y = max(y, placed[-1] + 18) if placed else y
        if z - 7 < y < z + 10:  # keep the text off the zero line
            y = z - 7 if y < z + 1.5 else z + 10
        placed.append(y)
        b.append(text(s, x + 10, y + 5, "series", fill))


def training(data: dict, lang: str, theme: str) -> str:
    t = T[lang]
    c = rf.THEMES[theme]
    text, string = rf.text, rf.string
    W, H = 880, 830
    grey = "#7d8892" if theme == "light" else "#7a858f"
    col = {"lemma": c["string_ink"], "theorem": c["leaf_ink"] if theme == "light" else c["leaf"]}
    runs = data["runs"]
    b = [f'<rect width="{W}" height="{H}" rx="3" fill="{c["raised"]}"/>']
    b.append(text(t["title"], 32, 48, "headline", c["ink"]))
    b.append(text(t["updated"].format(when=_when(data["time"], lang)), W - 32, 47, "unit", c["muted"], "end"))
    b.append(f'<rect x="32" y="68" width="{W - 64}" height="1" fill="{c["hairline"]}"/>')

    # Self-play decisions: the planned run length as the yardstick for all three.
    b.append(text(t["decisions"], 32, 102, "head", c["ink"]))
    done = {n: (runs[n]["series"][-1][0] if runs.get(n, {}).get("series") else 0.0) for n in ("lemma", "theorem")}
    top = max(TARGET_B, *done.values())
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

    _strength(b, data.get("evals", {}), t, c, col, grey)

    # Two card-reading panels, against self-play decisions.
    panels = [("belief", 1, 2, t["belief_base"], 0.30, 0.50, 2), ("lead", 3, 4, t["lead_base"], 0.20, 0.80, 3)]
    # Log scale from XMIN_B to the planned end, so each tenfold stretch of training gets equal width.
    xmax = max(TARGET_B, *done.values())
    span = math.log(xmax / XMIN_B)
    for k, (key, col_v, col_b, base_label, lo, hi, steps) in enumerate(panels):
        px0 = 32 + k * 432
        X0, X1, Y0, Y1 = px0 + 40, px0 + 392, 640, 770
        b.append(text(t[key], px0, 612, "head", c["ink"]))

        def sx(x: float) -> float:
            return X0 + math.log(max(x, XMIN_B) / XMIN_B) / span * (X1 - X0)

        def sy(y: float) -> float:
            return Y1 - (min(max(y, lo), hi) - lo) / (hi - lo) * (Y1 - Y0)

        for j in range(steps + 1):
            yv = lo + (hi - lo) * j / steps
            b.append(f'<rect x="{X0}" y="{sy(yv):.1f}" width="{X1 - X0}" height="1" fill="{c["hairline"]}"/>')
            b.append(text(f"{yv * 100:.0f}%", X0 - 8, sy(yv) + 4, "tick", c["muted"], "end"))
        for xv in (*XTICKS_B, xmax):
            b.append(f'<rect x="{sx(xv):.1f}" y="{Y1}" width="1" height="5" fill="{c["hairline"]}"/>')
            b.append(text(_fmt_tick(xv), sx(xv), Y1 + 20, "tick", c["muted"], "middle"))
        # Where Sketch stopped, for scale.
        b.append(f'<rect x="{sx(SKETCH_B):.1f}" y="{Y0}" width="1" height="{Y1 - Y0}" fill="{grey}" opacity="0.45"/>')
        b.append(text("Sketch", sx(SKETCH_B) - 5, Y0 + 14, "tick", grey, "end"))
        labels = []
        base_drawn = False
        end_x = X0
        for name in ("lemma", "theorem"):
            ser = runs.get(name, {}).get("series") or []
            if len(ser) < 2:
                continue
            w = max(3, len(ser) // 40)
            xs = [r[0] for r in ser]
            ys = _smooth([r[col_v] for r in ser], w)
            keep = [i for i, x in enumerate(xs) if x >= XMIN_B]
            if len(keep) < 2:
                continue
            end_x = max(end_x, sx(xs[-1]))
            if name == "lemma" or not base_drawn:
                bs = _smooth([r[col_b] for r in ser], w)
                d = " L".join(f"{sx(xs[i]):.1f},{sy(bs[i]):.1f}" for i in keep)
                b.append(f'<path d="M{d}" fill="none" stroke="{grey}" stroke-width="1.5" stroke-dasharray="5 4"/>')
                b.append(text(f"{base_label} {bs[-1] * 100:.0f}%", sx(xs[-1]), sy(bs[-1]) + 20, "entry", grey,
                              "end"))
                base_drawn = True
            d = " L".join(f"{sx(xs[i]):.1f},{sy(ys[i]):.1f}" for i in keep)
            b.append(f'<path d="M{d}" fill="none" stroke="{col[name]}" stroke-width="2.2" '
                     'stroke-linejoin="round" stroke-linecap="round"/>')
            b.append(f'<circle cx="{sx(xs[-1]):.1f}" cy="{sy(ys[-1]):.1f}" r="3.2" fill="{col[name]}"/>')
            labels.append((sy(ys[-1]), f"{name.title()} {ys[-1] * 100:.0f}%", col[name]))
        # Direct labels just past the newest point, pushed apart so they never overlap.
        labels.sort()
        placed: list[float] = []
        for y, s, fill in labels:
            y = max(y, placed[-1] + 18) if placed else y
            placed.append(y)
            b.append(text(s, end_x + 10, y + 5, "entry", fill))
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
    elif cmd == "due" and not args:
        due()
    elif cmd == "glyphs" and len(args) == 3:
        glyphs(Path(args[0]), Path(args[1]), Path(args[2]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
