"""Validate the sealed endgame experiments and compute whole-deal paired intervals."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import gzip
import hashlib
import json
from pathlib import Path
import random
import zipfile

import numpy as np

N, PARTS = 256, 64
SEED = 2026122911
GROUPS = ("mate", "bomb", "lead")
MODELS = ("u16824", "theorem", "u12028", "u16120", "avg2")
FOLDERS = ("questions", "answers", "lines", "alt")
POWER = ("Bomb", "StraightFlush", "JokerBomb")
ENGINE = "2dc636ab06cbb36f47fd16d96b9301d89baa2b7ad8233354c494113b72473da6"
SOURCE = "680b6437e834b78130b7eb61491ef9f25ec74ad8ee872c7d083522c50f6b610e"
SKETCH = "fa656e34a0cb300c8632dca614f7b5e229338314d3c4cd315a7386efd6ce4a1d"


def read_one(container, folder, part):
    name = f"{folder}/part-{part:02}.json.gz"
    blob = (container / name).read_bytes() if isinstance(container, Path) else container.read(name)
    return json.loads(gzip.decompress(blob)), hashlib.sha256(blob).hexdigest()


def check_deals(draw, part, seen, policy=SKETCH):
    assert draw["seed"] == 3292100000 + part * 1000 and len(draw["rows"]) == N
    assert draw["deals"] == draw["batch_size"] == N and draw["threads"] == 1
    assert draw["policy"] == policy and draw["kv_cache"] is True
    rng, specs = random.Random(draw["seed"]), []
    for j, r in enumerate(draw["rows"]):
        assert r["i"] == part * N + j and sorted(r["order"]) == list(range(4))
        deck = [x for x in range(54) for _ in range(2)]
        rng.shuffle(deck)
        hands = [sorted(deck[i : i + 27]) for i in range(0, 108, 27)]
        material = bytes(sum(hands, []))
        assert material not in seen
        seen.add(material)
        level = rng.randrange(13)
        specs.append([hands, level, [level] * 2, -1, rng.randrange(4), [-1] * 4])
    assert hashlib.sha256(json.dumps(specs, separators=(",", ":")).encode()).hexdigest() == draw["hash"]


def expand(ref, deal, game):
    """The original VecEnv skips forced passes. Branch records include every turn."""
    import gd

    state = gd.MatchState()
    ref.set_deal(state, deal)
    picks, path = iter(game["picks"]), []
    while state.phase == gd.Phase.Play:
        legal = ref.legal_actions(state)
        k = 0 if len(legal) == 1 and legal[0].is_pass else next(picks)
        assert 0 <= k < len(legal)
        path.append(k)
        ref.apply(state, legal[k])
    assert next(picks, None) is None and list(ref.end_round(state).order) == game["order"]
    return path


def engine_checks(database, part, draw, q, a, lines, stats):
    import continue_game
    from decide import IDS, build
    from draw import seed_for
    from eval.duplicate import generate_deals
    from infra.history_artifacts import engine_digest
    from positions import Position, engine, select

    assert engine_digest() == ENGINE and q == select(database, part)
    assert {k: v["policy"] for k, v in a["policies"].items()} == IDS
    _, actions, digest = build(q["rows"], part)
    assert digest == a["visible"]
    ref, deals = engine(), generate_deals(N, seed_for(part))
    for j, row in enumerate(q["rows"]):
        for model in MODELS:
            move = a["answers"][model][j]
            assert actions[j][move["index"]] == move["move"]
        if not lines["lines"].get(j):
            continue
        i = row["i"] % N
        pos = Position(ref, deals[i], row)
        for folder in ("lines", "alt"):
            for k, record in lines[folder].get(j, {}).items():
                continue_game.replay(ref, pos, record)
                if folder == "lines" and k == row["sketch"]:
                    game = draw["rows"][i]
                    path = expand(ref, deals[i], game)
                    assert path[: row["t"]] == row["prefix"] and path[row["t"]] == k
                    stats["originals"] += 1
                    if path[row["t"] :] != record["picks"]:
                        stats["path_change"] += 1
                        stats["order_change"] += int(game["order"] != record["order"])


def check_lines(blob, q, a, names, stats, folder):
    result = defaultdict(dict)
    for r in blob["results"]:
        j = r["j"]
        assert 0 <= j < len(q) and r["picks"] and all(type(x) is int and x >= 0 for x in r["picks"])
        k = r["picks"][0]
        assert k not in result[j]
        order = r["order"]
        assert sorted(order) == [0, 1, 2, 3] and all(type(x) is int for x in order)
        gain = 4 - order.index((order[0] + 2) % 4)
        assert r["net"] == (gain if (order[0] - q[j]["seat"]) % 2 == 0 else -gain)
        assert r["lead"] in (-1, 0, 1, 2, 3)
        result[j][k] = r
        stats[folder] += 1
        stats[folder + "_actions"] += len(r["picks"])
    for j in range(len(q)):
        expected = {a[model][j]["index"] for model in names}
        assert set(result.get(j, {})) == (expected if len(expected) > 1 else set())
    return result


def validate_row(row, decisions, j, part, stats, actual="sketch"):
    assert row["group"] in GROUPS and row["i"] // N == part
    seat, sizes = row["seat"], row["sizes"]
    assert len(sizes) == 4 and 0 <= seat < 4 and 2 <= sizes[seat] == len(row["hand"]) <= 9
    assert sizes.count(0) <= 1 and sum(sizes) <= 32 and min(sizes) >= 0
    assert row["t"] == len(row["prefix"]) and 0 <= row[actual] < row["options"] > 1
    assert row["eligible"] > 0
    mate = (seat + 2) % 4
    if row["group"] == "mate":
        assert row["holder"] == mate and sizes[mate] > 0 and row["top"] is not None
    elif row["group"] == "bomb":
        assert row["holder"] in ((seat + 1) % 4, (seat + 3) % 4) and row["top"] is not None
    else:
        assert row["holder"] == -1 and row["top"] is None and 1 <= sizes[mate] <= 5
    moves = {}
    for name, r in decisions.items():
        assert (r["i"], r["t"]) == (row["i"], row["t"])
        k, move = r["index"], r["move"]
        assert 0 <= k < row["options"] and move == moves.setdefault(k, move)
        assert len(move[-1]) < sizes[seat] and (move[0] == "Pass") == (not move[-1])
        assert row["group"] != "lead" or move[0] != "Pass"
        assert np.isfinite(r["gap"]) and r["gap"] >= 0
        checked = r["gap"] < 0.001 or j % 37 == 0
        assert r.get("checked", False) is checked
        stats[name + "_checked"] += int(checked)
        if "batch_index" in r:
            assert checked and k != r["batch_index"] and 0 <= r["batch_index"] < row["options"]
            stats[name + "_changed"] += 1


def reader(path):
    return nullcontext(path) if path.is_dir() else zipfile.ZipFile(path)


def read(games, path, parts, replay):
    seen, stats, policies = set(), Counter(), None
    out = {g: [] for g in GROUPS}
    with reader(games) as src, reader(path) as dst:
        for number in range(parts):
            draw, dsha = read_one(src, "draw", number)
            q, qsha = read_one(dst, "questions", number)
            a, asha = read_one(dst, "answers", number)
            assert all(
                x["part"] == number and x["source"] == SOURCE and x["engine"] == ENGINE
                for x in (draw, q, a)
            )
            assert q["draw"] == dsha and q["deal_hash"] == draw["hash"] and a["questions"] == qsha
            check_deals(draw, number, seen)
            assert a["batch"] == 32 and a["threads"] == 1 and a["close"] == 0.001
            assert set(a["policies"]) == set(a["answers"]) == set(MODELS)
            assert all(len(arr) == len(q["rows"]) for arr in a["answers"].values())
            signature = dict(policies=a["policies"], torch=a["torch"], numpy=a["numpy"])
            if policies is None:
                policies = signature
            assert policies == signature and a["torch"] == draw["torch"] and a["numpy"] == draw["numpy"]
            lines = {}
            for folder in ("lines", "alt"):
                games_record, _ = read_one(dst, folder, number)
                names = MODELS if folder == "lines" else MODELS[:2]
                players = [SKETCH] if folder == "lines" else [SKETCH, a["policies"]["u16824"]["policy"]]
                assert games_record["metadata"] == dict(
                    part=number,
                    questions=qsha,
                    answers=asha,
                    engine=ENGINE,
                    source=SOURCE,
                    players=players,
                    width=96,
                )
                lines[folder] = check_lines(games_record, q["rows"], a["answers"], names, stats, folder)
            if replay:
                engine_checks(games, number, draw, q, a, lines, stats)
            for j, row in enumerate(q["rows"]):
                choice = {name: a["answers"][name][j] for name in MODELS}
                validate_row(row, choice, j, number, stats)
                out[row["group"]].append(
                    (row, choice, lines["lines"].get(j, {}), lines["alt"].get(j, {}))
                )
    assert len(seen) == parts * N
    for group in GROUPS:
        assert len({r[0]["i"] for r in out[group]}) == len(out[group])
    return out, dict(
        deals=len(seen),
        questions={k: len(v) for k, v in out.items()},
        counts=dict(stats),
        settings=policies,
    )


def indicators(move):
    kind = move[0]
    return dict(
        play=int(kind != "Pass"),
        bomb=int(kind in POWER),
        single=int(kind == "Single"),
        pair=int(kind == "Pair"),
        combo=int(kind not in (*POWER, "Pass", "Single", "Pair")),
    )


def consequences(lines, a, b):
    def fields(k):
        x = lines[k]
        return np.array(
            [
                x["net"],
                x["net"] > 0,
                x["net"] == 3,
                x["net"] == -3,
                x["lead"] == 0,
                x["lead"] == 2,
                x["lead"] in (1, 3),
                x["lead"] < 0,
            ]
        )

    keys = ("net", "first_team", "double_up", "double_down", "self_lead", "mate_lead", "foe_lead", "end")
    diff = (fields(a) - fields(b)).tolist() if a != b else [0] * len(keys)
    return dict(zip(keys, diff, strict=True))


def measures(entry):
    row, choice, lines, alt = entry
    metrics = {"mate_1_2": int(row["sizes"][(row["seat"] + 2) % 4] in (1, 2))}
    if row["group"] == "bomb":
        metrics["holder_out"] = int(row["sizes"][row["holder"]] == 0)
    first = choice["u16824"]["index"]
    picks = {tag: indicators(c["move"]) for tag, c in choice.items()}
    for tag in MODELS:
        metrics.update({tag + "_" + k: v for k, v in picks[tag].items()})
        if tag == "u16824":
            continue
        second = choice[tag]["index"]
        prefix = "vs_" + tag + "_"
        metrics[prefix + "switch"] = int(first != second)
        delta = {k: picks["u16824"][k] - v for k, v in picks[tag].items()}
        delta.update(consequences(lines, first, second))
        metrics.update({prefix + k: v for k, v in delta.items()})
        if tag == "theorem":
            metrics.update({"alt_" + k: v for k, v in consequences(alt, first, second).items()})
    return metrics


def intervals(values, seed=SEED):
    """One row per distinct original deal in this group. Keep pairings across models."""
    n, k = values.shape
    rng = np.random.default_rng(seed)
    estimates = np.empty((10000, k))
    for start in range(0, len(estimates), 64):
        block = estimates[start : start + 64]
        picks = rng.integers(n, size=(len(block), n))
        picks += np.arange(len(block))[:, None] * n
        multiplicity = np.bincount(picks.ravel(), minlength=picks.size).reshape(picks.shape)
        block[:] = multiplicity @ values / n
    return np.column_stack((values.mean(0), np.quantile(estimates, [0.025, 0.975], axis=0).T)).tolist()


def analyze(group, entries):
    rows = [measures(entry) for entry in entries]
    keys = tuple(rows[0])
    assert all(tuple(row) == keys for row in rows)
    values = np.array([list(r.values()) for r in rows], dtype=np.float64)
    table = dict(zip(keys, intervals(values), strict=True))
    details = {}
    masks = {"different": values[:, keys.index("vs_theorem_switch")] == 1}
    if group == "mate":
        short = values[:, keys.index("mate_1_2")] > 0
        masks.update(mate_short=short, mate_long=~short)
    if group == "bomb":
        out = values[:, keys.index("holder_out")] > 0
        masks.update(holder_out=out, holder_live=~out)
    primary = {"mate": "play", "bomb": "bomb", "lead": "single"}[group]
    change = values[:, keys.index("vs_theorem_" + primary)]
    masks.update(more=change > 0, less=change < 0, other=masks["different"] & (change == 0))
    selected = (
        "vs_theorem_" + primary,
        "vs_theorem_switch",
        "vs_theorem_net",
        "alt_net",
        "vs_theorem_first_team",
        "vs_theorem_double_up",
        "vs_theorem_double_down",
        "vs_theorem_self_lead",
        "vs_theorem_mate_lead",
        "vs_theorem_foe_lead",
        "vs_theorem_end",
    )
    cols = [keys.index(k) for k in selected]
    for name, mask in masks.items():
        if not mask.any():
            details[name] = dict(n=0)
            continue
        conditional = values[mask][:, cols]
        detail = dict(zip(selected, intervals(conditional), strict=True))
        details[name] = dict(n=len(conditional), results=detail)
    for metric in ("vs_theorem_net", "alt_net"):
        total = sum(
            details[k]["n"] * details[k]["results"][metric][0]
            for k in ("more", "less", "other")
            if details[k]["n"]
        )
        assert np.isclose(total / len(entries), table[metric][0])
    return dict(n=len(entries), metrics=table, subsets=details)


def pack(folder, output):
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_STORED) as z:
        for part in range(PARTS):
            for item in FOLDERS:
                name = f"{item}/part-{part:02}.json.gz"
                z.writestr(zipfile.ZipInfo(name), (folder / name).read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", type=Path, help="Original public histories, directory or ZIP")
    parser.add_argument("directory", type=Path, help="Endgame evidence, directory or ZIP")
    parser.add_argument("--pack", type=Path)
    parser.add_argument(
        "--replay", action="store_true", help="Verify selected positions and continuations with gd"
    )
    parser.add_argument("--check-parts", type=int, help="Integrity checks only, no effect estimates")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    parts = PARTS if args.check_parts is None else args.check_parts
    assert 1 <= parts <= PARTS
    entries, summary = read(args.games, args.directory, parts, args.replay)
    if args.check_parts is not None:
        assert args.pack is None
        print(json.dumps(summary, indent=2))
        return
    if args.pack:
        pack(args.directory, args.pack)
    comparisons = {group: analyze(group, sample) for group, sample in entries.items()}
    print(json.dumps(dict(summary=summary, comparisons=comparisons), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
