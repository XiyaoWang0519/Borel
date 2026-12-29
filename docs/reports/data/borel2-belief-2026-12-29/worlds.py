"""Run three gd samplers on frozen public positions. No actor updates or searches."""

from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import random
import time

import gd
import numpy as np
import torch

from check_belief import load, verify
from draw import N
from frames import find, source
from pairs import original
from train.rollout_targets import hidden_counts

ARMS = ("uniform", "belief", "conditional")
POWER = {"Bomb", "StraightFlush", "JokerBomb"}
WORLDS = 32


def response(engine, world, move) -> int:
    """Skip passes and final plays. Otherwise return 0, 1 (bomb only), or 2 (ordinary)."""
    if move.is_pass:
        return -2
    engine.apply(world, move)
    if world.phase == gd.Phase.RoundEnd:
        return -1
    assert not world.top_is_open
    legal = engine.legal_actions(world)
    if any(not m.is_pass and m.type not in POWER for m in legal):
        return 2
    return int(any(not m.is_pass for m in legal))


def sample(engine, state, seat, move, scores, index):
    rng = random.Random(3294200000 + int(index))
    seeds = [rng.getrandbits(64) for _ in range(WORLDS)]
    p = torch.from_numpy(scores.astype(np.float32)).softmax(-1)
    assert torch.isfinite(p).all() and (p > 0).all()
    weights = p.T.contiguous().view(-1).tolist()
    hands = np.empty((len(ARMS), WORLDS, 3, 54), np.uint8)
    replies = np.empty((len(ARMS), WORLDS), np.int8)
    times = np.zeros(len(ARMS))
    for pos in range(len(ARMS)):
        arm = (pos + int(index)) % len(ARMS)
        start = time.process_time()
        if arm == 0:
            worlds = [state.determinize_uniform(seat, s) for s in seeds]
        elif arm == 1:
            worlds = [state.determinize_weighted(seat, s, weights) for s in seeds]
        else:
            worlds = [state.determinize_weighted(seat, s, weights, conditional=True) for s in seeds]
        times[arm] = time.process_time() - start
        for j, world in enumerate(worlds):
            hands[arm, j] = hidden_counts(world, seat)
            replies[arm, j] = response(engine, world, move)
    return hands, replies, times


def run(episodes, belief, part: int, limit: int):
    engine = gd.Engine(gd.RuleConfig.house())
    engine.auto_pass = False
    draw, deals, digest = source(episodes, part)
    data, info = load(belief, part)
    scores = verify(data, info, part, N)["u16824"]
    assert digest == info["sha256"]
    rows = []
    hands = []
    replies = []
    times = []
    truth = []
    for j, (i, prefix, seat, level, count) in enumerate(data["rows"]):
        if i % 4 != 1:
            continue
        assert i // N == part
        record = draw["rows"][i % N]
        deal = deals[i % N]
        view, state = find(engine, deal, record)
        assert view.stream.prefix == prefix and view.seat == seat
        assert view.identity() == data["inputs"][j].tobytes()
        steps, _ = original(engine, deal, record)
        move = steps[prefix].move
        assert steps[prefix].seat == seat
        # Draw all three arms without consulting any hidden label.
        sample_hands, answers, seconds = sample(engine, state, int(seat), move, scores[j], i)
        actual = hidden_counts(state, seat)
        assert np.array_equal(actual.T, data["labels"][j])
        assert (sample_hands.sum(-1) == view.sizes()).all()
        assert (sample_hands.sum(-2) == view.unseen()).all()
        target = response(engine, state, move)
        assert (answers < 0).all() if target < 0 else (answers >= 0).all()
        if target < 0:
            assert (answers == target).all()
        rows.append([i, prefix, seat, level, count, steps[prefix].index, target])
        hands.append(sample_hands)
        replies.append(answers)
        times.append(seconds)
        truth.append(actual)
        if len(rows) == limit:
            break
    inputs = hashlib.sha256(scores.tobytes()).hexdigest()
    return dict(
        rows=np.array(rows, np.int32),
        hands=np.stack(hands),
        replies=np.stack(replies),
        seconds=np.stack(times),
        truth=np.stack(truth),
        draw=np.array(digest),
        scores=np.array(inputs),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path)
    parser.add_argument("belief", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parts", type=int, default=64)
    parser.add_argument("--limit", type=int, default=N)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    for part in range(args.parts):
        dest = args.output / f"worlds-{part:02}.npz"
        if dest.exists() and not args.verify:
            continue
        start = time.monotonic()
        data = run(args.episodes, args.belief, part, args.limit)
        if args.verify:
            with np.load(dest, allow_pickle=False) as old:
                for key in data:
                    if key != "seconds":
                        np.testing.assert_array_equal(old[key], data[key])
        else:
            with dest.open("xb") as out:
                np.savez_compressed(out, **data)
        print(
            part, len(data["rows"]), dest.stat().st_size, round(time.monotonic() - start, 2), flush=True
        )


if __name__ == "__main__":
    main()
