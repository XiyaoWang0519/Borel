"""Inspect paired decisions, legal rows and Q values of both DanLM implementations."""

from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from eval.danlm import pure, pure_arena, rounds
from eval.policies import load_policy


def digest(*rows):
    h = sha256()
    for x in rows:
        arr = np.ascontiguousarray(x)
        h.update(repr((arr.shape, arr.dtype)).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def run(cases, actor, model, cache):
    ids = iter(range(len(cases)))
    start = pure.DanLMPlayer.start_match
    act = pure.DanLMPlayer.decide_from_actions
    apply = rounds.apply_and_observe
    original = model.network.forward
    pending, events, decisions = [], [[] for _ in cases], [[] for _ in cases]

    def assign(player, *args, **kwargs):
        player.index = next(ids)
        start(player, *args, **kwargs)

    def record(tokens, hand, legal, **kwargs):
        scores = original(tokens, hand, legal, **kwargs)
        old = kwargs.get("past")
        pending.append((len(tokens), old[0][0].shape[1] if old else 0, scores.numpy()))
        return scores

    def choose(player, state, legal):
        assert not pending
        move = act(player, state, legal)
        assert len(pending) in (1, 2)
        n, old, raw = pending[0]
        repeated = len(pending) == 2
        if repeated:
            assert pending[1][:2] == (n, 0) and old
        pending.clear()
        inp = digest(move.tokens, state.to_move, move.hand, move.legal)
        raw_choice = (
            pure.break_ties(raw, move.legal, state.level) if move.phase == "play" else int(raw.argmax())
        )
        decisions[player.index].append((inp, move.choice, move.q, n, old, raw, repeated, raw_choice))
        return move

    def check(engine, state, action, listeners):
        slot = listeners[0].index
        events[slot].append(
            [
                int(state.hash()),
                int(state.to_move),
                str(action.as_tuple()),
                int(action.wilds),
                int(action.fh_pair_rank),
                digest(*listeners[1].stream.arrays()),
            ]
        )
        apply(engine, state, action, listeners)

    t0 = time.process_time()
    with ExitStack() as ctx:
        ctx.enter_context(patch.object(pure.DanLMPlayer, "start_match", assign))
        ctx.enter_context(patch.object(pure.DanLMPlayer, "decide_from_actions", choose))
        ctx.enter_context(patch.object(rounds, "apply_and_observe", check))
        ctx.enter_context(patch.object(model.network, "forward", record))
        result = pure_arena._play_batch(cases, actor, model, danlm_cache=cache)
    duration = time.process_time() - t0
    return result, events, decisions, duration


def compare(seed, actor, model):
    cases = [
        (deal, seats, seed + i)
        for i, deal in enumerate(rounds.generate_deals(8, seed, 0.5))
        for _, seats in pure_arena.SEATINGS
    ]
    old, events, decisions, full = run(cases, actor, model, False)
    new, played, results, cached = run(cases, actor, model, True)
    assert old == new and events == played
    effects = Counter()
    error = raw_error = 0.0
    hashes = sha256()
    for baseline, candidate in zip(decisions, results, strict=True):
        for a, b in zip(baseline, candidate, strict=True):
            assert a[:2] == b[:2] and a[3] == b[3] and not a[4] and not a[6]
            inp, choice, q, n, prefix, raw, repeated, raw_choice = b
            hashes.update(inp.encode())
            hashes.update(a[2].tobytes())
            assert np.isfinite(a[2]).all() and np.isfinite(raw).all()
            np.testing.assert_allclose(q, a[2], rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(raw, a[2], rtol=1e-4, atol=1e-4)
            raw_error = max(raw_error, float(abs(a[2] - raw).max()))
            error = max(error, float(abs(a[2] - q).max()))
            effects.update(
                decisions=1,
                reused=int(prefix > 0),
                tokens=n,
                old_tokens=prefix,
                repeated=int(repeated),
                repeated_tokens=n if repeated else 0,
                scores=len(raw),
                unequal=int((a[2] != raw).sum()),
                raw_changed=int(raw_choice != choice),
            )
    return dict(
        seed=seed,
        outcomes=sha256(json.dumps(old, sort_keys=True).encode()).hexdigest(),
        events=sha256(json.dumps(events).encode()).hexdigest(),
        moves=sum(map(len, events)),
        full_q_input_hash=hashes.hexdigest(),
        counts=dict(effects),
        error=error,
        raw_error=raw_error,
        cpu=[full, cached],
    )


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    actor = load_policy(sys.argv[1])
    model = pure.PureDanLM(sys.argv[2])
    path = Path(sys.argv[3])
    print(pure.__file__, torch.__version__, np.__version__, actor.policy_id, flush=True)
    with path.open("x") as f:
        for seed in (3292492000, 3292492100, 3292492101):
            row = compare(seed, actor, model)
            print(json.dumps(row), file=f, flush=True)
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
