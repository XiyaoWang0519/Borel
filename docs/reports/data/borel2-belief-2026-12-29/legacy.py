"""Fixed-seed old-API byte comparisons plus public constraints for a new sampler."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import random

import gd
import numpy as np
from eval.duplicate import make_deal


def check(world, seat, original):
    assert world.hand(seat) == original.hand(seat)
    counts = np.zeros(54, np.int64)
    for pos in range(4):
        assert len(world.hand(pos)) == len(original.hand(pos))
        assert world.played(pos) == original.played(pos)
        counts += np.bincount(world.hand(pos) + world.played(pos), minlength=54)
    assert (counts == 2).all()
    assert np.array_equal(world.observation(seat), original.observation(seat))


def exercise(profile: str, conditional: bool, deals: int):
    rng = random.Random(3294300000)
    engine = gd.Engine(getattr(gd.RuleConfig, profile)())
    engine.auto_pass = False
    digest = hashlib.sha256()
    conditional_digest = hashlib.sha256()
    types = Counter()
    cases = changed = 0
    for game in range(deals):
        spec = make_deal(rng, tribute_fraction=0.8)
        state = gd.MatchState()
        engine.set_deal(state, spec)
        exchange = state.round_index > 0
        while state.phase != gd.Phase.Play:
            moves = engine.legal_actions(state)
            engine.apply(state, moves[rng.randrange(len(moves))])
        status = {0: "anti" if exchange else "first", 2: "single", 4: "double"}[len(state.tribute_moves)]
        types[status] += 1
        t = 0
        while state.phase == gd.Phase.Play:
            if t % 24 == 0:
                seat = state.to_move
                seed = rng.getrandbits(64)
                w = [rng.random() ** 4 + 1e-6 for _ in range(162)]
                altered = state.determinize_uniform(seat, seed ^ 1)
                changed += any(state.hand(i) != altered.hand(i) for i in range(4))
                cases += 1
                original = state.serialize()
                for world in (
                    state.determinize_uniform(seat, seed),
                    state.determinize_weighted(seat, seed, w),
                ):
                    check(world, seat, state)
                    digest.update(world.serialize())
                if conditional:
                    a = state.determinize_weighted(seat, seed, w, conditional=True)
                    b = altered.determinize_weighted(seat, seed, w, conditional=True)
                    check(a, seat, state)
                    assert a.serialize() == b.serialize()
                    conditional_digest.update(a.serialize())
                assert state.serialize() == original
            actions = engine.legal_actions(state)
            engine.apply(state, actions[engine.greedy(state)])
            t += 1
            assert t < 600
    assert set(types) == {"first", "single", "double", "anti"}
    result = dict(
        rounds=deals, kinds=types, rows=cases, alternate_changed=changed, legacy=digest.hexdigest()
    )
    if conditional:
        result["conditional"] = conditional_digest.hexdigest()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditional", action="store_true")
    parser.add_argument("--deals", type=int, default=192)
    args = parser.parse_args()
    result = {k: exercise(k, args.conditional, args.deals) for k in ("house", "ogd", "botzone")}
    print(json.dumps(result, indent=2))
