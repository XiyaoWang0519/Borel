"""Enumerate, play and audit every continuation under a fixed greedy policy."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import zipfile

import gd
import numpy as np

from eval.history_policy import apply_and_observe
from pairs import identity
from select_endings import N, engine, generate_deals, public_pool, seed_for, sizes, support
from train.public_history import PublicStream

POLICY = "4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83"
ACTOR = "ff30b4479b46061a69dbcb7a67df75084195fe4c3572aaac873c882254dd9631"
CODE = "54924d7abae4527e56006c8c4ebffc9acd093fa630fa1bc8f9e9a994a4d6e9d2"


def read(path: Path, member: str) -> dict:
    if path.is_dir():
        raw = (path / member).read_bytes()
    else:
        with zipfile.ZipFile(path) as f:
            raw = f.read(member)
    return json.loads(gzip.decompress(raw))


def digest(stream, engine, state):
    seat = state.to_move
    h = hashlib.sha256()
    actions = engine.legal_actions(state)
    for value in (
        *stream.arrays(),
        np.asarray(state.observation(seat), np.float32),
        np.stack([engine.encode_action(a, state, seat) for a in actions]),
    ):
        h.update(value.tobytes())
    return h.hexdigest()


def hand_key(state, seat):
    return tuple(tuple(sorted(state.hand((seat + k) % 4))) for k in range(1, 4))


class Root:
    def __init__(self, ref, deal, row):
        self.stream = PublicStream(row["i"])
        truth = gd.MatchState()
        ref.set_deal(truth, deal)
        for k in row["path"]:
            actions = ref.legal_actions(truth)
            assert 0 <= k < len(actions)
            apply_and_observe(
                ref, truth, actions[k], [self], forced=len(actions) == 1 and actions[k].is_pass
            )
        assert truth.phase == gd.Phase.Play and truth.round_index == 0
        assert truth.to_move == row["seat"] and self.stream.prefix == row["step"]
        assert sizes(truth, row["seat"]) == tuple(row["sizes"])
        assert len(ref.legal_actions(truth)) == row["legal"]
        self.truth = truth
        self.visible = digest(self.stream, ref, truth)
        # A sampled legal deal, not the actual distribution of the opponents' hands,
        # is the only root state passed to the search.
        self.redrawn = truth.determinize_uniform(row["seat"], 3294850000 + row["i"])
        assert digest(self.stream, ref, self.redrawn) == self.visible

    def observe(self, event):
        self.stream.append(event)


def enumerate_states(ref, state, row):
    seat = row["seat"]
    pool = public_pool(state, seat)
    counts = sizes(state, seat)
    group = support(pool, counts)
    assert len(group) == row["worlds"] and sum(group.values()) == row["copies"]
    # Obtain engine states for the enumerated support without raw state edits.
    # Their sampling frequency has no weight in the expectation.
    worlds = {}
    for attempt in range(4096):
        seed = (int(row["i"]) << 20) + attempt
        world = state.determinize_uniform(seat, seed)
        key = hand_key(world, seat)
        assert key in group
        worlds.setdefault(key, world)
        if len(worlds) == len(group):
            break
    assert set(worlds) == set(group)
    ordered = sorted(group)
    moves = [identity(a) for a in ref.legal_actions(state)]
    obs = state.observation(seat)
    for world in worlds.values():
        assert np.array_equal(world.observation(seat), obs)
        assert [identity(a) for a in ref.legal_actions(world)] == moves
    return ordered, [group[k] for k in ordered], [worlds[k] for k in ordered], attempt + 1


def check_lines(ref, worlds, row, actual):
    seat = row["seat"]
    assert len(actual["lines"]) == len(worlds) * row["legal"]
    steps = 0
    values = []
    for j, line in enumerate(actual["lines"]):
        world = worlds[j // row["legal"]]
        branch = gd.MatchState.deserialize(world.serialize())
        assert line[0] == j % row["legal"]
        choices = iter(line)
        while branch.phase == gd.Phase.Play:
            legal = ref.legal_actions(branch)
            k = 0 if len(legal) == 1 and legal[0].is_pass else next(choices)
            assert 0 <= k < len(legal)
            ref.apply(branch, legal[k])
            steps += 1
        assert next(choices, None) is None and branch.phase == gd.Phase.RoundEnd
        result = ref.end_round(branch)
        values.append(int(result.seat_return[seat]))
    assert values == actual["returns"]
    return steps


def replay(path: Path, part: int) -> dict:
    data = read(path, f"played-{part:02d}.json.gz")
    ref = engine()
    deals = generate_deals(N, seed_for(part))
    steps = lines = 0
    for row, actual in zip(data["questions"]["rows"], data["table"], strict=True):
        root = Root(ref, deals[row["i"] % N], row)
        assert root.visible == actual["visible"]
        keys, mults, worlds, trials = enumerate_states(ref, root.truth, row)
        assert trials == actual["draws"] and mults == actual["copies"]
        assert [list(map(list, k)) for k in keys] == actual["keys"]
        assert keys.index(hand_key(root.truth, row["seat"])) == actual["truth"]
        steps += check_lines(ref, worlds, row, actual)
        lines += len(actual["lines"])
    return dict(part=part, questions=len(data["table"]), lines=lines, steps=steps)
