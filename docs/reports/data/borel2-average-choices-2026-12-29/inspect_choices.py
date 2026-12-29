"""Compare averaged weights with averaging parent scores or probabilities, on fixed public views."""

from __future__ import annotations

import argparse
import base64
import hashlib
from pathlib import Path
import random
import time

import gd
import numpy as np
import torch

from decide import View, inputs
from draw import ENGINE, N, PARTS, SKETCH, SOURCE, seed_for
from eval.duplicate import deal_set_sha256, generate_deals
from eval.policies import load_policy
from infra.history_artifacts import engine_digest, source_identity
from positions import deposit, engine, load, signature
from train.checkpoint_average import average_state_dicts
from train.history_events import apply_and_observe
from train.public_history import PublicStream

IDS = {
    "A": "70743253525eff22ff9dde87e7f04e8e37c0be5a7bca4112c90edcef7bd80b97",
    "B": "e14a42d1fbba47a662ffc8cce957a56eb1f91e39e459cbba317db75661099a9f",
    "W": "c4d46ce3e982458560c8fedaba4bdc12a8c0dcc8e71a8e265277572245b46f05",
    "N": "4f3b9d84c6fc218042dc55fd002aca1b4c5bd321bd578e2d927f58563d439c83",
}
ORDER = "ABWNLP"
BLOCK = 32


def sample(ref, deal, game):
    state = gd.MatchState()
    ref.set_deal(state, deal)
    path, qualifying, picks = [], [], iter(game["picks"])
    while state.phase == gd.Phase.Play:
        actions = ref.legal_actions(state)
        k = 0 if len(actions) == 1 and actions[0].is_pass else next(picks)
        assert 0 <= k < len(actions)
        n = len(state.hand(state.to_move))
        if len(actions) > 1 and not any(len(a.cards) == n for a in actions):
            qualifying.append(len(path))
        path.append(k)
        ref.apply(state, actions[k])
    assert next(picks, None) is None and state.phase == gd.Phase.RoundEnd
    score = ref.end_round(state)
    assert list(score.order) == game["order"] and score.seat_return[0] == game["net"]
    if not qualifying:
        return None, path
    t = random.Random(3293200000 + game["i"]).choice(qualifying)
    q = dict(i=game["i"], t=t, options_to_sample=len(qualifying), sketch=path[t], prefix=path[:t])
    return q, path


class Position:
    def __init__(self, ref, deal, q):
        self.state = gd.MatchState()
        ref.set_deal(self.state, deal)
        self.stream = PublicStream(0)
        holder, top = -1, None
        for k in q["prefix"]:
            actions = ref.legal_actions(self.state)
            assert 0 <= k < len(actions)
            move = actions[k]
            if not move.is_pass:
                holder, top = self.state.to_move, signature(move)
            apply_and_observe(ref, self.state, move, [self], forced=len(actions) == 1 and move.is_pass)
        self.seat = self.state.to_move
        self.legal = ref.legal_actions(self.state)
        self.holder = -1 if self.state.top_is_open else holder
        self.top = None if self.holder == -1 else top
        assert self.state.phase == gd.Phase.Play and self.stream.prefix == q["t"]
        assert len(self.legal) > 1 and not any(
            len(a.cards) == len(self.state.hand(self.seat)) for a in self.legal
        )

    def observe(self, event):
        self.stream.append(event)

    def public(self):
        return dict(
            seat=self.seat,
            level=self.state.level,
            sizes=[len(self.state.hand(j)) for j in range(4)],
            hand=list(self.state.hand(self.seat)),
            options=len(self.legal),
            top=self.top,
            holder=self.holder,
        )

    def view(self, ref):
        cand = np.stack([ref.encode_action(a, self.state, self.seat) for a in self.legal])
        return View(self.seat, self.stream, np.asarray(self.state.observation(self.seat)), cand)


def select(games, part):
    d, digest = load(games, "draw", part)
    assert d["part"] == part and d["deals"] == N and d["policy"] == SKETCH and d["source"] == SOURCE
    assert (
        d["engine"] == ENGINE and d["seed"] == seed_for(part) and d["kv_cache"] and d["batch_size"] == N
    )
    ref, deals = engine(), generate_deals(N, seed_for(part))
    assert deal_set_sha256(deals) == d["hash"]
    rows, paths, views = [], [], []
    h = hashlib.sha256()
    for j, (game, deal) in enumerate(zip(d["rows"], deals, strict=True)):
        assert game["i"] == part * N + j
        q, path = sample(ref, deal, game)
        if q is None:
            continue
        pos = Position(ref, deal, q)
        v = pos.view(ref)
        assert v.obs.dtype == v.cand.dtype == np.float32
        key = np.array([v.seat, v.stream.prefix, len(v.cand)], dtype="<i8")
        for x in (key, *v.stream.arrays(), v.obs, v.cand):
            h.update(x.tobytes())
        rows.append(dict(**q, **pos.public()))
        paths.append(path)
        views.append(v)
    return (
        dict(
            part=part,
            source=SOURCE,
            engine=ENGINE,
            draw=digest,
            hash=d["hash"],
            visible=h.hexdigest(),
            rows=rows,
        ),
        views,
        paths,
    )


def choices(raw):
    logits = raw.astype(np.float64)
    exp = np.exp(logits[:2] - logits[:2].max(1, keepdims=True))
    probs = exp / exp.sum(1, keepdims=True)
    score = np.vstack((logits, logits[:2].mean(0), probs.mean(0)))
    gaps = np.diff(np.partition(score, -2, axis=1)[:, -2:], axis=1).ravel()
    return score.argmax(1).tolist(), gaps


def calculate(models, views):
    x = inputs(models[0], views)
    scores = torch.stack([m.actor.score_candidates(x)[0] for m in models])
    assert scores.dtype == torch.float32 and torch.isfinite(scores).all()
    return np.split(scores.numpy(), x.offsets[1:-1].numpy(), axis=1)


@torch.inference_mode()
def score(actors, views):
    records = []
    for start in range(0, len(views), BLOCK):
        block = views[start : start + BLOCK]
        for i, raw in enumerate(calculate(actors, block)):
            batch, gaps = choices(raw)
            check = (
                (start + i) % 37 == 0
                or batch[2] not in batch[:2]
                or gaps[:5].min() < 0.001
                or gaps[5] < 0.0001
            )
            if check:
                raw = calculate(actors, [block[i]])[0]
            picks, _ = choices(raw)
            records.append(
                dict(
                    choices=picks,
                    batch=batch if check else None,
                    small=float(gaps[:5].min()),
                    probability=float(gaps[5]),
                    scores=base64.b64encode(raw.astype("<f4").tobytes()).decode(),
                )
            )
    return records


def players(paths):
    models, metadata = [], {}
    for (key, expected), path in zip(IDS.items(), paths, strict=True):
        p = load_policy(str(path))
        assert not p.sample and p.policy_id == expected and p.actor.config.greedy_from_logits
        assert not p.actor.training and all(
            x.device.type == "cpu" and x.dtype == torch.float32 for x in p.actor.parameters()
        )
        with path.open("rb") as src:
            metadata[key] = dict(policy=p.policy_id, file=hashlib.file_digest(src, "sha256").hexdigest())
        models.append(p)
    a, b, w = [p.actor.state_dict() for p in models[:3]]
    avg = average_state_dicts([a, b])
    assert avg.keys() == w.keys() and len(w) == 660
    assert all(torch.equal(v, w[k]) for k, v in avg.items())
    return models, metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("players", nargs=4, type=Path, metavar="ACTOR", help="u14632 u16120 avg2 u16824")
    p.add_argument("--parts", type=int, default=PARTS)
    args = p.parse_args()
    assert (
        __debug__
        and 1 <= args.parts <= PARTS
        and engine_digest() == ENGINE
        and source_identity()["source_sha256"] == SOURCE
    )
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    models, metadata = players(args.players)
    (args.directory / "score").mkdir(exist_ok=True, parents=True)
    for part in range(args.parts):
        path = args.directory / f"score/part-{part:02}.json.gz"
        if path.exists():
            continue
        t = time.monotonic()
        data, views, paths = select(args.games, part)
        records = score(models, views)
        ref, deals = engine(), generate_deals(N, seed_for(part))
        for q, r in zip(data["rows"], records, strict=True):
            pos = Position(ref, deals[q["i"] % N], q)
            r["moves"] = [signature(pos.legal[k]) for k in r["choices"]]
        data.update(
            players=metadata,
            batch=BLOCK,
            order=ORDER,
            answers=records,
            torch=str(torch.__version__),
            numpy=np.__version__,
            threads=torch.get_num_threads(),
        )
        deposit(path, data)
        corrections = sum(r["batch"] is not None and r["choices"] != r["batch"] for r in records)
        print(
            part,
            len(views),
            sum(len(v.cand) for v in views),
            corrections,
            round(time.monotonic() - t, 2),
            flush=True,
        )


if __name__ == "__main__":
    main()
