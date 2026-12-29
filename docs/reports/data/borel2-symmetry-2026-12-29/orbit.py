"""Compare the 24 equivalent public views of a decision from a house first round."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import gd
import numpy as np
import torch

from decide import IDS, inputs
from draw import N, PARTS, ENGINE, SOURCE
from eval.exploration_audit import Transform, all_transforms, identity_key
from eval.policies import load_policy
from frames import Reader, View, find, source
from infra.history_artifacts import engine_digest, source_identity
from positions import engine, signature
from train.history_events import apply_and_observe

TRANSFORMS = [Transform(0)] + all_transforms()
CARDS = np.array([[tr.card(c) for c in range(54)] for tr in TRANSFORMS])
GROUPS = (
    [0],
    [i for i, t in enumerate(TRANSFORMS) if not t.shift],
    [i for i, t in enumerate(TRANSFORMS) if t.suits == TRANSFORMS[0].suits],
    list(range(len(TRANSFORMS))),
)
assert [len(x) for x in GROUPS] == [1, 6, 4, 24]
assert len(set(TRANSFORMS)) == 24


def align(scores):
    """Rows are identity, suits, seats and their Cartesian product."""
    return np.stack([scores[ids].mean(axis=0, dtype=np.float64) for ids in GROUPS])


def prefix(ref, deal, row, target):
    """Recover the action key and actor of each public event up to this decision."""
    state = gd.MatchState()
    ref.set_deal(state, deal)
    it = iter(row["picks"])
    actions = []
    for _ in range(target.stream.prefix):
        moves = ref.legal_actions(state)
        k = 0 if len(moves) == 1 and moves[0].is_pass else next(it)
        actions.append((state.to_move, identity_key(moves[k])))
        ref.apply(state, moves[k])
    legal = ref.legal_actions(state)
    assert len(legal) == len(target.cand) and state.to_move == target.seat
    return actions, legal


def rotate(ref, deal, history, legal, target, index):
    mapping = TRANSFORMS[index]
    state, reader = gd.MatchState(), Reader()
    ref.set_deal(state, mapping.deal(deal))
    for seat, key in history:
        assert state.to_move == mapping.seat(seat)
        transformed = mapping.key(key)
        moves = ref.legal_actions(state)
        chosen = next(m for m in moves if identity_key(m) == transformed)
        apply_and_observe(ref, state, chosen, [reader], forced=len(moves) == 1 and chosen.is_pass)
    assert state.to_move == mapping.seat(target.seat)
    assert reader.stream.prefix == target.stream.prefix
    moves = ref.legal_actions(state)
    by_key = {identity_key(m): i for i, m in enumerate(moves)}
    order = [by_key[mapping.key(identity_key(m))] for m in legal]
    assert sorted(order) == list(range(len(moves))) and len(by_key) == len(moves)
    back = mapping.inverse()
    assert all(
        back.key(identity_key(moves[k])) == identity_key(m) for k, m in zip(order, legal, strict=True)
    )
    visible = View.make(reader.stream, ref, state)
    assert np.array_equal(visible.sizes(), target.sizes())
    assert np.array_equal(visible.unseen()[CARDS[index]], target.unseen())
    if index == 0:
        assert visible.identity() == target.identity()
    return visible, order


@torch.inference_mode()
def predict(player, visible, order, width):
    actor = player.actor
    logits, belief = [], []
    for start in range(0, len(visible), width):
        x = inputs(player, visible[start : start + width])
        ranks = actor.rank_out()
        state = actor.decision_states(None, x, rank_out=ranks)
        score = actor.candidate_logits(
            state, x.cand, x.offsets, rows=x.rows, obs=x.obs, rank_tokens=actor.rank_tokens(ranks)
        )
        hand_logits = actor.belief_logits(state)
        assert score.dtype == hand_logits.dtype == torch.float32
        assert torch.isfinite(score).all() and torch.isfinite(hand_logits).all()
        logits.extend(np.split(score.numpy(), x.offsets[1:-1].numpy()))
        belief.extend(hand_logits.numpy())
    actions = np.take_along_axis(np.stack(logits), np.asarray(order), axis=1)
    guess = np.take_along_axis(np.stack(belief), CARDS[:, :, None], axis=1)
    return actions, guess


def score(ref, deal, row, target, player, index):
    history, legal = prefix(ref, deal, row, target)
    views, order = zip(*(rotate(ref, deal, history, legal, target, j) for j in range(24)), strict=True)
    width = max(1, min(24, 8192 // len(legal)))
    raw, prior = predict(player, views, order, width)
    chosen = align(raw)
    margin = np.diff(np.partition(chosen, -2)[:, -2:], axis=1).ravel()
    check = index % 17 == 0 or margin.min() < 0.001
    saved = dict(
        i=row["i"],
        t=target.stream.prefix,
        seat=target.seat,
        identity=target.identity().hex(),
        views=hashlib.sha256(b"".join(v.identity() for v in views)).hexdigest(),
        legal=[signature(m) for m in legal],
        width=width,
        batch=chosen.argmax(1).tolist(),
        gap=float(margin.min()),
        checked=bool(check),
    )
    if check:
        scores, single = predict(player, views, order, 1)
        saved.update(
            score_error=float(np.abs(raw - scores).max()),
            prior_error=float(np.abs(prior - single).max()),
        )
        assert saved["score_error"] < 0.001 and saved["prior_error"] < 0.001
        control = player.actor.score_candidates(inputs(player, [views[0]]))[0].detach().numpy()
        np.testing.assert_array_equal(control, scores[0])
        raw, prior = scores, single
    saved.update(picks=align(raw).argmax(1).tolist())
    return saved, raw, prior


def collect(games, part, limit, player, receipt):
    ref = engine()
    d, deals, digest = source(games, part)
    kept, skipped, scores, beliefs = [], [], [], []
    for deal, row in zip(deals, d["rows"], strict=True):
        if row["i"] % 4 != 1:
            continue
        target, why = find(ref, deal, row)
        if target is None:
            skipped.append((row["i"], why))
            continue
        rec, score_rows, prior = score(ref, deal, row, target, player, len(kept))
        kept.append(rec)
        scores.append(score_rows)
        beliefs.append(prior)
        if len(kept) == limit:
            break
    info = dict(
        part=part,
        draw=digest,
        source=SOURCE,
        engine=ENGINE,
        model=receipt,
        names=[t.label() for t in TRANSFORMS],
        groups=GROUPS,
        torch=str(torch.__version__),
        numpy=np.__version__,
        rows=kept,
        excluded=skipped,
    )
    return dict(
        meta=np.array(json.dumps(info, separators=(",", ":"), allow_nan=False)),
        actions=np.concatenate(scores, axis=1),
        belief=np.stack(beliefs),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--parts", type=int, default=PARTS)
    parser.add_argument("--limit", type=int, default=N // 4)
    args = parser.parse_args()
    assert __debug__ and engine_digest() == ENGINE and source_identity()["source_sha256"] == SOURCE
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    player = load_policy(str(args.model))
    assert player.policy_id == IDS["u16824"] and not player.sample and not player.actor.training
    assert player.actor.config.greedy_from_logits
    with args.model.open("rb") as f:
        receipt = dict(policy=player.policy_id, file=hashlib.file_digest(f, "sha256").hexdigest())
    for part in range(args.parts):
        out = args.path / f"part-{part:02}.npz"
        if out.exists():
            with np.load(out, allow_pickle=False) as data:
                info = json.loads(str(data["meta"]))
                assert info["model"] == receipt and info["part"] == part and info["engine"] == ENGINE
                assert len(info["rows"]) + len(info["excluded"]) == args.limit
            continue
        start = time.monotonic()
        sample = collect(args.games, part, args.limit, player, receipt)
        with out.open("xb") as f:
            np.savez_compressed(f, **sample)
        print(
            part,
            sample["belief"].shape[0],
            sample["actions"].shape[1],
            out.stat().st_size,
            round(time.monotonic() - start, 2),
            flush=True,
        )
    assert source_identity()["source_sha256"] == SOURCE


if __name__ == "__main__":
    with torch.inference_mode():
        main()
