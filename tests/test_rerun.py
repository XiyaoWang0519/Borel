"""Seat-model reruns (``eval/rerun.py``, Borel 2 component 1).

Acceptance of the brief (docs/reports/borel2-components-brief-2026-12-16.md,
section 4): replaying a point with the original draws repeats the original's
choices and round result; branch order, batch size and batching with other
branches change nothing; a point's hands, level, public record and seat are the
original's; swapping the seat models swaps the identities; one model in four
seats makes the old ``eval.q_offline.Rerunner``'s choices; points in round 2
and later, after a tribute and after a seat has finished are covered.
"""
from __future__ import annotations

import random

import numpy as np
import pytest

from eval.q_offline import stream_equal
from eval.rerun import (RerunPoint, SeatRerunner, all_greedy, load_points, points_of,
                        replay_matches_original, save_points, seat_specs, stream_from_record)


def _checkpoint(tmp_path_factory, name: str, seed: int, **overrides) -> str:
    import torch

    from tests.helpers import tiny_config
    from train.history_model import checkpoint_payload, fresh_player, save_history_checkpoint

    torch.set_num_threads(1)
    actor, critic = fresh_player(tiny_config(**overrides), seed=seed)
    path = tmp_path_factory.mktemp("rerun") / f"{name}.pt"
    save_history_checkpoint(path, checkpoint_payload(actor, critic, lineage="test", seed=seed))
    return str(path)


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    return {"A": _checkpoint(tmp_path_factory, "a", 5), "B": _checkpoint(tmp_path_factory, "b", 6)}


@pytest.fixture(scope="module")
def runner(checkpoints):
    return SeatRerunner.from_checkpoints(checkpoints)


@pytest.fixture(scope="module")
def recorded(runner):
    """Three matches of up to three rounds, A and B alternating, mixed seat rules."""
    seats = seat_specs(["A", "B", "A", "B"], ["sample", "greedy", "greedy", "sample"])
    branches = [runner.new_match(100 + m, seats, rng=np.random.default_rng([1, m]), max_rounds=3,
                                 point_rng=random.Random(m), point_rate=0.25) for m in range(3)]
    runner.run(branches)
    points = [p for m, b in enumerate(branches) for p in points_of(b, m)]
    return branches, points


def _special(points):
    later = [p for p in points if p.round_index >= 1]
    tribute = [p for p in later if p.match_state().tribute_moves]
    finished = [p for p in points if any(s >= 0 for s in p.match_state().order)]
    return later, tribute, finished


def test_points_cover_later_rounds_tribute_and_finished_seats(recorded) -> None:
    _, points = recorded
    later, tribute, finished = _special(points)
    assert later and tribute and finished


def test_replay_with_the_original_draws_repeats_the_original(runner, recorded) -> None:
    _, points = recorded
    later, tribute, finished = _special(points)
    picked = {p.key: p for p in (*points[:4], *later[:4], *tribute[:3], *finished[:3])}
    for point in picked.values():
        assert replay_matches_original(runner, point), point.key


def test_point_state_is_the_original_state(runner, recorded) -> None:
    import gd

    _, points = recorded
    for point in points[:12]:
        b = runner.branch(point)
        root = point.match_state()
        assert b.state.serialize() == point.state
        for s in range(4):
            assert list(b.state.hand(s)) == list(root.hand(s))
        assert b.state.level == root.level and b.state.to_move == point.seat
        assert b.state.round_index == point.round_index
        assert int(b.state.phase) == int(gd.Phase.Play)
        assert stream_equal(b.stream, stream_from_record(point.stream))
        assert b.stream.prefix == len(point.stream["tokens"])
        # the stored candidates are the legal list of the stored state
        assert [a.as_tuple() for a in runner.engine.legal_actions(b.state)] == point.candidates


def test_branch_order_and_batching_do_not_change_results(runner, recorded) -> None:
    _, points = recorded
    chosen = points[:5]
    together = runner.expand(chosen, max_candidates=3)
    alone = [runner.expand([p], max_candidates=3)[0] for p in chosen]
    backwards = runner.expand(chosen[::-1], max_candidates=3)[::-1]
    for a, b, c in zip(together, alone, backwards):
        assert a == b == c


def test_expand_reports_each_candidate_and_the_difference_to_the_top(runner, recorded) -> None:
    _, points = recorded
    point = next(p for p in points if len(p.candidates) >= 3)
    row = runner.expand([point], candidates=[[point.chosen, point.chosen, 1, 0]])[0]
    picked = row["greedy_candidates"]
    assert picked[0] == point.top and len(picked) == len(set(picked))
    assert set(picked) == {point.top, point.chosen, 0, 1}
    top = picked.index(point.top)
    assert row["greedy_diff_vs_top"][top] == 0
    assert row["greedy_diff_vs_top"] == [r - row["greedy_returns"][top] for r in row["greedy_returns"]]
    # deterministic: the same expansion twice is identical
    assert runner.expand([point], candidates=[[point.chosen, 1, 0]])[0] == row
    # the sampled continuation lives in its own fields
    sampled = runner.resample(point, point.chosen, 3, [7])
    assert not set(sampled) & {k for k in row if k.startswith("greedy_")}
    assert len(sampled["resample_returns"]) == 3


def test_swapping_seat_models_swaps_identities(runner, recorded) -> None:
    _, points = recorded
    point = points[0]
    mover_model = point.seats[point.seat]["model"]
    other = "B" if mover_model == "A" else "A"
    b = runner.branch(point)
    own = runner._forward(mover_model, [b])[0]
    np.testing.assert_array_equal(own.probs, point.probs)
    assert runner._forward(other, [b])[0].probs.tolist() != point.probs.tolist()
    assert point.seats[point.seat]["model_digest"] == runner.identities[mover_model]["model_digest"]
    swapped = seat_specs(["B", "A", "B", "A"], ["greedy"] * 4)
    branch = runner.new_match(7, swapped, max_rounds=1, point_rng=random.Random(0), point_rate=1.0)
    runner.run([branch])
    for p in points_of(branch):
        assert p.seats[p.seat]["model"] == ("B" if p.seat % 2 == 0 else "A")
        assert [s["model"] for s in p.seats] == ["B", "A", "B", "A"]


def test_one_model_in_four_seats_makes_the_old_rerunners_choices(checkpoints) -> None:
    from eval.q_offline import Rerunner, make_deal

    old = Rerunner(checkpoints["A"], threads=1)
    new = SeatRerunner.from_checkpoints({"A": checkpoints["A"]})
    for d, greedy in enumerate([(False,) * 4, (False, True, True, False), (True, False, True, True)]):
        deal = make_deal(random.Random(10 + d), 0.5)
        a = old.new_round(deal, greedy, np.random.default_rng([3, d]))
        old.run([a])
        b = new.new_round(deal, seat_specs(["A"] * 4, ["greedy" if g else "sample" for g in greedy]),
                          rng=np.random.default_rng([3, d]))
        new.run([b])
        assert a.choices == b.choices and a.result == b.result


def test_points_survive_disk_and_continue(runner, recorded, tmp_path) -> None:
    _, points = recorded
    path = tmp_path / "points.pkl"
    save_points(path, points[:6], {"note": "test"})
    loaded, meta = load_points(path)
    assert meta == {"note": "test"} and len(loaded) == 6
    for a, b in zip(points[:6], loaded):
        assert a.key == b.key and a.state == b.state and a.candidates == b.candidates
        np.testing.assert_array_equal(a.probs, b.probs)
        assert replay_matches_original(runner, b)
    with pytest.raises(ValueError):
        RerunPoint.from_record({"schema": "other"})


def test_rerun_accepts_verified_actor_export_and_preserves_actions(checkpoints, tmp_path) -> None:
    import torch
    from eval.export_actor import export_actor
    from train.ckpt import load_checkpoint, save_checkpoint

    source, artifact = tmp_path / "source.pt", tmp_path / "model.actor.pt"
    payload = load_checkpoint(checkpoints["A"])
    payload["config"]["wild_usage"] = "minimal"
    save_checkpoint(source, payload)
    export_actor(source, artifact)
    full = SeatRerunner.from_checkpoints({"A": str(source)})
    exported = SeatRerunner.from_checkpoints({"A": str(artifact)})
    assert exported.identities["A"]["wild_usage"] == "minimal"
    seats = seat_specs(["A"] * 4, ["sample"] * 4)
    b = full.new_match(5, seats, rng=np.random.default_rng(3), max_rounds=1,
                       point_rng=random.Random(1), point_rate=1.0)
    full.run([b])
    assert replay_matches_original(exported, points_of(b)[0])
    edited = torch.load(artifact, weights_only=True)
    edited["model"]["bos"] += 1
    torch.save(edited, artifact)
    with pytest.raises(ValueError, match="identity"):
        SeatRerunner.from_checkpoints({"A": str(artifact)})


@pytest.mark.parametrize("change", ["model_digest", "policy_id", "wild_usage"])
def test_rerun_rejects_replaced_checkpoint(checkpoints, tmp_path, change) -> None:
    from eval.rerun import main
    from train.ckpt import load_checkpoint, save_checkpoint

    path = tmp_path / "latest.pt"
    payload = load_checkpoint(checkpoints["A"])
    save_checkpoint(path, payload)
    runner = SeatRerunner.from_checkpoints({"M": str(path)})
    seats = seat_specs(["M"] * 4, ["sample"] * 4)
    b = runner.new_match(7, seats, rng=np.random.default_rng(7), max_rounds=1,
                         point_rng=random.Random(1), point_rate=1.0)
    runner.run([b])
    points = tmp_path / "saved.pkl"
    save_points(points, points_of(b)[:1])
    if change == "model_digest":
        payload = load_checkpoint(checkpoints["B"])
    elif change == "policy_id":
        payload["model_config"]["negative_slope"] = 0.1
    else:
        payload["config"]["wild_usage"] = "minimal"
    save_checkpoint(path, payload)
    with pytest.raises(ValueError, match=change):
        main(["expand", "--points", str(points), "--threads", "1",
              "--output", str(tmp_path / "bad.json")])


def test_round_summary_points_replay(tmp_path_factory) -> None:
    path = _checkpoint(tmp_path_factory, "summary", 9, private_decoder_layers=1,
                       round_summary_tokens=4)
    runner = SeatRerunner.from_checkpoints({"S": path})
    seats = seat_specs(["S"] * 4, ["sample", "greedy", "sample", "greedy"])
    branch = runner.new_match(42, seats, rng=np.random.default_rng(0), max_rounds=3,
                              point_rng=random.Random(1), point_rate=0.2)
    runner.run([branch])
    points = [p for p in points_of(branch) if p.round_index >= 1]
    assert points
    for point in points[:4]:
        assert replay_matches_original(runner, point)
        # the recomputed probabilities at the point equal the original's (same summaries)
        np.testing.assert_array_equal(runner._forward("S", [runner.branch(point)])[0].probs,
                                      point.probs)


def test_cli_record_expand_check(checkpoints, tmp_path) -> None:
    import json

    from eval.rerun import main

    points = tmp_path / "points.pkl"
    seats = [f"{checkpoints['A']}:sample", f"{checkpoints['B']}:greedy",
             f"{checkpoints['A']}:greedy", f"{checkpoints['B']}:greedy"]
    assert main(["record", *sum([["--seat", s] for s in seats], []), "--matches", "1",
                 "--max-rounds", "1", "--point-rate", "0.2", "--threads", "1",
                 "--output", str(points)]) == 0
    assert main(["check", "--points", str(points), "--threads", "1"]) == 0
    out = tmp_path / "expand.json"
    assert main(["expand", "--points", str(points), "--candidates", "2", "--threads", "1",
                 "--output", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["rows"] and report["meta"]["models"]
    assert all(r["greedy_diff_vs_top"][0] == 0 for r in report["rows"])


def test_all_greedy_branches_are_deterministic(runner, recorded) -> None:
    _, points = recorded
    point = points[2]
    a, b = (runner.branch(point, all_greedy(point.seat_specs())) for _ in range(2))
    runner.run([a])
    runner.run([b])
    assert a.choices == b.choices and a.result == b.result and not a.draws
