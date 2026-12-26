"""Exploration audit (``eval/exploration_audit.py``, Borel 2 component 2).

Acceptance of the brief (docs/reports/borel2-components-brief-2026-12-16.md,
section 5): every subcommand has a tiny-model smoke test and its grouping and
statistics are checked on hand-made data; intervals resample whole deals; the
symmetry transform checks itself (legal positions, one-to-one candidates, the
inverse restores the round), including a double tribute.
"""
from __future__ import annotations

import json
import random
from types import SimpleNamespace

import numpy as np
import pytest

from eval import exploration_audit as ea


def _checkpoint(tmp_path_factory, name: str, seed: int) -> str:
    import torch

    from tests.helpers import tiny_config
    from train.history_model import checkpoint_payload, fresh_player, save_history_checkpoint

    torch.set_num_threads(1)
    actor, critic = fresh_player(tiny_config(), seed=seed)
    path = tmp_path_factory.mktemp("audit") / f"{name}.pt"
    save_history_checkpoint(path, checkpoint_payload(actor, critic, lineage="test", seed=seed))
    return str(path)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return _checkpoint(tmp_path_factory, "a", 5)


@pytest.fixture(scope="module")
def runner(checkpoint):
    from eval.rerun import SeatRerunner

    return SeatRerunner.from_checkpoints({"M": checkpoint})


# ---- statistics on hand-made data ------------------------------------------------------

def test_cluster_interval_resamples_whole_deals() -> None:
    values = [1, 1, 1, 0, 0, 0]
    mean, low, high = ea.cluster_interval(values, ["a", "a", "a", "b", "b", "b"], seed=1)
    assert mean == 0.5 and low == 0.0 and high == 1.0       # two deals: 0, 0.5 or 1
    _, low_i, high_i = ea.cluster_interval(values, list("abcdef"), seed=1)
    assert high_i - low_i < high - low                      # independent rows look narrower
    # Decision-weighted: a deal with more decisions weighs more.
    assert ea.cluster_interval([1, 0, 0, 0], ["a", "b", "b", "b"])[0] == 0.25
    assert ea.cluster_interval([2.0, 2.0], ["a", "a"]) == (2.0, 2.0, 2.0)
    assert np.isnan(ea.cluster_interval([], [])[0])


def test_cluster_interval_matches_one_draw_matrix_across_partial_blocks() -> None:
    values = np.array([0.5, 0.25, -2.0, 3.0, 0.0, 1.0])
    groups = [0, 0, 1, 2, 2, 2]
    picks = np.random.default_rng(17).integers(0, 3, size=(513, 3))
    estimates = (np.bincount(groups, weights=values)[picks].sum(1)
                 / np.bincount(groups)[picks].sum(1))
    result = ea.cluster_interval(values, groups, samples=513, seed=17)
    assert result == (values.mean(), *np.quantile(estimates, [0.025, 0.975]))


def test_probability_and_suit_variant_statistics() -> None:
    probs = np.array([0.1, 0.5, 0.2, 0.15, 0.05])
    stats = ea.probability_stats(probs, chosen=3)
    assert stats["top"] == 0.5 and stats["rank"] == 2
    assert stats["outside_top3"] == pytest.approx(0.15)
    assert "rank" not in ea.probability_stats(probs, None)
    # Level 5: the wild card is the heart five (5 * 4 + 1 = 21).
    candidates = [("Single", 5, (20,)), ("Single", 5, (22,)), ("Single", 5, (21,)),
                  ("Pair", 6, (24, 27)), ("Pair", 6, (21, 24)), ("Single", 14, (53,))]
    keys = ea.variant_keys(candidates, level=5)
    assert keys[0] == keys[1] != keys[2]                    # suits merge; the wild card does not
    assert keys[3] != keys[4]                               # the pair with the wild card stays apart
    assert keys[5] == ("Single", "14", (14,))               # red joker ranks after the black one
    merged = ea.merged_stats(np.array([0.3, 0.2, 0.1, 0.25, 0.05, 0.1]), keys, chosen=1)
    assert merged["plays"] == 5 and merged["top"] == pytest.approx(0.5) and merged["rank"] == 0
    assert merged["outside_top3"] == pytest.approx(0.15)


def test_bucket_and_group_report() -> None:
    assert [ea.bucket(n, ea.CANDIDATE_BUCKETS) for n in (2, 3, 5, 6, 30, 31, 400)] == [
        "2-2", "3-5", "3-5", "6-10", "11-30", "31+", "31+"]
    assert [ea.bucket(n, ea.CARD_BUCKETS) for n in (1, 5, 6, 18, 19, 27)] == [
        "1-5", "1-5", "6-10", "11-18", "19-27", "19-27"]

    def row(deal, lead, cands, cards, near, sampled, top, rank):
        stats = {"top": top, "outside_top3": 1 - top, **({"rank": rank} if sampled else {})}
        return ea.DecisionRow(deal, lead, cands, cards, near, sampled, stats,
                              {**stats, "plays": cands})

    rows = [row("d1", True, 2, 3, True, True, 0.9, 0), row("d1", False, 8, 20, False, False, 0.4, 0),
            row("d2", False, 40, 12, False, True, 0.2, 4), row("d2", True, 2, 3, True, True, 0.6, 1)]
    report = ea.group_report(rows)
    assert report["all"]["all"]["raw"]["top"]["mean"] == pytest.approx(0.525)
    assert report["lead"]["lead"]["raw"]["top"]["mean"] == pytest.approx(0.75)
    assert report["lead"]["follow"]["raw"]["top"]["n"] == 2
    assert set(report["candidates"]) == {"2-2", "6-10", "31+"}
    assert set(report["cards_left"]) == {"1-5", "11-18", "19-27"}
    assert report["near_finish"]["someone_near_finish"]["raw"]["top"]["n"] == 2
    ranks = report["all"]["all"]["raw"]["sampled_rank"]          # only the 3 sampled rows
    assert ranks["rank_0"]["n"] == 3 and ranks["rank_0"]["mean"] == pytest.approx(1 / 3)
    assert ranks["rank_1"]["mean"] == pytest.approx(1 / 3)
    assert ranks["rank_3_or_more"]["mean"] == pytest.approx(1 / 3)
    assert "sampled_rank" not in report["candidates"]["6-10"]["raw"]   # a greedy seat only
    assert report["all"]["all"]["merged"]["plays"]["mean"] == pytest.approx(13)


def test_calibration_and_critic_report() -> None:
    t = np.array([-2.0, 0.0, 1.0, 3.0])
    assert ea.calibration(t, t) == {"n": 4, "bias": 0.0, "mse": 0.0, "slope": 1.0}
    assert ea.calibration(2 * t, t)["slope"] == pytest.approx(0.5)
    shifted = ea.calibration(t + 1, t)
    assert shifted["bias"] == pytest.approx(1.0) and shifted["mse"] == pytest.approx(1.0)
    rows = [{"deal": d, "cards_left": c, "value": v, "return": v}
            for d, c, v in [("a", 3, 1.0), ("a", 20, -1.0), ("b", 3, 2.0), ("b", 8, 0.0),
                            ("c", 25, 3.0), ("c", 4, -2.0)]]
    report = ea.critic_report(rows, samples=50)
    assert report["all"]["bias"] == 0.0 and report["all"]["slope"] == pytest.approx(1.0)
    assert report["all"]["deals"] == 3 and report["all"]["bias_ci95"] == [0.0, 0.0]
    assert report["1-5"]["n"] == 3 and report["6-10"] == {"n": 1}


def test_classify_points_and_cost_report() -> None:
    def point(key, mode, top, chosen):
        probs = np.array([top, 1 - top]) if top < 1 else np.array([1.0, 0.0])
        return SimpleNamespace(key=key, seat=0, seats=[{"mode": mode}], probs=probs,
                               chosen=chosen, top=0)

    points = [point("h", "sample", 0.55, 1), point("c", "sample", 0.95, 0),
              point("m", "sample", 0.7, 0), point("g", "greedy", 0.3, 0)]
    classes = ea.classify_points(points, hesitant=0.6, confident=0.9, per_class=0, seed=0)
    assert [p.key for p in classes["hesitant"]] == ["h"]
    assert [p.key for p in classes["confident"]] == ["c"]
    assert sorted(p.key for p in classes["random"]) == ["c", "h", "m"]   # greedy seats left out
    assert len(ea.classify_points(points, 0.6, 0.9, per_class=2, seed=0)["random"]) == 2
    rows = {"hesitant": [{"deal": "a", "drawn_is_top": False, "drawn_minus_top": -2.0, "steps": 5},
                         {"deal": "a", "drawn_is_top": True, "drawn_minus_top": 0.0, "steps": 4},
                         {"deal": "b", "drawn_is_top": False, "drawn_minus_top": 1.0, "steps": 3}],
            "confident": []}
    report = ea.cost_report(rows)
    hes = report["hesitant"]
    assert hes["n"] == 3 and hes["deals"] == 2 and hes["steps"] == 12
    assert hes["drawn_minus_top"]["mean"] == pytest.approx(-1 / 3)
    assert hes["per_deal_mean"] == pytest.approx((-1.0 + 1.0) / 2)
    assert hes["drawn_not_top"]["mean"] == pytest.approx(2 / 3)
    assert hes["drawn_minus_top_when_not_top"]["mean"] == pytest.approx(-0.5)
    assert len(hes["per_deal_mean_ci95"]) == 2
    assert report["confident"] == {"n": 0}


# ---- transforms ------------------------------------------------------------------------

def test_transforms_are_invertible_and_keep_hearts() -> None:
    every = ea.all_transforms()
    assert len(every) == 23 and len(set(every)) == 23
    assert [sum(t.kind == k for t in every) for k in ("rotation", "suits", "both")] == [3, 5, 15]
    for t in every:
        back = t.inverse()
        assert all(back.card(t.card(c)) == c for c in range(54))
        assert all(back.seat(t.seat(s)) == s for s in range(4))
        assert all(t.card(c) % 4 == 1 for c in range(1, 52, 4))    # hearts stay hearts
        assert all(t.card(c) // 4 == c // 4 for c in range(52))    # ranks never move
        assert t.card(52) == 52 and t.card(53) == 53
    with pytest.raises(ValueError):
        ea.Transform(0, (1, 0, 2, 3))                               # hearts must stay
    picked = ea.pick_transforms(random.Random(0), 2)
    assert [t.kind for t in picked] == ["rotation"] * 2 + ["suits"] * 2 + ["both"] * 2


def test_transformed_deal_moves_seats_and_team_fields() -> None:
    import gd

    rng = random.Random(4)
    deal = ea.make_deal(rng, 1.0)
    deal.team_levels = [3, 7]
    deal.level = 3
    deal.owner = 0
    deal.fails = [1, 0]
    t = ea.Transform(1, (2, 1, 3, 0))
    out = t.deal(deal)
    assert out.team_levels == [7, 3] and out.fails == [0, 1] and out.owner == 1
    assert out.prev_order == [t.seat(s) for s in deal.prev_order]
    for s in range(4):
        assert out.hands[t.seat(s)] == sorted(t.card(c) for c in deal.hands[s])
    even = ea.Transform(2).deal(deal)
    assert even.team_levels == [3, 7] and even.owner == 0
    state = gd.MatchState()
    gd.Engine().set_deal(state, out)        # a legal deal for the engine


def _double_tribute_deal(seed: int):
    """A deal opening with a double tribute: seats 0 and 2 finished first and second,
    and the losing team does not hold both red jokers."""
    rng = random.Random(seed)
    while True:
        deal = ea.make_deal(rng, 0.0)
        hands = deal.hands
        if sum(h.count(53) for h in (hands[1], hands[3])) < 2:
            deal.leader = -1
            deal.prev_order = [0, 2, 1, 3]
            return deal


def test_symmetry_self_checks_pass_including_a_double_tribute(runner) -> None:
    import gd

    deals = [_double_tribute_deal(3), ea.make_deal(random.Random(9), 0.0)]
    rows, checks = ea.symmetry_rows(runner, deals, seed=2, per_kind=0)
    assert checks["problems"] == []
    assert checks["identity_identical"] == 2 and checks["identity_max_abs"] <= ea.IDENTITY_TOLERANCE
    assert checks["transforms"] == 46 and checks["inverse_identical"] == 46
    assert {r["kind"] for r in rows} == {"rotation", "suits", "both"}
    assert len(rows) == 23 * checks["decisions"]
    assert all(0.0 <= r["tv"] <= 1.0 for r in rows)
    # The first deal really had two simultaneous tributes.
    original = ea.drive(runner, [ea.record_round(runner.engine, deals[0], "M",
                                                 np.random.default_rng([2, 0]))])[0]
    tribute = [s for s in original.steps if s.phase == int(gd.Phase.Tribute)]
    assert len(tribute) == 2 and {s.seat for s in tribute} == {1, 3}
    report = ea.symmetry_report(rows)
    assert report["rotation"]["decisions"] == 3 * checks["decisions"]
    assert report["both"]["tv"]["deals"] == 2


def test_symmetry_check_catches_a_broken_replay(runner) -> None:
    deal = ea.make_deal(random.Random(5), 0.0)
    original = ea.drive(runner, [ea.record_round(runner.engine, deal, "M",
                                                 np.random.default_rng(1))])[0]
    steps = list(original.steps)
    k = next(i for i, s in enumerate(steps) if s.decision)
    bad = ea.Step(steps[k].seat, steps[k].phase, steps[k].key, steps[k].legal[:-1], True)
    out = ea.drive(runner, [ea.replay_round(runner.engine, deal, steps[:k] + [bad] + steps[k + 1:],
                                            ea.Transform(1), "M")])[0]
    assert out.problems and "one to one" in out.problems[0]
    wrong_seat = ea.Step((steps[0].seat + 1) % 4, *list(vars(steps[0]).values())[1:])
    out = ea.drive(runner, [ea.replay_round(runner.engine, deal, [wrong_seat] + steps[1:],
                                            ea.Transform(0), "M")])[0]
    assert out.problems and "mover or phase" in out.problems[0]
    out = ea.drive(runner, [ea.replay_round(runner.engine, deal, steps[:-3], ea.Transform(2),
                                            "M")])[0]
    assert out.problems == ["the transformed round and the original end differently"]


# ---- smoke tests on a tiny model -----------------------------------------------------

def _run(argv: list[str]) -> dict:
    assert ea.main(argv) == 0
    return json.loads(open(argv[argv.index("--output") + 1]).read())


def _meta_ok(report: dict, command: str) -> None:
    meta = report["meta"]
    assert meta["command"] == command and meta["seed"] == 11
    assert all(m["model_digest"] for m in meta["models"].values())
    assert set(meta["source"]) == {"revision", "dirty", "source_sha256"}


def test_distribution_smoke(checkpoint, tmp_path) -> None:
    seats = [f"{checkpoint}:{m}" for m in ("sample", "greedy", "sample", "greedy")]
    report = _run(["distribution", *[a for s in seats for a in ("--seat", s)], "--matches", "2",
                   "--max-rounds", "2", "--seed", "11", "--threads", "1",
                   "--output", str(tmp_path / "d.json")])
    _meta_ok(report, "distribution")
    assert report["decisions"] > 50 and report["deals"] >= 2
    groups = report["groups"]
    assert set(groups) == {"all", "lead", "candidates", "cards_left", "near_finish"}
    assert set(groups["lead"]) == {"lead", "follow"}
    everything = groups["all"]["all"]
    assert everything["raw"]["top"]["n"] == report["decisions"]
    assert 0 < everything["raw"]["sampled_rank"]["rank_0"]["n"] < report["decisions"]
    assert everything["merged"]["top"]["mean"] >= everything["raw"]["top"]["mean"]


def test_cost_smoke(checkpoint, tmp_path) -> None:
    from eval import rerun

    points = tmp_path / "p.npz"
    seats = [f"{checkpoint}:{m}" for m in ("sample", "greedy", "sample", "greedy")]
    assert rerun.main(["record", *[a for s in seats for a in ("--seat", s)], "--matches", "2",
                       "--max-rounds", "2", "--point-rate", "0.2", "--threads", "1",
                       "--output", str(points)]) == 0
    report = _run(["cost", "--points", str(points), "--per-class", "6", "--seed", "11",
                   "--threads", "1", "--hesitant", "0.6", "--confident", "0.2",
                   "--output", str(tmp_path / "c.json")])
    _meta_ok(report, "cost")
    assert report["classes"]["random"]["n"] == 6
    rows = [r for rows in report["rows"].values() for r in rows]
    assert rows and all(r["drawn_minus_top"] == 0.0 for r in rows if r["drawn_is_top"])
    assert all(float(r["drawn_minus_top"]).is_integer() for r in rows)


def test_symmetry_and_critic_smoke(checkpoint, tmp_path) -> None:
    report = _run(["symmetry", "--checkpoint", checkpoint, "--deals", "2", "--per-kind", "1",
                   "--seed", "11", "--threads", "1", "--output", str(tmp_path / "s.json")])
    _meta_ok(report, "symmetry")
    assert report["checks"]["problems"] == [] and report["checks"]["inverse_identical"] == 6
    assert set(report["kinds"]) == {"rotation", "suits", "both"}
    report = _run(["critic", "--checkpoint", checkpoint, "--matches", "2", "--max-rounds", "2",
                   "--seed", "11", "--threads", "1", "--output", str(tmp_path / "k.json")])
    _meta_ok(report, "critic")
    by = report["by_cards_left"]
    assert by["all"]["n"] == report["decisions"] > 20
    assert sum(by[k].get("n", 0) for k in ("1-5", "6-10", "11-18", "19-27")) == by["all"]["n"]


def test_critic_rows_feed_the_critic_the_movers_view(checkpoint, runner) -> None:
    import torch

    from eval.rerun import seat_specs
    from train.history_model import load_history_checkpoint

    _, critic, _ = load_history_checkpoint(checkpoint)
    critic.eval()
    calls = []

    class Spy(torch.nn.Module):
        def __init__(self, inner) -> None:
            super().__init__()
            self.inner = inner
            self.config = inner.config

        def forward(self, obs, hidden):
            calls.append((obs.clone(), hidden.clone()))
            return self.inner(obs, hidden)

    rows = ea.critic_rows(runner, Spy(critic), seat_specs(["M"] * 4, ["sample"] * 4), 1, 3, 1)
    obs = torch.cat([c[0] for c in calls])
    hidden = torch.cat([c[1] for c in calls])
    assert len(rows) == len(obs) > 10 and hidden.shape[1] == 3 * 54
    with torch.inference_mode():
        values = critic(obs, hidden).double().numpy()
    assert np.allclose([r["value"] for r in rows], values)
    # One round, one result: every row of a team carries its sign, the other team the opposite.
    returns = {float(r["return"]) for r in rows}
    assert len(returns) == 2 and sum(returns) == 0 and all(x.is_integer() for x in returns)
    # The hidden input holds the other three seats' cards: 108 cards less the mover's own
    # and everything played so far, never more than 81.
    assert float(hidden.sum(1).max()) <= 81
