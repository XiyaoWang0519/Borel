"""eval/paired.py and the per-deal records of eval/danlm/arena.py (no DanLM needed)."""
import gzip
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from eval import lineage_eval, paired
from eval.danlm.arena import Divergences, LockstepRound, score_duplicate
from train.history_model import checkpoint_payload, fresh_player, save_history_checkpoint
from tests.helpers import tiny_config

TINY = tiny_config(heads=2, critic_layers=1)


def leg(deal: int, side: str, reward: int | None, first: int = 0, failure: str | None = None,
        tribute: str = "none") -> dict:
    """One arena leg record; ``reward`` is our team's, ``first`` the first finisher."""
    ours = (0, 2) if side == "a" else (1, 3)
    rewards = [0] * 4
    if reward is not None:
        for seat in range(4):
            rewards[seat] = reward if seat in ours else -reward
    counts = {"our_candidate_unmatched": 2}
    if failure:
        counts[failure] = 1
    return {"id": f"deal-{deal}/{side}", "status": "mirror_failed" if failure else "ok",
            "seats": [], "finish_order": [first, (first + 1) % 4, (first + 2) % 4, (first + 3) % 4],
            "rewards": rewards, "our_order": None, "our_returns": None, "decisions": 50,
            "tribute": tribute, "finish_snapshots": [],
            "failure": {"kind": failure, "detail": "x", "decision": 7, "trick_reading": None}
            if failure else None,
            "divergences": {"counts": counts, "samples": {}}}


def arena_report(legs: dict[int, tuple], name: str, **identity) -> dict:
    """An arena duplicate report from {deal: (reward_a, reward_b, failure_a, failure_b)}."""
    records = []
    for deal, (ra, rb, fa, fb) in legs.items():
        records.append(leg(deal, "a", None if fa else ra, first=0 if (ra or 0) > 0 else 1,
                           failure=fa))
        records.append(leg(deal, "b", None if fb else rb, first=1 if (rb or 0) > 0 else 0,
                           failure=fb))
    report = {"mode": "duplicate", "checkpoint": name, "checkpoint_name": name,
              "danlm": "ckpts/x.pt", "seed": 5, "deals": len(legs), "tribute_fraction": 0.5,
              "deal_set_sha256": "d" * 64}
    report.update(identity)
    report.update(score_duplicate(records, len(legs), 5, 200))
    return report


def test_score_duplicate_keeps_every_deal_and_its_failures():
    report = arena_report({0: (2, -1, None, None), 1: (1, 3, None, None),
                           2: (1, 1, "their_choice_missing", None)}, "m")
    assert report["scored_deals"] == 2 and report["excluded_deals_mirror_failed"] == 1
    assert report["excluded_deal_ids"] == [2]
    assert report["failed_legs_by_kind"] == {"their_choice_missing": 1}
    assert report["levels_per_round"] == pytest.approx(((2 - 1) / 2 + (1 + 3) / 2) / 2)
    assert report["round_win_rate"] == 3 / 4
    rows = report["per_deal"]
    assert [r["deal"] for r in rows] == [0, 1, 2]
    assert rows[0]["score"] == 0.5 and rows[0]["round_wins"] == 1
    assert rows[2]["scored"] is False and rows[2]["score"] is None
    assert rows[2]["legs"][0]["failure"]["kind"] == "their_choice_missing"
    assert rows[2]["legs"][1]["reward"] == 1 and rows[2]["legs"][1]["status"] == "ok"
    assert rows[0]["legs"][0]["divergences"] == {"our_candidate_unmatched": 2}


def test_duplicate_finishing_order_checks_both_seatings_and_missing_data():
    a, b = leg(0, "a", 2), leg(0, "b", 3, first=1)
    b["finish_order"] = [1, 3, 2, 0]
    report = score_duplicate([a, b], 1, 11, include_order=True)
    report.update(checkpoint="fixture", deals=1, seed=11, danlm="test")
    assert paired._danlm_scores(report).scores[0] == 2.5
    second = report["per_deal"][0]["legs"][1]
    for order in ([1, 2, 3, 0], [0, 2, 3, 1], [1, 3, 2, 2], [True, 3, 2, 0], [1, 3], None):
        second["finish_order"] = order
        with pytest.raises(ValueError, match="finishing order"):
            paired._danlm_scores(report)
    del second["finish_order"]
    with pytest.raises(ValueError, match="mixed.*finishing order"):
        paired._danlm_scores(report)
    b["finish_order"] = [1, 2, 3, 0]
    with pytest.raises(ValueError, match="finishing order"):
        score_duplicate([a, b], 1, 11, include_order=True)


def test_failure_record_names_the_reading_earlier_in_the_trick():
    lockstep = LockstepRound.__new__(LockstepRound)
    lockstep.div, lockstep.round_id, lockstep.decisions = Divergences(), "r", 12
    lockstep.trick_reading = "theirs seat 1 Single(H5) -> Single(H5)"
    assert lockstep.fail("their_choice_missing", "seat 2 Single(S6)") == "mirror_failed"
    assert lockstep.failure == {"kind": "their_choice_missing", "detail": "seat 2 Single(S6)",
                                "decision": 12,
                                "trick_reading": "theirs seat 1 Single(H5) -> Single(H5)"}
    assert lockstep.div.counts == {"their_choice_missing": 1}


def test_paired_difference_on_common_deals_with_exclusions():
    a = arena_report({0: (2, -1, None, None), 1: (1, 3, None, None), 2: (1, 1, None, None),
                      3: (-2, -2, None, "to_move_mismatch")}, "A")
    b = arena_report({0: (1, -1, None, None), 1: (1, 1, None, None),
                      2: (1, 1, "their_choice_missing", None), 3: (-1, -1, None, None)}, "B")
    result = paired.compare(paired.deal_scores(a), paired.deal_scores(b), seed=1, samples=500)
    assert result["common_deals"] == 2 and result["deals"] == 4
    # Deal 0: 0.5 - 0.0, deal 1: 2.0 - 1.0.
    assert result["difference"]["mean"] == pytest.approx(0.75)
    assert result["a_levels_per_round"] == pytest.approx(1.25)
    assert result["excluded"]["a_only"] == [3] and result["excluded"]["b_only"] == [2]
    assert result["excluded"]["reasons"]["2"] == {"a": None, "b": ["their_choice_missing"]}
    assert result["difference_bound_if_excluded_scored"] == pytest.approx(
        [(1.5 - 12) / 4, (1.5 + 12) / 4])
    lo, hi = result["difference"]["bootstrap_95_ci"]
    assert 0.5 <= lo <= hi <= 1.0
    assert result["deal_set_verified"] is True


def test_paired_refuses_different_deal_sets_and_old_reports():
    a = arena_report({0: (1, 1, None, None), 1: (1, 1, None, None)}, "A")
    b = arena_report({0: (1, 1, None, None), 1: (1, 1, None, None)}, "B", seed=6)
    with pytest.raises(ValueError, match="same deals"):
        paired.compare(paired.deal_scores(a), paired.deal_scores(b))
    old = dict(a)
    del old["per_deal"]
    with pytest.raises(ValueError, match="per_deal"):
        paired.deal_scores(old)
    for bad in (None, "  ", 123):
        missing = paired.deal_scores(dict(a, deal_set_sha256=bad))
        with pytest.raises(ValueError, match="deal set hashes"):
            paired.compare(missing, missing)


def test_paired_lineage_reports_against_one_baseline(tmp_path):
    torch.set_num_threads(1)
    paths = {}
    for name, seed in (("x", 1), ("y", 2), ("z", 3)):
        actor, critic = fresh_player(TINY, seed)
        paths[name] = tmp_path / f"{name}.pt"
        save_history_checkpoint(paths[name], checkpoint_payload(actor, critic, lineage="t",
                                                                seed=seed))
    outputs = {}
    for name in ("x", "y"):
        outputs[name] = tmp_path / f"{name}-vs-z.json"
        assert lineage_eval.main(["--candidate", str(paths[name]), "--baseline", str(paths["z"]),
                                  "--output", str(outputs[name]), "--deals", "12", "--seed", "4",
                                  "--batch-size", "6", "--threads", "1"]) == 0
    x, y = (json.loads(outputs[n].read_text()) for n in ("x", "y"))
    assert x["excluded_deals"] == 0 and x["deal_set_sha256"] == y["deal_set_sha256"]
    result_path = tmp_path / "x-minus-y.json"
    # Comparing saved reports needs neither an engine build nor a training install.
    subprocess.run([
        sys.executable, "-c",
        "import sys; sys.modules.update(gd=None, torch=None); "
        "from eval.paired import main; raise SystemExit(main())",
        str(outputs["x"]), str(outputs["y"]), "--output", str(result_path), "--samples", "300",
    ], cwd=Path(__file__).resolve().parents[1], check=True, timeout=60)
    result = json.loads(result_path.read_text())
    expected = np.array(x["duplicates"]["pair_scores"]) - np.array(y["duplicates"]["pair_scores"])
    assert result["common_deals"] == 12 and result["kind"] == "lineage_eval"
    assert result["difference"]["mean"] == pytest.approx(expected.mean())
    assert result["a_levels_per_round"] == pytest.approx(x["mean_net_levels_per_round"])
    assert result["difference_bound_if_excluded_scored"] == pytest.approx(
        [expected.mean(), expected.mean()])
    same = paired.compare(paired.deal_scores(x), paired.deal_scores(x))
    assert same["difference"]["mean"] == 0 and same["deals_with_different_score"] == 0
    assert same["score_correlation"] == pytest.approx(1.0)
    assert same["difference"]["standard_error"] == 0 < same["unpaired_standard_error"]
    # A run against another baseline is a different yardstick.
    other = dict(y, baseline_sha256="0" * 64)
    with pytest.raises(ValueError, match="same deals"):
        paired.compare(paired.deal_scores(x), paired.deal_scores(other))


def _lineage_report():
    from eval.duplicate import DuplicateScore, RoundScore, summarize_duplicates

    three = RoundScore((0, 2, 1, 3), 0, 3, (3, -3, 3, -3), 60)
    two = RoundScore((1, 0, 3, 2), 1, 2, (-2, 2, -2, 2), 70)
    one = RoundScore((3, 0, 2, 1), 1, 1, (-1, 1, -1, 1), 80)
    pairs = [DuplicateScore(three, two), DuplicateScore(one, three)]
    return dict(candidate="a", baseline="b", baseline_sha256="b" * 64, baseline_policy_id="c" * 64,
                engine_digest="e" * 64, seed=0, deal_set_sha256="d" * 64, deals=2,
                duplicates=summarize_duplicates(pairs, bootstrap_samples=10))


def _match_report(wins=(2, 1, 0, 2), start=0):
    def match(seed, team, won):
        record = dict(seed=seed, agent_team=team, agent_won=won,
                      winner=team if won else 1 - team, rounds=15 + team)
        return dict(records=[record], matches=1, wins=int(won), rounds=record["rounds"])

    pairs = [dict(first=match(i, 0, w >= 1), swapped=match(i, 1, w == 2), win_rate=w / 2)
             for i, w in enumerate(wins, start)]
    return dict(_lineage_report(), seed=start, match_pairs=len(pairs),
                full_matches=dict(pairs=pairs, win_rate=sum(wins) / (2 * len(wins))))


def test_full_matches_group_all_four_outcomes_by_seed(tmp_path):
    x = _match_report()
    y = _match_report((1, 2, 0, 0))
    # Older lineage reports have no separate match count. The two
    # single-round samples do not need to match for a full-match comparison.
    del y["match_pairs"]
    y.update(candidate="y", deals=123, deal_set_sha256="9" * 64)
    y["full_matches"]["pairs"].reverse()
    a, b, out = tmp_path / "x.json.gz", tmp_path / "y.json", tmp_path / "paired.json"
    a.write_bytes(gzip.compress(json.dumps(x).encode()))
    b.write_text(json.dumps(y))
    subprocess.run([
        sys.executable, "-c",
        "import sys; sys.modules.update(gd=None, torch=None); "
        "from eval.paired import main; raise SystemExit(main())",
        str(a), str(b), "--matches", "--output", str(out), "--seed", "9", "--samples", "1000",
    ], check=True)
    result = json.loads(out.read_text())
    assert result["kind"] == "lineage_matches" and result["match_pairs"] == 4
    assert "deal_set_sha256" not in result["identity"]
    assert (result["a_win_rate"], result["b_win_rate"]) == (5 / 8, 3 / 8)
    diff = np.array([0.5, -0.5, 0, 1.0])
    interval = result["difference"]
    assert interval["mean"] == 0.25
    assert interval["standard_error"] == pytest.approx(diff.std(ddof=1) / 2)
    draws = np.random.default_rng(9).choice(diff, size=(1000, 4)).mean(1)
    np.testing.assert_allclose(interval["bootstrap_95_ci"], np.quantile(draws, [0.025, 0.975]))
    assert result["seeds_with_different_score"] == 3
    assert paired.compare_matches(y, x)["difference"]["mean"] == -0.25


@pytest.mark.parametrize("key,value", [
    ("baseline_sha256", "other"), ("baseline_policy_id", None), ("engine_digest", "different"),
    ("match_pairs", 3), ("match_pairs", 4.0), ("full_matches", None), ("seed", 1),
])
def test_match_comparison_needs_complete_reports_and_same_opponent(key, value):
    with pytest.raises(ValueError):
        paired.compare_matches(_match_report(), dict(_match_report(), **{key: value}))


@pytest.mark.parametrize("where,key,value", [
    ("record", "seed", 2), ("record", "seed", False), ("record", "agent_team", 0),
    ("record", "agent_won", False), ("record", "agent_won", 1), ("record", "winner", 0),
    ("record", "winner", True), ("record", "rounds", -1), ("leg", "records", []),
    ("leg", "rounds", 2), ("leg", "matches", 2), ("leg", "wins", 0),
    ("pair", "win_rate", 0.5), ("pair", "win_rate", True), ("full", "win_rate", 0),
])
def test_match_comparison_reconstructs_both_legs(where, key, value):
    x = _match_report()
    full = x["full_matches"]
    pair = full["pairs"][0]
    leg = pair["swapped"]
    dict(full=full, pair=pair, leg=leg, record=leg["records"][0])[where][key] = value
    with pytest.raises(ValueError):
        paired.compare_matches(x, x)


def test_match_comparison_rejects_repeated_incomplete_and_nonmatching_seeds():
    x = _match_report()
    pairs = x["full_matches"]["pairs"]
    pairs[-1] = pairs[0]  # keeps the aggregate win rate
    with pytest.raises(ValueError, match="seed"):
        paired.compare_matches(x, x)
    with pytest.raises(ValueError, match="at least two"):
        paired.compare_matches(_match_report((1,)), _match_report((2,)))
    for other in (_match_report((2, 1)), _match_report(start=1)):
        with pytest.raises(ValueError, match="same full match seeds"):
            paired.compare_matches(_match_report(), other)


@pytest.mark.parametrize("key", ["baseline_sha256", "baseline_policy_id", "engine_digest", "seed"])
def test_two_missing_lineage_identities_do_not_match(key):
    report = _lineage_report()
    report[key] = None
    with pytest.raises(ValueError, match="baseline|seed"):
        paired.deal_scores(report)


def test_legacy_lineage_verifies_the_evaluator_source_and_swapped_seats():
    report = _lineage_report()
    del report["baseline_policy_id"], report["engine_digest"]
    with pytest.raises(ValueError, match="evaluator source"):
        paired.deal_scores(report)
    report["evaluator"] = {"source_sha256": "1" * 64}
    scores = paired.deal_scores(report)
    assert scores.scores == {0: 2.5, 1: -2}
    assert scores.round_wins == {0: 2, 1: 0}
    assert paired.compare(scores, scores)["difference"]["mean"] == 0
    report["evaluator"]["source_sha256"] = "2" * 64
    with pytest.raises(ValueError, match="referee_source"):
        paired.compare(scores, paired.deal_scores(report))


@pytest.mark.parametrize("change", ["winner", "gain", "partner", "payoff_and_pair", "missing_leg",
                                    "repeat_seat", "bool_seat", "rounds", "mean"])
def test_lineage_checks_both_legs_against_finishing_order(change):
    report = _lineage_report()
    summary = report["duplicates"]
    result = summary["results"][0]
    if change == "payoff_and_pair":
        # The edited team returns and pair value agree, but the partner finished third.
        result["swapped"].update(gain=1, seat_return=[-1, 1, -1, 1])
        summary["pair_scores"][0] = 2
        summary["mean_net_levels_per_round"] = 0
    elif change == "missing_leg":
        del result["swapped"]
    elif change == "rounds":
        summary["rounds"] -= 1
    elif change == "mean":
        report["mean_net_levels_per_round"] = -1
    else:
        result["first"].update({
            "winner": {"winning_team": 1}, "gain": {"gain": 2},
            "partner": {"seat_return": [3, -3, -3, -3]},
            "repeat_seat": {"order": [0, 2, 2, 3]}, "bool_seat": {"order": [False, 2, 1, 3]},
        }[change])
    with pytest.raises(ValueError):
        paired.deal_scores(report)


def test_legacy_gd_comparison_needs_a_common_source_when_engine_digest_is_missing():
    a = arena_report({0: (1, 2, None, None), 1: (-2, 3, None, None)},
                     "a", referee="gd (house rules)", source_sha256="old", danlm_weights_sha256="1" * 64)
    scores = paired.deal_scores(a)
    assert paired.compare(scores, scores)["difference"]["mean"] == 0
    with pytest.raises(ValueError, match="referee_source"):
        paired.compare(scores, paired.deal_scores(dict(a, source_sha256="other")))
    with pytest.raises(ValueError, match="cannot verify gd"):
        paired.deal_scores(dict(a, source_sha256=None))
    with pytest.raises(ValueError, match="pure DanLM weight"):
        paired.deal_scores(dict(a, danlm_weights_sha256=None))


def _three_deals():
    from eval.danlm.arena import generate_deals
    from eval.duplicate import deal_set_sha256

    return arena_report({0: (2, -1, None, None), 1: (1, 3, None, None), 2: (-1, -1, None, None)},
                        "A", danlm_weights_sha256="1" * 64, referee="gd (house rules)",
                        deal_set_sha256=deal_set_sha256(generate_deals(3, 5, 0.5)),
                        elapsed_seconds=1, policy_id="p", source_sha256="s", engine_digest="e")


@pytest.mark.parametrize("change", ["missing", "duplicate", "score", "wins", "legs", "status", "nan", "id",
                                    "negative_win", "zero_loss", "bool_reward"])
def test_all_duplicate_report_readers_reject_bad_rows(change):
    from eval.danlm import pure_arena

    bad = _three_deals()
    rows = bad["per_deal"]
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows[1] = rows[0]
    elif change == "score":
        rows[0]["score"] = 0
    elif change == "wins":
        rows[0]["round_wins"] = 2
    elif change == "negative_win":
        rows[0]["legs"][0]["reward"] = -2
        rows[0]["score"] = -1.5  # The mean still agrees, but the leg says we won.
    elif change == "zero_loss":
        rows[0]["legs"][1]["reward"] = 0
        rows[0]["score"] = 1
    elif change == "bool_reward":
        rows[1]["legs"][0]["reward"] = True  # Compares equal to the original +1.
    elif change == "legs":
        rows[0]["legs"].pop()
    elif change == "status":
        rows[0].update(score=None, scored=False, round_wins=None)
        rows[0]["legs"][0].update(status="unfinished", reward=None, round_win=None)
    elif change == "nan":
        rows[0]["score"] = float("nan")
    else:
        rows[0]["deal"] = -1
    with pytest.raises(ValueError):
        paired.deal_scores(bad)
    with pytest.raises(ValueError):
        pure_arena.merge([bad])
    with pytest.raises(ValueError):
        pure_arena.compare(_three_deals(), bad)


def test_merge_checks_deal_set_total_and_order_and_recomputes_statistics():
    from eval.danlm import pure_arena

    a = _three_deals()
    with pytest.raises(ValueError, match="deal set"):
        pure_arena.merge([dict(a, deal_set_sha256="bad")])
    with pytest.raises(ValueError, match="expected 4"):
        pure_arena.merge([a], expected_deals=4)
    with pytest.raises(ValueError, match="tile the deals"):
        pure_arena.merge([a, a])
    with pytest.raises(ValueError, match="wrong deal set for shard at offset 3"):
        pure_arena.merge([a, dict(a, deal_offset=3)])
    b = dict(a, per_deal=a["per_deal"][::-1], levels_per_round=-9)
    merged = pure_arena.merge([b], expected_deals=3)
    assert merged["levels_per_round"] == a["levels_per_round"]
    assert merged["per_deal"] == a["per_deal"]
    assert pure_arena.compare(a, b)["legs_with_a_different_reward"] == 0


@pytest.mark.parametrize("field", ["danlm_weights_sha256", "referee", "wild_usage",
                                   "engine_digest", "deal_set_sha256"])
def test_pairing_checks_protocol_and_opponent(field):
    a = _three_deals()
    with pytest.raises(ValueError, match="same deals"):
        paired.compare(paired.deal_scores(a), paired.deal_scores(dict(a, **{field: "other"})))
    with pytest.raises(ValueError, match="both deal set hashes"):
        paired.compare(paired.deal_scores(a), paired.deal_scores(dict(a, deal_set_sha256=None)))


def test_danlm_cache_is_part_of_opponent_identity():
    from eval.danlm import pure_arena

    a = _three_deals()
    b = dict(a, evaluator={"danlm_cache": True})
    assert pure_arena.compare(a, b)["legs_with_a_different_reward"] == 0
    invalid = dict(a, evaluator={"danlm_cache": "false"})
    with pytest.raises(ValueError, match="cache setting"):
        paired.deal_scores(invalid)
    with pytest.raises(ValueError, match="cache setting"):
        pure_arena.merge([invalid])
    with pytest.raises(ValueError, match="danlm_cache"):
        paired.compare(paired.deal_scores(a), paired.deal_scores(b))
    with pytest.raises(ValueError, match="danlm_cache"):
        pure_arena.merge([a, dict(b, deal_offset=3)])


def test_duplicate_raw_leg_and_replaced_input_fail(tmp_path):
    from eval.inputs import EvaluationFile

    a, b = leg(0, "a", 1), leg(0, "b", 1)
    with pytest.raises(ValueError, match="two distinct legs"):
        score_duplicate([a, b, a], 1, 10)
    current, updated = tmp_path / "latest.pt", tmp_path / "new.pt"
    current.write_bytes(b"old")
    source = EvaluationFile(current)
    updated.write_bytes(b"new")
    updated.replace(current)
    with pytest.raises(ValueError, match="changed during evaluation"):
        source.digest()


def test_merge_checks_policy_identity_even_for_the_same_weights():
    from eval.danlm import pure_arena
    from eval.danlm.arena import generate_deals
    from eval.duplicate import deal_set_sha256

    a = _three_deals()
    b = dict(a, deal_offset=3, policy_id="other",
             deal_set_sha256=deal_set_sha256(generate_deals(6, 5, 0.5)[3:]))
    with pytest.raises(ValueError, match="policy_id"):
        pure_arena.merge([a, b])


def test_compare_uses_the_same_deals_for_both_means():
    from eval.danlm import pure_arena

    a = _three_deals()
    b = arena_report({0: (2, -1, None, None), 1: (1, 3, "failed", None),
                      2: (-1, -1, None, None)}, "B", deal_set_sha256=a["deal_set_sha256"])
    summary = pure_arena.compare(a, b)
    assert summary["deals_compared"] == 2
    assert summary["a_levels_per_round"] == summary["b_levels_per_round"] == -0.25
    assert summary["mean_difference_b_minus_a"] == 0
