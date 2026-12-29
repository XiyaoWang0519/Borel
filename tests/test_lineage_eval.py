"""eval/lineage_eval.py: a checkpoint against itself scores exactly zero; output fields."""
import json

import pytest
import torch

from eval import lineage_eval
from eval.duplicate import summarize_match_pairs
from train.history_model import checkpoint_payload, fresh_player, save_history_checkpoint
from tests.helpers import tiny_config

TINY = tiny_config(heads=2, critic_layers=1)


@pytest.mark.parametrize("count", [-1, True, 1.0])
def test_reject_invalid_pair_count_before_model_load(count):
    with pytest.raises(ValueError, match="match_pairs"):
        lineage_eval.evaluate("unused", "unused", 2, 3, match_pairs=count)


def test_identical_checkpoints_score_zero_and_report_fields(tmp_path):
    torch.set_num_threads(1)
    actor, critic = fresh_player(TINY, 5)
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    save_history_checkpoint(a, checkpoint_payload(actor, critic, lineage="t", seed=5))
    save_history_checkpoint(b, checkpoint_payload(actor, critic, lineage="t", seed=5))
    out = tmp_path / "out.json"
    assert lineage_eval.main(["--candidate", str(a), "--baseline", str(b), "--output", str(out),
                              "--deals", "6", "--seed", "3", "--batch-size", "4", "--threads", "1",
                              "--match-pairs", "2"]) == 0
    report = json.loads(out.read_text())
    assert report["mean_net_levels_per_round"] == 0.0 and report["deals"] == 6
    assert report["candidate_sha256"] == report["baseline_sha256"]
    assert len(report["duplicates"]["pair_scores"]) == 6
    assert report["evaluator"]["backend"] == "batched" and report["evaluator"]["kv_cache"] is True
    full = report["full_matches"]
    assert report["match_pairs"] == len(full["pairs"]) == 2
    assert full["win_rate"] == 0.5 and full["bootstrap_95_ci"] == [0.5, 0.5]
    for seed, pair in enumerate(full["pairs"], 3):
        a, b = (pair[leg]["records"][0] for leg in ("first", "swapped"))
        assert a["seed"] == b["seed"] == seed
        assert a["rounds"] == b["rounds"] and a["winner"] == b["winner"]
        assert a["agent_won"] != b["agent_won"]


def test_match_pairs_reject_repeated_seeds_and_wrong_assignments():
    def leg(seed, team):
        return dict(records=[dict(seed=seed, agent_team=team, winner=1, agent_won=team == 1, rounds=12)],
                    matches=1, rounds=12, wins=team)

    pair = (leg(1, 0), leg(1, 1))
    assert summarize_match_pairs([pair])["win_rate"] == 0.5
    for matches in ([pair, pair], [(leg(1, 0), leg(2, 1))], [(leg(1, 0), leg(1, 0))]):
        with pytest.raises(ValueError, match="match seeds"):
            summarize_match_pairs(matches)
    with pytest.raises(ValueError, match="outcome"):
        summarize_match_pairs([(dict(pair[0], wins=1), pair[1])])
