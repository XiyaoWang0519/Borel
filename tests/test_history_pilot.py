"""Frozen evaluator: source hashes and full-match seat pairs."""
import json

import pytest

from infra.history_artifacts import sha256


def test_frozen_evaluator_hashes_and_full_match_seat_pairs(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from eval import history_frozen as frozen
    from eval.duplicate import generate_deals
    from infra.history_artifacts import engine_digest

    candidate, baseline = tmp_path / "candidate.pt", tmp_path / "baseline.pt"
    candidate.write_bytes(b"candidate")
    baseline.write_bytes(b"baseline")
    deal = generate_deals(1, seed=7)[0]
    dev = tmp_path / "dev.json"
    dev.write_text(json.dumps(dict(deals=[{k: getattr(deal, k) for k in
                                          ("hands", "level", "team_levels", "owner", "leader")}],
                                   policy_seed=10, match_seeds=[91, 92])))
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps(dict(engine_digest=engine_digest(),
        development=dict(file=dev.name, sha256=sha256(dev)),
        baselines=[dict(name="baseline", path=str(baseline), sha256=sha256(baseline))])))
    monkeypatch.setattr(frozen, "load_policy", lambda *a, **k: SimpleNamespace(stage="history_ppo"))
    monkeypatch.setattr(frozen, "evaluate_duplicates", lambda *a, **k: {"raw_legs": "retained"})
    calls = []
    def matches(agent, opponent, indices, seed):
        calls.append((indices, seed))
        team = indices[0] % 2
        record = dict(seed=seed + indices[0], agent_team=team, winner=team, agent_won=True, rounds=11)
        return dict(matches=1, wins=1, rounds=11, records=[record])
    monkeypatch.setattr(frozen, "play_matches", matches)
    report = frozen.evaluate(freeze, candidate, tmp_path / "report.json")
    assert calls == [([0], 91), ([1], 90), ([0], 92), ([1], 91)]
    assert len(report["reports"]["baseline"]["full_matches"]["pairs"]) == 2
    assert report["split"] == "development"
    baseline.write_bytes(b"changed")
    with pytest.raises(ValueError, match="baseline changed"):
        frozen.evaluate(freeze, candidate, tmp_path / "bad.json")
    dev.write_text("changed")
    with pytest.raises(ValueError, match="deal file"):
        frozen.evaluate(freeze, candidate, tmp_path / "bad.json")
