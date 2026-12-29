"""An inference export is usable at the table and in evaluation, never for training."""
import gd
import pytest
import torch

from eval.export_actor import export_actor
from eval.history_policy import load_history_policy
from eval.policies import load_policy
from tests.helpers import tiny_config
from train import history_model as model


@pytest.fixture
def checkpoint(tmp_path):
    actor, critic = model.fresh_player(tiny_config(heads=2, negative_slope=0.1,
                                                   aux_heads="belief,outcome,lead"), 7)
    payload = model.checkpoint_payload(actor, critic, lineage="test", seed=7,
                                       config={"tribute_policy": "learned"},
                                       optimizer={"state": torch.ones(1000)})
    payload.update(population={"test": 1}, run_identity={"engine_digest": "test"})
    path = tmp_path / "full.pt"
    model.save_history_checkpoint(path, payload)
    return path


def test_export_and_inference_load_preserve_cpu_rng(checkpoint, tmp_path):
    output = tmp_path / "test.actor.pt"
    state = torch.get_rng_state()
    export_actor(checkpoint, output)
    assert torch.equal(torch.get_rng_state(), state)
    for path in (checkpoint, output):
        load_history_policy(path)
        assert torch.equal(torch.get_rng_state(), state)


def test_export_and_load_without_constructing_critic(checkpoint, tmp_path, monkeypatch):
    output = tmp_path / "test.actor.pt"
    def forbidden(*args):
        pytest.fail("critic was built")

    monkeypatch.setattr(model, "HistoryCritic", forbidden)
    monkeypatch.setattr("train.actor.checkpoint.HistoryCritic", forbidden)
    export_actor(checkpoint, output)
    with pytest.raises(FileExistsError):
        export_actor(checkpoint, output)
    record = torch.load(output, weights_only=True)
    assert not record.keys() & {"optimizer", "rng", "critic", "population"}
    assert record["run_identity"]["engine_digest"] == "test"
    with pytest.raises(ValueError, match="training checkpoint"):
        model.load_history_checkpoint(output)
    a, b = load_history_policy(checkpoint), load_policy(str(output))
    assert a.policy_id == b.policy_id and a.checkpoint_id == b.checkpoint_id
    alias = tmp_path / "old.slim.pt"
    alias.symlink_to(output.name)
    assert load_policy(str(alias)).policy_id == a.policy_id
    with pytest.raises(ValueError, match="training checkpoint"):
        model.load_history_checkpoint(alias)
    assert b.tribute_policy == "learned"
    assert a.actor.aux_head_names == b.actor.aux_head_names
    engine, state = gd.Engine(), gd.MatchState()
    engine.new_match(state, 7)
    inputs = a.decision_inputs(engine, state, engine.legal_actions(state))
    assert torch.equal(a.actor.candidate_log_probs(inputs), b.actor.candidate_log_probs(inputs))
    for prefix in ("sample:", "tribute=heuristic:"):
        other = load_policy(prefix + str(output))
        assert other.checkpoint_id == a.checkpoint_id and other.policy_id != a.policy_id


@pytest.mark.parametrize("change", ["model", "slope", "tribute", "version", "teacher", "schema"])
def test_export_preserves_behavior_and_lineage_guards(checkpoint, tmp_path, change):
    output = tmp_path / "test.actor.pt"
    export_actor(checkpoint, output)
    data = torch.load(output, weights_only=True)
    if change == "model":
        data["model"]["bos"] += 1
    elif change == "slope":
        data["model_config"]["negative_slope"] = 0.2
    elif change == "tribute":
        data["config"]["tribute_policy"] = "heuristic"
    elif change == "version":
        data["artifact"] = "unknown"
    elif change == "teacher":
        data["teacher"] = "outside"
    else:
        data["token_schema"] += 1
    torch.save(data, output)
    with pytest.raises(ValueError, match="identity|format|teacher|schema"):
        load_history_policy(output)
