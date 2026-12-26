"""Evaluation-only Borel averages and their provenance."""
import json

import pytest
import torch

from eval import lineage_eval
from infra.history_artifacts import engine_digest, sha256
from scripts.average_checkpoints import average_checkpoints, main
from tests.helpers import tiny_config
from train.checkpoint_average import average_state_dicts
from train.ckpt import load_checkpoint, save_checkpoint
from train.history_model import checkpoint_payload, fresh_player


def inputs(tmp_path):
    paths = [tmp_path / "latest.pt", tmp_path / "policy.pt"]
    for i, path in enumerate(paths, 1):
        actor, critic = fresh_player(tiny_config(), i)
        data = checkpoint_payload(actor, critic, lineage="same", seed=i, progress={"updates": i})
        data["run_identity"] = dict(engine_digest=engine_digest(), token_schema=data["token_schema"])
        if i == 1:
            data.update(population={"models": [1]}, optimizer={"actor": 1}, rng={"seed": i})
        else:
            data["slim_copy_of_sha256"] = "previous"
        save_checkpoint(path, data)
    return paths


def test_weighted_slim_receipt_and_lineage_eval(tmp_path):
    a, b = inputs(tmp_path)
    out = tmp_path / "soup.pt"
    assert main([str(a), str(b), "--output", str(out), "--weights", "1", "3"]) == 0
    payload = load_checkpoint(out)
    record = json.loads(out.with_suffix(".soup.json").read_text())
    assert record["sha256"] == sha256(out)
    assert record["averaged_from"] == payload["averaged_from"]
    assert [(p["updates"], p["weight"], p["sha256"]) for p in payload["averaged_from"]] == [
        (1, .25, sha256(a)), (2, .75, sha256(b))]
    assert payload["optimizer"] == payload["rng"] == {}
    assert not {"population", "slim_copy_of_sha256"} & payload.keys()
    left, right = load_checkpoint(a), load_checkpoint(b)
    for group in ("model", "critic"):
        for key, value in payload[group].items():
            expected = (left[group][key].double() + 3 * right[group][key].double()) / 4
            assert torch.equal(value, expected.to(value.dtype))
    assert lineage_eval.main(["--candidate", str(out), "--baseline", str(a), "--deals", "2",
                              "--output", str(tmp_path / "eval.json"), "--threads", "1"]) == 0
    with pytest.raises(FileExistsError):
        average_checkpoints([a, b], out)


def test_fp64_accumulation_and_integer_buffers():
    states = [dict(x=torch.tensor(x), n=torch.tensor(7)) for x in (1e8, 1., -1e8)]
    result = average_state_dicts(states, [1., 2., 1.])
    assert result["x"].item() == .5 and result["n"].dtype == torch.int64
    for bad in ([0, 0, 0], [1, 2], [1, -1, 2], [1, 1, float("nan")]):
        with pytest.raises(ValueError, match="weight"):
            average_state_dicts(states, bad)


@pytest.mark.parametrize("field", ["engine_digest", "token_schema", "model_config", "lineage", "dtype"])
def test_incompatible_inputs(tmp_path, field):
    paths = inputs(tmp_path)
    p = load_checkpoint(paths[1])
    if field == "engine_digest":
        p["run_identity"][field] = "different"
    elif field == "model_config":
        p[field]["width"] += 1
    elif field == "dtype":
        key = next(iter(p["model"]))
        p["model"][key] = p["model"][key].double()
    else:
        p[field] = "different"
    save_checkpoint(paths[1], p)
    output = tmp_path / "avg.pt"
    with pytest.raises(ValueError, match=field):
        average_checkpoints(paths, output)
    assert not output.exists()
    if field == "lineage":
        average_checkpoints(paths, output, allow_mixed_lineage=True, include_critic=False)
        assert "critic" not in load_checkpoint(output)


def test_missing_critic(tmp_path):
    paths = inputs(tmp_path)
    p = load_checkpoint(paths[1])
    del p["critic"]
    save_checkpoint(paths[1], p)
    out = tmp_path / "avg.pt"
    with pytest.raises(ValueError, match="critic"):
        average_checkpoints(paths, out, include_critic=True)
    assert not average_checkpoints(paths, out)["include_critic"]


def test_borel3_actor(tmp_path):
    from train.borel3.ppo import Borel3Config, TrainConfig, Trainer, load_actor

    trainer = Trainer(Borel3Config(width=32, head_dim=16, move_width=16), TrainConfig())
    a, b, out = [tmp_path / name for name in ("a.pt", "b.pt", "soup.pt")]
    trainer.save(a)
    trainer.version += 1
    trainer.save(b)
    record = average_checkpoints([a, b], out)
    assert [r["updates"] for r in record["averaged_from"]] == [0, 1]
    assert not {"tables", "auxiliary"} & load_checkpoint(out).keys()
    assert load_actor(out).config == trainer.actor.config
    with pytest.raises(ValueError, match="evaluation only"):
        Trainer.resume(out)
