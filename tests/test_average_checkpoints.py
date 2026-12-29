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
    from eval.botzone.export import export
    from eval.export_actor import export_actor
    from eval.ladder import _load

    assert _load(str(out)).stage == "history_ppo"
    export_actor(out, tmp_path / "soup.actor.pt")
    export(out, tmp_path / "soup.npz")
    with pytest.raises(FileExistsError):
        average_checkpoints([a, b], out)


def test_fp64_accumulation_and_integer_buffers():
    states = [dict(x=torch.tensor(x), n=torch.tensor(7)) for x in (1e8, 1., -1e8)]
    result = average_state_dicts(states, [1., 2., 1.])
    assert result["x"].item() == .5 and result["n"].dtype == torch.int64
    for bad in ([0, 0, 0], [1, 2], [1, -1, 2], [1, 1, float("nan")]):
        with pytest.raises(ValueError, match="weight"):
            average_state_dicts(states, bad)


@pytest.mark.parametrize("group", ["model", "critic"])
def test_nonfinite_average_never_published(tmp_path, group):
    paths = inputs(tmp_path)
    p = load_checkpoint(paths[1])
    key = next(k for k, v in p[group].items() if v.numel() and v.is_floating_point())
    p[group][key].fill_(float("nan"))
    save_checkpoint(paths[1], p)
    out = tmp_path / "avg.pt"
    with pytest.raises(ValueError, match="non-finite") as exc:
        average_checkpoints(paths, out)
    assert key in str(exc.value)
    assert not out.exists() and not out.with_suffix(".soup.json").exists()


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


@pytest.mark.parametrize("scheme,weights", [(None, [1, 1]), ("uniform", [1, 1]), ("linear", [1, 2])])
def test_recent_cli(tmp_path, capsys, scheme, weights):
    import shlex

    live = tmp_path / "live policies"
    paths = []
    for source, update in zip(inputs(tmp_path), [9, 100]):
        path = live / f"u{update}" / "policy.pt"
        data = load_checkpoint(source)
        data["progress"]["updates"] = update
        save_checkpoint(path, data)
        paths.append(path)
    for name in ("u2", "u999x", "u-999", "u1e4"):
        (live / name).mkdir()
        (live / name / "policy.pt").touch()
    out = tmp_path / "recent soup.pt"
    args = ["--auto-recent", "2", "--live-dir", str(live), "--output", str(out),
            "--print-eval-commands"]
    if scheme:
        args.extend(["--weight-scheme", scheme])
    assert main(args) == 0
    vs, danlm = map(shlex.split, capsys.readouterr().out.splitlines()[-2:])
    assert vs[1:7] == ["-m", "eval.lineage_eval", "--candidate", str(out), "--baseline", str(paths[1])]
    assert danlm == ["scripts/eval_danlm.sh", str(out), str(out.with_suffix(".danlm.json"))]
    payload = load_checkpoint(out)
    assert [(p["path"], p["updates"], p["weight"]) for p in payload["averaged_from"]] == [
        (str(path), u, w / sum(weights)) for path, u, w in zip(paths, [9, 100], weights)]
    a, b = [load_checkpoint(path)["model"] for path in paths]
    for key, tensor in payload["model"].items():
        expected = (a[key].double() + weights[1] * b[key].double()) / sum(weights)
        assert torch.equal(tensor, expected.to(tensor.dtype))


def test_missing_invalid_and_mislabeled_inputs(tmp_path):
    a, b = inputs(tmp_path)
    output = tmp_path / "avg.pt"
    with pytest.raises(FileNotFoundError):
        average_checkpoints([a, tmp_path / "missing.pt"], output)
    args = ["--auto-recent", "2", "--live-dir", str(tmp_path), "--output", str(output)]
    with pytest.raises(SystemExit):
        main(args)
    for name in ("u1", "u3"):
        (tmp_path / name).mkdir()
    a.rename(tmp_path / "u1/policy.pt")
    bad = tmp_path / "u3/policy.pt"
    bad.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        main(args)
    bad.rmdir()
    b.rename(bad)
    with pytest.raises(ValueError, match="disagree"):
        main(args)
    assert not output.exists() and not output.with_suffix(".soup.json").exists()


@pytest.mark.parametrize("other", [{"y": torch.ones(1)}, {"x": torch.ones(2)}])
def test_tensor_mismatch(other):
    with pytest.raises(ValueError, match="names|shape"):
        average_state_dicts([{"x": torch.ones(1)}, other])
