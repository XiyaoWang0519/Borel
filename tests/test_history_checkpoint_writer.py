"""Update boundaries, failure handling and resume for periodic CPU checkpoint staging."""
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from bench.borel2_trajectory import fingerprint
from tests.helpers import small_trainer
from train import history_checkpoint_writer as writer
from train.ckpt import load_cpu
from train.history_config import config_dict, parse_resume_overrides
from train.history_ppo import HistoryTrainer

pytestmark = pytest.mark.usefixtures("single_thread")


def test_overlap_is_quiet_and_requires_one_sealed_payload():
    assert "checkpoint_overlap" not in config_dict(small_trainer())
    flags = parse_resume_overrides(["checkpoint_copy=true", "checkpoint_overlap=true"])
    assert small_trainer(**flags).checkpoint_overlap
    with pytest.raises(ValueError, match="checkpoint_copy"):
        small_trainer(checkpoint_overlap=True)


def _config(**kwargs):
    return small_trainer(**(dict(updates=2, snapshot_updates=1, checkpoint_updates=1,
                                 checkpoint_copy=True, checkpoint_overlap=True) | kwargs))


def test_nonwriter_does_not_submit_or_stage():
    with writer.periodic_checkpoints(SimpleNamespace(rank=1)) as boundary:
        boundary()


def _contents(payload):
    values = {k: payload[k] for k in ("model", "critic", "optimizer", "rng", "population",
                                      "lineage", "config", "model_config")}
    values["progress"] = {k: v for k, v in payload["progress"].items() if k != "elapsed_seconds"}
    return fingerprint(values)


def test_blocked_io_does_not_see_later_weights_rng_or_population(tmp_path, monkeypatch, device):
    cfg = _config()
    t = HistoryTrainer(cfg, tmp_path / "first", device)
    publish = writer._publish
    started, release = Event(), Event()
    commits = []

    def delayed(root, state):
        started.set()
        assert release.wait(timeout=60)
        assert all(v.device.type == "cpu" for v in state["model"].values())
        assert all(v.device.type == "cpu" for opt in state["optimizer"].values()
                   for item in opt["state"].values() for v in item.values() if torch.is_tensor(v))
        publish(root, state)
        commits.append(state["progress"]["updates"])

    monkeypatch.setattr(writer, "_publish", delayed)
    with writer.periodic_checkpoints(t) as boundary:
        t.update()
        expected = _contents(t.payload())
        boundary()
        try:
            assert started.wait(timeout=20)
            t.update()
            assert _contents(t.payload()) != expected and not commits
        finally:
            release.set()
        boundary()
    assert commits == [1, 2]
    first = t.output / "update-000001.pt"
    assert _contents(load_cpu(first)) == expected
    latest = t.output / "latest.pt"
    second = t.output / "update-000002.pt"
    assert latest.read_bytes() == second.read_bytes() and not latest.samefile(second)
    resumed = HistoryTrainer(cfg, tmp_path / "resume", device, resume=first,
                             resume_overrides={"checkpoint_overlap": False})
    assert resumed.progress["updates"] == 1 and not resumed.config.checkpoint_overlap
    resumed.run()
    assert resumed.progress["updates"] == 2


@pytest.mark.parametrize("steps", [1, 4])
def test_failed_periodic_writer_is_observed_before_replacing_latest(tmp_path, monkeypatch, steps):
    t = HistoryTrainer(_config(updates=steps), tmp_path / "failed")
    t.save()
    previous = (t.output / "latest.pt").read_bytes()

    def fail(root, state):
        raise OSError("writer interrupted")

    monkeypatch.setattr(writer, "_publish", fail)
    with pytest.raises(OSError, match="writer interrupted"):
        t.run()
    assert t.progress["updates"] == min(steps, 2)
    assert (t.output / "latest.pt").read_bytes() == previous
    assert not list(t.output.glob("update-*.pt"))


def test_early_stop_drains_the_writer_before_final_save(tmp_path, monkeypatch):
    t = HistoryTrainer(_config(updates=3), tmp_path / "stop")
    update = t.update

    def once():
        line = update()
        t.stop_requested = True
        return line

    monkeypatch.setattr(t, "update", once)
    t.run()
    assert t.progress["updates"] == 1
    assert _contents(load_cpu(t.output / "latest.pt")) == _contents(load_cpu(t.output / "update-000001.pt"))
