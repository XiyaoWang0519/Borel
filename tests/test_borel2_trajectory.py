"""Trajectory hashes must cover real learner rows before buffer recycling."""
import json

import numpy as np
import pytest
import torch

from bench import borel2_trajectory as audit
from infra.history_artifacts import sha256
from tests.support.grid import config
from train.history_ppo import HistoryTrainer


def test_fingerprint_includes_scalar_bits_type_shape_and_sequence_order():
    a = torch.zeros(8)
    variants = [a, -a, a.reshape(2, 4), a.numpy(), np.zeros(8, np.int32), a.double(),
                [0., -0.], [-0., 0.], (-0., 0.), np.float32(0.), np.float32(-0.)]
    hashes = {audit.fingerprint(x)["sha256"] for x in variants}
    assert len(hashes) == len(variants)
    assert audit.fingerprint({"a": a, 7: 3}) == audit.fingerprint({7: 3, "a": a})
    with pytest.raises(ValueError, match="object array"):
        audit.fingerprint(np.array([None]))


@pytest.mark.usefixtures("exact_torch")
def test_complete_audit_then_change_or_truncate_one_record(tmp_path):
    cfg = config(critic_seat_identity=True, epochs=2, checkpoint_updates=2)
    ckpt = HistoryTrainer(cfg, tmp_path / "start").save()
    left, right = tmp_path / "left", tmp_path / "right"
    for directory in (left, right):
        flags = {} if directory == left else dict(learner_prefetch=True, learner_reuse_labels=True,
                                                   rollout_host_bytes=True)
        trainer = HistoryTrainer(cfg, directory, "cpu", resume=ckpt, resume_overrides=flags)
        update = trainer.update
        with audit.record(trainer, sha256(ckpt)):
            trainer.run()
        assert trainer.update == update
        with pytest.raises(FileExistsError), audit.record(trainer, sha256(ckpt)):
            pytest.fail("overwrote an audit")
    out = tmp_path / "compare.json"
    assert audit.main(["compare", str(left), str(right), str(out)]) == 0
    result = json.loads(out.read_bytes())
    assert result["exact"] and result["updates"] == [1, 2]
    assert set(result["checkpoints"]) == {"latest.pt", "update-000002.pt"}
    manifest_path = right / "manifest.json"
    original = manifest_path.read_text()
    manifest = json.loads(original)
    precision = manifest["float32_precision"]
    manifest["float32_precision"] = {**precision, "requested": True, "effective": "tf32"}
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="float32_precision changed"):
        audit.compare(left, right)
    manifest["float32_precision"] = precision
    manifest["config"]["microbatch_candidates"] += 1
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="recipe changed at microbatch_candidates"):
        audit.compare(left, right)
    manifest_path.write_text(original)
    path = right / audit.TRACE
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    for row in rows:
        n = row["metrics"]["update_samples"]
        assert n > 0 and n == sum(row["learning"].values())
        assert row["samples"]["bytes"] == 8 * n
        assert sum(row["seats"].values()) == cfg.num_envs * cfg.steps_per_update
        assert row["state"]["actor_optimizer"]["tensors"] > 0
    rows[0]["collection"]["sha256"] = "f" * 64
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    changed = audit.compare(left, right)
    assert not changed["exact"]
    assert changed["ranks"][0]["mismatches"] == [dict(update=1, fields=["collection"])]
    # The same error in both arms must not hide a disagreement with rank zero.
    rows[0]["state"]["actor_optimizer"]["sha256"] = "a" * 64
    for folder in (left, right):
        peer = folder / "rank-1"
        peer.mkdir()
        (peer / audit.TRACE).write_text("".join(json.dumps(row) + "\n" for row in rows))
        manifest = folder / "manifest.json"
        payload = json.loads(manifest.read_bytes())
        payload["distributed"] = {"world_size": 2, "ddp_backend": "gloo"}
        manifest.write_text(json.dumps(payload))
    changed = audit.compare(left, right)
    assert not changed["exact"]
    assert changed["ranks"][1]["mismatches"] == [
        dict(update=1, fields=["left_rank_disagreement", "right_rank_disagreement"])]
    path.write_text(json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="start or update range"):
        audit.compare(left, right)


@pytest.mark.usefixtures("exact_torch")
def test_tf32_diagnostic_keeps_exact_mismatch_detection(tmp_path):
    from dataclasses import replace

    cfg = config(critic_seat_identity=True, epochs=2, checkpoint_updates=2)
    ckpt = HistoryTrainer(cfg, tmp_path / "start").save()
    left, right = tmp_path / "left", tmp_path / "right"
    for folder in (left, right):
        trainer = HistoryTrainer(cfg, folder, "cpu", resume=ckpt)
        # Simulate the CUDA precision report only. Never label CPU math as GPU evidence.
        trainer.config = replace(cfg, tf32=True)
        update = trainer.update
        trainer.update = lambda: {**update(), "float32_precision": "tf32"}
        with pytest.raises(ValueError, match="allow-tf32"), audit.record(trainer, sha256(ckpt)):
            pytest.fail("TF32 accepted by default")
        with audit.record(trainer, sha256(ckpt), allow_tf32=True):
            trainer.run()
        path = folder / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["config"]["tf32"] = True
        manifest["float32_precision"].update(requested=True, effective="tf32")
        path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="allow-tf32"):
        audit.compare(left, right)
    out = tmp_path / "report.json"
    assert audit.main(["compare", "--allow-tf32", str(left), str(right), str(out)]) == 0
    assert json.loads(out.read_text())["precision"] == "tf32"
    trace = right / audit.TRACE
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    assert all(row["precision"] == "tf32" for row in rows)
    rows[0]["metrics"]["entropy"] += 1e-8
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert not audit.compare(left, right, allow_tf32=True)["exact"]
    trace.write_text(trace.read_text().replace('"tf32"', '"ieee"', 1))
    with pytest.raises(ValueError, match="precision mismatch"):
        audit.compare(left, right, allow_tf32=True)
