"""Exercise formal handoff receipts without Slurm, model files or network access."""
import json

import pytest

from scripts import check_docs
from scripts.borel2_live import DEALS, SEED, STEP, WEIGHTS
from scripts.velocity.borel2_audit import FORMAL_TF32, _chain, _check_health, _logs, audit, protected_updates


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value))


def _formal_row(update):
    return dict(update=update, minibatches=1, update_samples=1, global_update_samples=8,
                float32_precision="tf32", step_decisions=8192, global_decisions=65536 * update,
                critic_seat_lookup_misses=0, entropy=1, approx_kl=.05, value_loss=1, policy_loss=-.1,
                actor_grad_norm=.1, critic_grad_norm=.2, encoder_grad_norm=.3)


def _manifest(rank, source):
    return dict(source=dict(source_sha256=source), lineage="formal", engine_digest="engine",
                distributed=dict(world_size=8, rank=rank), float32_precision=dict(effective="tf32"),
                config=dict.fromkeys(FORMAL_TF32, True) | dict(num_envs=128, steps_per_update=64, tf32=True))


def test_health_does_not_drop_spiking_rows(tmp_path):
    row = _formal_row(20)
    row.update(approx_kl=201, actor_grad_norm=0, critic_grad_norm=None, entropy=float("nan"))
    del row["encoder_grad_norm"]
    with pytest.raises(ValueError, match="entropy.*actor_grad_norm.*critic_grad_norm.*encoder_grad_norm.*20"):
        _check_health(row, tmp_path)
    with pytest.raises(ValueError, match="approx_kl"):
        _check_health(_formal_row(21) | {"approx_kl": float("inf")}, tmp_path)


def test_preset_checks_both_intent_and_manifest(tmp_path):
    flags = dict.fromkeys(FORMAL_TF32, True)
    write(tmp_path / "start.json", {"mps": True})
    write(tmp_path / "segment.json", dict(preset="l40s-tf32", runtime=flags))
    manifest = _manifest(0, "src")
    manifest["config"]["learner_prefetch"] = False
    write(tmp_path / "manifest.json", manifest)
    with pytest.raises(ValueError, match="learner_prefetch"):
        _logs(tmp_path, 13, 14, {})
    flags["learner_prefetch"] = False
    write(tmp_path / "segment.json", dict(preset="l40s-tf32", runtime=flags))
    with pytest.raises(ValueError, match="preset.*learner_prefetch"):
        _logs(tmp_path, 13, 14, {})
    write(tmp_path / "start.json", {"mps": False})
    write(tmp_path / "segment.json", dict(preset="l40s-tf32", runtime=dict.fromkeys(FORMAL_TF32, True)))
    with pytest.raises(ValueError, match="MPS"):
        _logs(tmp_path, 13, 14, {})


@pytest.mark.parametrize("timed", [False, True])
def test_offline_handoff_and_incomplete_rank(tmp_path, timed):
    root = tmp_path
    chain = root / "chain"
    end = 14
    digest = "a" * 64
    write(root / "verified26377.json", dict(job=1, actual=13, seed=3, expected_latest_sha256="old"))
    write(chain / "state.json", dict(job=3, parent=2, start=end, digest=digest))
    job = chain / "borel2-2"
    train = job / "train"
    write(train / "start.json", dict(update=13, seed=3, checkpoint_sha256="old", mps=True))
    write(train / "segment.json", dict(started_update=13, complete=not timed, interrupted=timed,
                                       stop=13 + 10**9 if timed else end, returncode=0,
                                       preset="l40s-tf32", runtime=dict.fromkeys(FORMAL_TF32, True),
                                       marks=[[end, 1]], source="src"))
    if timed:
        (job / "time-stop.log").write_text("2")
        write(job / "paired.json", {})
    for rank in range(8):
        path = (train if not rank else train / f"rank-{rank}") / "metrics.jsonl"
        write(path.with_name("manifest.json"), _manifest(rank, "src"))
        write(path, _formal_row(end))
    write(job / "review.json", dict(account="2|COMPLETED|0:0|", files=1, digest=digest,
                                    samples=8, done=end))
    (job / "verified.sha256").write_text(f"{digest}  train/latest.pt\n")
    (chain / "intent-3").touch()
    (chain / "STOP").touch()
    live = root / "live"
    write(live / "public.json", dict(evaluating=1736))
    folder = live / "u1488"
    write(folder / "policy.slim.json", dict(updates=1488, decisions=1488 * STEP, lineage="formal",
                                            dropped=["population"], slim_sha256="slim", checkpoint_id="a"))
    report = dict(checkpoint_id="a", deals=DEALS, scored_deals=DEALS, seed=SEED, tribute_fraction=.5,
                  engine_digest="engine", checkpoint_sha256="slim", danlm_weights_sha256=WEIGHTS,
                  referee="gd (house rules)", levels_per_round=0, levels_per_round_ci95=[-.1, .1],
                  deal_set_sha256="same", round_legs=2 * DEALS,
                  per_deal=[dict(deal=i, scored=True, legs=[{}, {}]) for i in range(DEALS)])
    write(folder / "point.json", [1488, 0, -.1, .1])
    for size in (200, 500):
        report["shards"] = [dict(deal_offset=i, deals=size) for i in range(0, DEALS, size)]
        write(folder / "merged.json", report)
        result = audit(root)
        assert result["observed_markers"] == ["chain/STOP", "chain/intent-3"]
        assert result["protected_full"] == [14, 1488, 1736]
    report["shards"].pop()
    write(folder / "merged.json", report)
    with pytest.raises(ValueError, match="shards"):
        audit(root)
    path.write_text("")
    with pytest.raises(ValueError, match="rank-7"):
        audit(root)


def test_source_handoff_requires_both_receipts_and_matching_ranks(tmp_path):
    chain = tmp_path / "chain"
    digest = "a" * 64
    write(tmp_path / "verified26377.json",
          dict(job=1, actual=13, seed=3, expected_latest_sha256=digest))
    state = dict(job=4, parent=3, start=15, digest=digest)
    for job, source in [(2, "old"), (3, "new")]:
        folder = chain / f"borel2-{job}"
        train = folder / "train"
        end = 12 + job
        write(train / "start.json", dict(update=end - 1, seed=3, checkpoint_sha256=digest, mps=True))
        write(train / "segment.json", dict(started_update=end - 1, complete=True, interrupted=False,
                                           stop=end, returncode=0, preset="l40s-tf32", runtime=dict.fromkeys(FORMAL_TF32, True),
                                       marks=[[end, 1]], source=source))
        write(folder / "review.json", dict(account=f"{job}|COMPLETED|0:0|", files=1,
                                           digest=digest, samples=8, done=end))
        (folder / "verified.sha256").write_text(f"{digest}  train/latest.pt\n")
        for rank in range(8):
            path = train if not rank else train / f"rank-{rank}"
            write(path / "manifest.json", _manifest(rank, source))
            write(path / "metrics.jsonl", _formal_row(end))
    with pytest.raises(ValueError, match="identity mismatch"):
        _chain(tmp_path, state)
    receipt = dict(previous_source_sha256="old", source_sha256="new")
    write(chain / "source-after-2.json", receipt)
    with pytest.raises(ValueError, match="unverified source"):
        _chain(tmp_path, state)
    manifest = train / "manifest.json"
    data = json.loads(manifest.read_text())
    data["source_changes"] = [dict(receipt, at_update=14, engine_changed=False)]
    write(manifest, data)
    assert _chain(tmp_path, state)[0]["source"] == "new"
    data["engine_digest"] = "changed"
    write(manifest, data)
    with pytest.raises(ValueError, match="identity mismatch at 3"):
        _chain(tmp_path, state)
    data["engine_digest"] = "engine"
    write(manifest, data)
    data["distributed"]["rank"] = 7
    data["source"]["source_sha256"] = "different"
    write(train / "rank-7/manifest.json", data)
    with pytest.raises(ValueError, match="rank-7"):
        _chain(tmp_path, state)


def test_retention_protects_recovery_best_pending_and_nearest_milestones():
    saved = set(range(124, 12401, 124))
    plan = protected_updates(saved, {3224, 3348}, {1488: .1, 1736: .05}, {3720})
    assert plan["protected_full"] == [1488, 3224, 3348, 3720, 10044, *sorted(saved)[-5:]]
    assert plan["slim_milestones"][:3] == [992, 1984, 2976]


def test_local_evidence_check_is_opt_in(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(check_docs, "ROOT", tmp_path)
    report = "docs/reports/example.md"
    monkeypatch.setattr(check_docs, "files", lambda: [check_docs.INDEX, report])
    (tmp_path / "docs/reports").mkdir(parents=True)
    (tmp_path / check_docs.INDEX).write_text("- [trial](example.md)")
    (tmp_path / report).write_text("[receipt](../../.work/test.log)")
    assert check_docs.main() == 0
    assert check_docs.main(check_work=True) == 1
    assert "missing local evidence: .work/test.log" in capsys.readouterr().out
    (tmp_path / ".work").mkdir()
    (tmp_path / ".work/test.log").touch()
    assert check_docs.main(check_work=True) == 0


def test_formal_epoch_transition(tmp_path):
    write(tmp_path / "start.json", {"mps": True})
    write(tmp_path / "segment.json", dict(preset="l40s-tf32", runtime=dict.fromkeys(FORMAL_TF32, True),
                                          args=["actor_epochs=1", "critic_epochs=2"]))
    identity = dict(source="src", engine="engine", lineage="formal")
    for rank in range(8):
        folder = tmp_path / f"rank-{rank}" if rank else tmp_path
        manifest = _manifest(rank, "src")
        manifest["config"].update(actor_epochs=1, critic_epochs=2)
        manifest["config_changes"] = [dict(at_update=12506, changes=dict(actor_epochs=[0, 1],
                                                                         critic_epochs=[0, 2]))]
        write(folder / "manifest.json", manifest)
        write(folder / "metrics.jsonl", _formal_row(12507) | dict(critic_only_steps=1))
    assert _logs(tmp_path, 12506, 12507, identity) == 8
    write(folder / "metrics.jsonl", _formal_row(12507))
    with pytest.raises(ValueError, match="extra critic"):
        _logs(tmp_path, 12506, 12507, identity)
