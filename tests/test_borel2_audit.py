"""Exercise formal handoff receipts without Slurm, model files or network access."""
import hashlib
import json

import pytest

from scripts import check_docs
from scripts.borel2_live import DEALS, SEED, STEP, WEIGHTS
from scripts.velocity.borel2_audit import (
    FAST_RUNTIME, FAST_SOURCE, FORMAL_TF32, GLOBAL_SOURCE, _Population, _chain,
    _check_health, _logs, audit, protected_updates,
)


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value))


WRITER = _Population(1000, 100, 500, 50)


def _population(rows, seats, snapshot_rows, snapshot_seats):
    return dict(decisions={"0": rows}, seat_matches={"0": seats},
                snapshot_decisions=snapshot_rows, snapshot_seat_matches=snapshot_seats)


def _formal_row(update):
    return dict(update=update, minibatches=1, update_samples=1, global_update_samples=8,
                float32_precision="tf32", step_decisions=8192, global_decisions=65536 * update,
                step_matches=0, step_learner_rows=1, carried_rows=0, global_step_decisions=65536,
                population=_population(update, update * 512, 0, 0),
                critic_seat_lookup_misses=0, entropy=1, approx_kl=.05, value_loss=1, policy_loss=-.1,
                actor_grad_norm=.1, critic_grad_norm=.2, encoder_grad_norm=.3)


def _manifest(rank, source):
    return dict(source=dict(source_sha256=source), lineage="formal", engine_digest="engine",
                distributed=dict(world_size=8, rank=rank), float32_precision=dict(effective="tf32"),
                config=dict.fromkeys(FORMAL_TF32, True) | dict(num_envs=128, steps_per_update=64, tf32=True,
                                                              tribute_policy="heuristic"))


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


def _handoff(root, timed, *, start=13):
    chain = root / "chain"
    end = start + 1
    digest = "a" * 64
    write(root / "verified26377.json", dict(job=1, actual=start, seed=3, expected_latest_sha256="old"))
    write(chain / "state.json", dict(job=3, parent=2, start=end, digest=digest))
    job = chain / "borel2-2"
    train = job / "train"
    write(train / "start.json", dict(update=start, seed=3, checkpoint_sha256="old", mps=True))
    write(train / "segment.json", dict(started_update=start, complete=not timed, interrupted=timed,
                                       stop=start + 10**9 if timed else end, returncode=0,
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
    return job


@pytest.fixture
def fast_train(tmp_path):
    train = _handoff(tmp_path, timed=True, start=16824) / "train"
    write(tmp_path / "snapshots/borel2-1/train/metrics.jsonl", dict(update=16824, population=_population(*WRITER)))
    segment = train / "segment.json"
    write(segment, json.loads(segment.read_text()) | dict(
        source=FAST_SOURCE, preset="l40s-tf32-fast", runtime=FAST_RUNTIME))
    write(tmp_path / "live/public.json", dict(evaluating=None))
    write(tmp_path / "live/u1488/merged.json", dict(deal_set_sha256="same"))
    for rank in range(8):
        folder = train / f"rank-{rank}" if rank else train
        manifest = _manifest(rank, FAST_SOURCE)
        manifest["config"].update({k: v for k, v in FAST_RUNTIME.items() if v is not False},
                                  snapshot_probability=.25, actor_epochs=1, critic_epochs=2,
                                  minibatch_matches=8, microbatch_matches=4, microbatch_candidates=22000,
                                  balance_candidates=False)
        write(folder / "manifest.json", manifest)
        rows = [_formal_row(16824 + i) | dict(
            step_learner_rows=2 if i == 1 else 0, carried_rows=1 if i == 1 else 0,
            # Fast release inherits the same writer counters on all eight ranks.
            population=_population(1002, 608, 500 + rank * i, 54),
            minibatches=3, critic_only_steps=3, clip_graph_counts=dict(eager=1, replay=2),
            adam_graph_counts=dict(eager=3, replay=0) if rank == 7 else dict(eager=2, replay=1),
            snapshot_heads=dict(graph_attempts=64 * i, graph_replays=60 * i,
                                rank_graph_attempts=64 * i, rank_graph_replays=0,
                                short_graph_replays=20 * i, summary_page_attempts=10 * i,
                                summary_page_writes=3 * i, summary_page_checks=6 * i)) for i in (1, 2)]
        (folder / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return train


def test_fast_preset_reports_replays_and_eager_steps_through_review(tmp_path, fast_train):
    # Independent fingerprint of the preflight runtime, including false and null switches.
    raw = json.dumps(FAST_RUNTIME, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(raw).hexdigest() == "37f1e721533be8272055f696066c18730b7a475fcc06278ca3f4dee3e18b5766"
    summary = audit(tmp_path)
    observed = summary["fast_runtime"][2]
    assert summary["participation"][2] == dict(
        start=16824, reviewed_through=16825, learner_rows=16, carried_rows=8,
        update_samples=8, assigned_tables=1024, decisions=65536,
        snapshot_decisions=28, snapshot_seat_matches=32, rule_decisions=65492)
    assert observed["compile_learner_requested"] and observed["compiled_calls"] is None
    assert observed["snapshot_probability"] == .25 and observed["float32_precision"] == "tf32"
    assert len(observed["ranks"]) == 8
    assert observed["ranks"][7]["adam_graph_counts"] == {"eager": 3, "replay": 0}
    assert observed["ranks"][0]["snapshot_heads"]["graph_attempts"] == 64  # only u16825 reviewed
    identity = dict(source=FAST_SOURCE, lineage="formal", engine="engine")
    totals, ranks, writer = _logs(fast_train, 16824, 16826, identity, writer=WRITER)
    assert writer == _Population(1002, 608, 500, 54)
    assert totals == dict(learner_rows=16, carried_rows=0, update_samples=16,
                          assigned_tables=1024, decisions=131072, snapshot_decisions=56,
                          snapshot_seat_matches=32, rule_decisions=131000)
    assert ranks[0]["clip_graph_counts"] == {"eager": 2, "replay": 4}
    assert ranks[0]["snapshot_heads"]["graph_attempts"] == 128  # cumulative, not 64 + 128
    assert ranks[0]["snapshot_heads"]["rank_graph_replays"] == 0
    assert ranks[0]["snapshot_heads"]["summary_page_writes"] == 6
    assert ranks[0]["snapshot_heads"]["short_graph_replays"] == 40
    with pytest.raises(ValueError, match="preset"):
        _logs(fast_train, 16824, 16825, dict(identity, source="other"))
    with pytest.raises(ValueError, match="preset"):
        _logs(fast_train, 13, 14, identity)


@pytest.mark.parametrize("file,key,value,error", [
    ("segment.json", "preset", "l40s-tf32", "preset"),
    ("segment.json", "runtime", FAST_RUNTIME | {"amp_bf16": True}, "amp_bf16"),
    ("manifest.json", "config.snapshot_probability", .5, "snapshot_probability"),
    ("manifest.json", "config.compile_learner", False, "compile_learner"),
    ("manifest.json", "config.solo_learner_share", .5, "solo tables"),
    ("manifest.json", "config.critic_replay_updates", 1, "critic replay"),
    ("rank-7/metrics.jsonl", "critic_only_steps", 2, "critic pass"),
    ("rank-7/metrics.jsonl", "clip_graph_counts", {"eager": 0, "replay": 3}, "clip_graph_counts"),
    ("rank-7/metrics.jsonl", "adam_graph_counts", {"eager": 2, "replay": 2}, "adam_graph_counts"),
    ("rank-7/metrics.jsonl", "snapshot_heads.graph_replays", 65, "graph counters"),
    ("rank-7/metrics.jsonl", "snapshot_heads.summary_graph_checks", 1, "summary"),
    ("rank-7/metrics.jsonl", "snapshot_heads.summary_page_writes", 7, "paged graph counters"),
])
def test_fast_preset_rejects_inconsistent_receipts(tmp_path, fast_train, file, key, value, error):
    path = fast_train / file
    data = json.loads(path.read_text().splitlines()[0])
    if "." in key:
        group, field = key.split(".")
        data[group][field] = value
    else:
        data[key] = value
    write(path, data)
    with pytest.raises(ValueError, match=error):
        audit(tmp_path)


def test_fast_counters_are_checked_per_update(tmp_path, fast_train):
    path = fast_train / "rank-7/metrics.jsonl"
    first, last = [json.loads(s) for s in path.read_text().splitlines()]
    # Per-row 128 <= 128, but this would add 68 replays from only 64 attempts.
    last["snapshot_heads"]["graph_replays"] = 128
    path.write_text(json.dumps(first) + "\n" + json.dumps(last) + "\n")
    with pytest.raises(ValueError, match="graph counters"):
        _logs(fast_train, 16824, 16826, dict(source=FAST_SOURCE, lineage="formal", engine="engine"))
    # Internally consistent optimizer counts can still disagree with the other ranks.
    first.update(minibatches=2, critic_only_steps=2, adam_graph_counts=dict(eager=2, replay=0),
                 clip_graph_counts=dict(eager=1, replay=1))
    write(path, first)
    with pytest.raises(ValueError, match="step count differs"):
        audit(tmp_path)


@pytest.mark.parametrize(("field", "value", "error"), [
    ("step_learner_rows", 1, "unbalanced learner rows"),
    ("carried_rows", -1, "participation counters"),
    ("step_matches", False, "participation counters"),
    ("population", _population(1002, 227, 507, 435), "inconsistent population seats"),
    ("population", _population(1002, 608, 8691, 54), "inconsistent population decisions"),
    ("population", _population(2, 508, 7, 4), "inconsistent population decisions"),
    ("population", _population(1002, 608, 507., 54), "invalid population counters"),
])
def test_bad_participation_is_visible_even_if_sample_totals_agree(tmp_path, fast_train, field, value, error):
    path = fast_train / "rank-7/metrics.jsonl"
    row = json.loads(path.read_text().splitlines()[0])
    write(path, row | {field: value})
    with pytest.raises(ValueError, match=error + ".*16825"):
        audit(tmp_path)


def test_global_step_counts_cross_check_local_population(tmp_path):
    train = _handoff(tmp_path, timed=True, start=12506) / "train"
    identity = dict(source=GLOBAL_SOURCE, lineage="formal", engine="engine")
    for rank in range(8):
        folder = train / f"rank-{rank}" if rank else train
        write(folder / "manifest.json", _manifest(rank, GLOBAL_SOURCE))
        # This release starts non-writers at zero and preserves the writer.
        population = _population(1, 508, rank, 4) if rank else _population(1001, 608, 500, 54)
        population["counts_since_update"] = 12506 if rank else 0
        row = _formal_row(12507) | dict(
            population=population, step_snapshot_decisions=rank, step_snapshot_seat_matches=4,
            global_snapshot_counts_since_update=12506, global_step_snapshot_decisions=28,
            global_snapshot_decisions=28, global_step_snapshot_seat_matches=32, global_snapshot_seat_matches=32)
        write(folder / "metrics.jsonl", row)
    totals, _, writer = _logs(train, 12506, 12507, identity, writer=WRITER)
    assert writer == _Population(1001, 608, 500, 54)
    assert totals["snapshot_decisions"] == 28 and totals["snapshot_seat_matches"] == 32
    for field, value in (("step_snapshot_decisions", 0), ("global_step_snapshot_seat_matches", 30),
                         ("global_snapshot_seat_matches", 30), ("global_snapshot_decisions", 28.),
                         ("global_snapshot_counts_since_update", 16824)):
        write(train / "rank-7/metrics.jsonl", row | {field: value})
        with pytest.raises(ValueError, match="snapshot.*rank-7.*12507"):
            _logs(train, 12506, 12507, identity, writer=WRITER)


@pytest.mark.parametrize("timed", [False, True])
def test_offline_handoff_and_incomplete_rank(tmp_path, timed):
    root = tmp_path
    job = _handoff(root, timed)
    chain = root / "chain"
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
        assert result["participation"][2] == dict(start=13, reviewed_through=14, assigned_tables=1024,
                                                   decisions=65536, learner_rows=8, update_samples=8,
                                                   carried_rows=0)
    report["shards"].pop()
    write(folder / "merged.json", report)
    with pytest.raises(ValueError, match="shards"):
        audit(root)
    (job / "train/rank-7/metrics.jsonl").write_text("")
    with pytest.raises(ValueError, match="rank-7"):
        audit(root)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def sync_recovery(tmp_path):
    job = _handoff(tmp_path, timed=True)
    review = json.loads((job / "review.json").read_text())
    review.update(start=13, account="2|FAILED|4:0|", sync_recovery="rescue/train/latest.pt",
                  verified_sha256=_sha(job / "verified.sha256"))
    write(job / "review.json", review)
    return job, json.loads((job.parent / "state.json").read_text())


def test_sync_recovery_needs_one_matching_pin_and_the_exact_file_list(tmp_path, sync_recovery):
    job, state = sync_recovery
    review = job / "review.json"
    pin = _sha(review)
    write(tmp_path / "live/public.json", dict(evaluating=None))
    write(tmp_path / "live/u1488/merged.json", dict(deal_set_sha256="same"))
    with pytest.raises(ValueError, match="incomplete job 2"):
        audit(tmp_path)
    result = audit(tmp_path, sync_reviews=[pin])
    assert result["sync_review_sha256"] == [pin]
    assert result["reviewed_through"] == 14
    with pytest.raises(ValueError, match="unused sync review"):
        _chain(tmp_path, state, sync_reviews=[pin, "b" * 64])
    review.write_bytes(review.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="incorrect --sync-review"):
        _chain(tmp_path, state, sync_reviews=[pin])
    verified = job / "verified.sha256"
    verified.write_bytes(verified.read_bytes().replace(b"  train", b" train"))
    with pytest.raises(ValueError, match="unverified sync recovery"):
        _chain(tmp_path, state, sync_reviews=[_sha(review)])


@pytest.mark.parametrize("file,changes,error", [
    ("review.json", dict(account="2|FAILED|1:0|"), "unverified sync recovery"),
    ("review.json", dict(start=12), "unverified sync recovery"),
    ("review.json", dict(sync_recovery="runs/borel2-2/train/latest.pt"), "unverified sync recovery"),
    ("review.json", dict(digest="b" * 64), "resume digest"),
    ("train/segment.json", dict(stop=14, complete=True, interrupted=False), "unverified sync recovery"),
    ("train/segment.json", dict(returncode=1), "incomplete job"),
    ("train/rank-7/metrics.jsonl", dict(actor_grad_norm=0), "invalid metrics"),
    ("paired.json", {"update-000124.pt": {"sha": "b" * 64}}, "paired copy"),
])
def test_sync_pin_does_not_waive_handoff_checks(tmp_path, sync_recovery, file, changes, error):
    job, state = sync_recovery
    path = job / file
    write(path, json.loads(path.read_text()) | changes)
    with pytest.raises(ValueError, match=error):
        _chain(tmp_path, state, sync_reviews=[_sha(job / "review.json")])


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
    report = "docs/reports/example-2026-12-26.md"
    monkeypatch.setattr(check_docs, "files", lambda: [check_docs.INDEX, report])
    (tmp_path / "docs/reports").mkdir(parents=True)
    (tmp_path / check_docs.INDEX).write_text(
        "- 2026-12-26 · [试验](example-2026-12-26.md) · 〔历史〕 — 运行回执。")
    (tmp_path / report).write_text("# 试验\n\n[receipt](../../.work/test.log)")
    assert check_docs.main() == 0
    assert check_docs.main(check_work=True) == 1
    assert "missing local evidence: .work/test.log" in capsys.readouterr().out
    (tmp_path / ".work").mkdir()
    (tmp_path / ".work/test.log").touch()
    assert check_docs.main(check_work=True) == 0
