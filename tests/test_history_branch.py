"""Branch learning from training decisions (Borel 2 component 4, train/history_branch.py).

Acceptance (docs/reports/borel2-components-brief-2026-12-16.md, section 7): the
exported state is the collected decision and changes nothing; with the loss
weight at zero, collection, advantages, PPO data and the updated policy equal a
run without branches bit for bit; the labels equal component 1's ``expand`` from
the same saved points; no points, label-free minibatches, rounds carried across
updates, several learner seats, snapshot seats, two processes and resume.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import json
import os
import socket
from types import SimpleNamespace

import gd
import numpy as np
import pytest
import torch

from eval.q_offline import hidden_counts
from eval.rerun import SeatRerunner, load_points, save_points
from train import history_branch as hb
from train.history_config import HistoryPPOConfig, config_dict
from train.history_ppo import HistoryTrainer, borel2_stat_keys
from tests.helpers import small_trainer, torch_mode

BRANCH = dict(aux_heads="branch", branch_points=6)


def _pending_record(env) -> dict:
    batch = env.pending()
    return {"obs": np.array(batch.obs), "cand": np.array(batch.cand),
            "offsets": np.array(batch.offsets), "hidden": np.array(batch.hidden_counts),
            "seat": np.array(batch.seat), "choice": np.array(batch.greedy_choice)}


def test_row_state_copies_the_pending_decision_and_changes_nothing() -> None:
    config = HistoryPPOConfig()
    make = lambda: gd.VecEnv(num_envs=3, num_threads=1, seed=11, actions=config.action_config(),
                             log_public_actions=True, log_env_limit=3)
    plain, probed = make(), make()
    plain.reset()
    probed.reset()
    engine = gd.Engine(gd.RuleConfig.house(), config.action_config())
    with pytest.raises(Exception):
        probed.row_state(0)        # before pending()
    for _ in range(150):
        a, b = _pending_record(plain), _pending_record(probed)
        for row in range(len(b["seat"])):
            state = probed.row_state(row)
            seat = int(b["seat"][row])
            assert int(state.to_move) == seat
            assert np.array_equal(np.asarray(state.observation(seat), np.float32),
                                  b["obs"][row])
            lo, hi = b["offsets"][row], b["offsets"][row + 1]
            encoded = np.asarray([engine.encode_action(x, state, seat)
                                  for x in engine.legal_actions(state)], np.float32)
            assert np.array_equal(encoded, b["cand"][lo:hi])
            assert np.array_equal(hidden_counts(state, seat).reshape(-1),
                                  b["hidden"].reshape(len(b["seat"]), -1)[row])
        for key in a:
            assert np.array_equal(a[key], b[key]), key
        with pytest.raises(IndexError):
            probed.row_state(len(b["seat"]))
        plain.step(a["choice"].astype(np.int32))
        probed.step(b["choice"].astype(np.int32))
        ea = [(e.env_id, e.match_id, e.seat, e.phase, e.action.as_tuple()) for e in plain.drain_public_actions()]
        eb = [(e.env_id, e.match_id, e.seat, e.phase, e.action.as_tuple()) for e in probed.drain_public_actions()]
        assert ea == eb
        ra = [(r.env_id, r.round_index, list(r.seat_return)) for r in plain.drain_finished_rounds()]
        rb = [(r.env_id, r.round_index, list(r.seat_return)) for r in probed.drain_finished_rounds()]
        assert ra == rb


def test_quotas_classes_and_candidates() -> None:
    assert hb.quotas(6, 0.2) == {"hesitant": 5, "confident": 1}
    assert hb.quotas(1, 0.2) == {"hesitant": 1, "confident": 0}
    assert hb.quotas(4, 1.0) == {"hesitant": 0, "confident": 4}
    assert hb.quotas(0, 0.5) == {"hesitant": 0, "confident": 0}
    log = np.log(np.array([[0.5, 0.35], [0.95, 0.03], [0.6, 0.2], [0.92, 0.05]], np.float32))
    assert hb.classify(log).tolist() == [0, 1, -1, 1]

    probs = np.array([0.05, 0.4, 0.3, 0.15, 0.1])
    class Draws:
        """A stand-in generator: ``random()`` returns ``value``; ``integers`` the first."""
        def __init__(self, value: float) -> None:
            self.value = value

        def random(self) -> float:
            return self.value

        def integers(self, n: int) -> int:
            return 0

    never = Draws(1.0)                  # no rare candidate
    assert hb.pick_candidates(probs, 1, 4, 4, never) == [1, 4, 2, 3]
    assert hb.pick_candidates(probs, 1, 1, 3, never) == [1, 2, 3]
    assert hb.pick_candidates(probs, 1, 4, 2, never) == [1, 4]
    always = Draws(0.0)
    assert hb.pick_candidates(probs, 1, 1, 3, always) == [1, 2, 0]    # rare: first outside
    assert hb.pick_candidates(probs, 1, 4, 4, always) == [1, 4, 2, 0]
    assert hb.pick_candidates(np.array([0.6, 0.4]), 0, 0, 4, always) == [0, 1]


def test_branch_batch_pairs_and_loss() -> None:
    rows = np.array([7, 3, 9])
    counts = np.array([4, 2, 5])
    labels = {3: (np.array([1, 0]), np.array([0.0, -2.0], np.float32)),
              9: (np.array([2, 4, 0]), np.array([0.0, 1.0, 3.0], np.float32)),
              5: (np.array([0, 1]), np.array([0.0, 1.0], np.float32))}
    flat, cand, ref, target = hb.branch_batch(rows, counts, labels)
    assert flat.tolist() == [5, 4, 8, 10, 6]
    assert cand.tolist() == [1, 3, 4] and ref.tolist() == [0, 2, 2]
    assert target.tolist() == [-2.0, 1.0, 3.0]
    values = torch.tensor([0.5, 1.0, 0.0, 2.0, -1.0], requires_grad=True)
    out = hb.branch_loss(values, torch.as_tensor(cand), torch.as_tensor(ref),
                         torch.as_tensor(target), len(rows))
    expected = ((0.5 - (-2.0)) ** 2 + (2.0 - 1.0) ** 2 + (-1.0 - 3.0) ** 2) / 3
    assert out["branch_loss"].item() == pytest.approx(expected)
    assert out["branch_zero_loss"].item() == pytest.approx((4 + 1 + 9) / 3)
    assert out["branch_pairs_per_row"].item() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        hb.branch_batch(rows, np.array([4, 1, 5]), labels)
    empty = hb.branch_batch(np.array([1, 2]), np.array([3, 3]), labels)
    assert all(len(a) == 0 for a in empty)
    head = torch.nn.Linear(3, 1)
    zero = hb.branch_loss(head(torch.zeros(0, 3)).squeeze(-1), *(torch.as_tensor(a) for a in empty[1:]), 2)
    zero["branch_loss"].backward()
    assert zero["branch_loss"].item() == 0.0 and head.weight.grad is not None


def test_points_are_the_collected_rows_and_labels_match_component_one(tmp_path) -> None:
    trainer = HistoryTrainer(small_trainer(aux_heads="branch", branch_points=12), tmp_path / "run")
    trainer.collect()
    stats = trainer.play_branches()
    points, rerun_points, results = trainer.branch_last
    assert stats["points"] == len(points) == len(rerun_points) > 0
    assert len({p.seat for p in points}) >= 2        # several learner seats
    data = trainer.buffer.compact()
    engine = gd.Engine(gd.RuleConfig.house(), trainer.config.action_config())
    for p, rp, result in zip(points, rerun_points, results):
        row = p.row
        state = gd.MatchState.deserialize(rp.state)
        seat = int(data["seat"][row])
        assert (p.env, p.match, p.seat, p.chosen) == (int(data["env"][row]), int(data["match"][row]),
                                                      seat, int(data["chosen"][row]))
        assert data["phase"][row] == hb.PLAY
        assert np.array_equal(np.asarray(state.observation(seat), np.float32),
                              data["obs"][row].astype(np.float32))
        lo, n = data["cand_start"][row], data["cand_count"][row]
        encoded = np.asarray([engine.encode_action(a, state, seat) for a in engine.legal_actions(state)],
                             np.float32)
        assert np.array_equal(encoded, data["cand"][lo:lo + n].astype(np.float32))
        assert np.array_equal(hidden_counts(state, seat).reshape(-1), data["hidden"][row])
        tokens, _, _ = trainer.store.stream(p.env, p.match).arrays()
        assert p.prefix == data["prefix"][row] == len(rp.stream["tokens"])
        assert np.array_equal(rp.stream["tokens"], tokens[:p.prefix])
        cands, diffs = trainer.buffer.branch_labels[row]
        assert cands.tolist() == result["greedy_candidates"] and cands[0] == rp.top
        assert diffs.tolist() == result["greedy_diff_vs_top"] and diffs[0] == 0
        assert len(cands) <= trainer.config.branch_candidates
        assert p.chosen in cands.tolist()
    # Component 1 from the saved points, with its own copies of the models.
    save_points(tmp_path / "points.pkl", rerun_points)
    loaded, _ = load_points(tmp_path / "points.pkl")
    runner = SeatRerunner({"0": copy.deepcopy(trainer.actor)}, trainer.config.action_config(),
                          prepare=False)
    again = runner.expand(loaded, candidates=[r["greedy_candidates"] for r in results])
    for a, b in zip(again, results):
        assert a["greedy_candidates"] == b["greedy_candidates"]
        assert a["greedy_returns"] == b["greedy_returns"]
        assert a["greedy_diff_vs_top"] == b["greedy_diff_vs_top"]


def _final(trainer: HistoryTrainer) -> dict:
    return {**{f"actor.{k}": v for k, v in trainer.actor.state_dict().items()},
            **{f"critic.{k}": v for k, v in trainer.critic.state_dict().items()}}


PPO_KEYS = ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
            "update_samples", "step_learner_rows", "carried_rows")


def test_zero_weight_branches_leave_training_bitwise_unchanged(tmp_path) -> None:
    # One thread: the CPU learner is bit-reproducible only then (two runs without
    # branches already differ in the last bits with several threads).
    with torch_mode(threads=1, deterministic=True):
        _zero_weight_branches(tmp_path)


def _zero_weight_branches(tmp_path) -> None:
    runs = {}
    for name, extra in {"off": dict(aux_heads="branch"),
                        "zero": dict(aux_heads="branch", branch_points=8, branch_coef=0.0)}.items():
        trainer = HistoryTrainer(small_trainer(updates=3, snapshot_updates=1, **extra),
                                 tmp_path / name)
        lines, samples = [], []
        original = trainer.learn

        def learn(trainer=trainer, original=original):
            samples.append({k: trainer.buffer.compact()[k].copy()
                            for k in ("obs", "cand", "chosen", "logp", "seat", "env")})
            out = original()
            samples[-1]["advantage"] = trainer.buffer.advantage.copy()
            samples[-1]["returns"] = trainer.buffer.returns.copy()
            return out
        trainer.learn = learn
        for _ in range(3):
            lines.append(trainer.update())
        runs[name] = (trainer, lines, samples)
    (off, off_lines, off_samples), (zero, zero_lines, zero_samples) = runs["off"], runs["zero"]
    assert all(line["branch"]["points"] > 0 for line in zero_lines)
    assert all("branch" not in line for line in off_lines)
    for a, b in zip(off_samples, zero_samples):
        for key in a:
            assert np.array_equal(a[key], b[key]), key
    for a, b in zip(off_lines, zero_lines):
        for key in PPO_KEYS:
            assert a[key] == b[key], key
    final_off, final_zero = _final(off), _final(zero)
    for key, value in final_off.items():
        assert torch.equal(value, final_zero[key]), key
    assert torch.equal(off.generator.get_state(), zero.generator.get_state())
    assert off.rng.bit_generator.state == zero.rng.bit_generator.state


def test_labels_follow_rows_carried_into_the_next_update(tmp_path) -> None:
    trainer = HistoryTrainer(small_trainer(aux_heads="branch", branch_points=16, steps_per_update=40,
                                           updates=2), tmp_path)
    trainer.collect()
    trainer.play_branches()
    data = trainer.buffer.compact()
    keys = lambda d, r: (int(d["env"][r]), int(d["match"][r]), int(d["round"][r]), int(d["seat"][r]),
                         int(d["chosen"][r]), d["obs"][r].tobytes())
    before = {keys(data, row): label for row, label in trainer.buffer.branch_labels.items()}
    open_rows = {r for t in trainer.buffer.trajectories if not t.complete for r in t.rows}
    carried = {keys(data, r) for r in open_rows} & set(before)
    assert carried, "the fixture should leave a labelled row in an unfinished round"
    trainer.learn()
    trainer.buffer.next_iteration()
    after = trainer.buffer.compact()
    remaining = {keys(after, row): label for row, label in trainer.buffer.branch_labels.items()}
    assert set(remaining) == carried
    for key in carried:
        assert np.array_equal(remaining[key][0], before[key][0])
        assert np.array_equal(remaining[key][1], before[key][1])
    line = trainer.update()        # the carried labels train once their round completes
    assert np.isfinite(line["branch_loss"])


def test_no_points_and_label_free_minibatches(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(hb, "HESITANT_MARGIN", -1.0)
    monkeypatch.setattr(hb, "CONFIDENT_TOP", 2.0)
    trainer = HistoryTrainer(small_trainer(**BRANCH), tmp_path / "none")
    line = trainer.update()
    assert line["branch"]["points"] == 0 and line["branch"]["eligible"] > 0
    assert line["branch_loss"] == 0.0 and line["branch_pairs_per_row"] == 0.0
    monkeypatch.undo()
    trainer = HistoryTrainer(small_trainer(**BRANCH), tmp_path / "rows")
    trainer.collect()
    trainer.play_branches()
    trainer.buffer.finalize(trainer.refresh_values(), 1.0, 0.95)
    free = np.setdiff1d(trainer.buffer.samples, list(trainer.buffer.branch_labels))[:50]
    terms = trainer.minibatch_loss(free)
    assert terms["branch_loss"].item() == 0.0 and terms["branch_pairs_per_row"].item() == 0.0
    trainer.actor.zero_grad(set_to_none=True)
    terms["policy_total"].backward()
    grads = [p.grad for n, p in trainer.actor.named_parameters() if n.startswith("branch_head.")]
    assert grads and all(g is not None and not g.any() for g in grads)


def test_snapshot_seats_play_their_own_models(tmp_path) -> None:
    trainer = HistoryTrainer(small_trainer(aux_heads="branch", branch_points=12, snapshot_updates=1),
                             tmp_path)
    identity = trainer._snapshot_population()
    with torch.no_grad():       # make the snapshot differ from the learner
        for p in trainer.population.models[identity].parameters():
            p.add_(0.05)
    calls = []
    original = SeatRerunner._forward

    def forward(self, key, branches):
        calls.append(key)
        return original(self, key, branches)
    import eval.rerun
    eval.rerun.SeatRerunner._forward = forward
    try:
        line = trainer.update()
    finally:
        eval.rerun.SeatRerunner._forward = original
    points = trainer.branch_last[0]
    assert any((p.seats != 0).any() for p in points)
    assert str(identity) in calls and "0" in calls
    assert line["branch"]["labels"] > 0 and np.isfinite(line["branch_loss"])


def test_branch_replays_offloaded_triton_snapshot_without_changing_it(tmp_path, device) -> None:
    if device == "cuda":
        pytest.importorskip("triton")
    cfg = small_trainer(**BRANCH, candidate_router_rounds=1, candidate_router_width=32,
                        candidate_router_heads=4, candidate_router_slots=4,
                        rollout_kv_cache=True, rollout_paged_cache=True,
                        batch_snapshot_policies=True, batch_snapshot_encoder=True,
                        candidate_router_triton=device == "cuda",
                        snapshot_updates=1, snapshot_probability=1.0, snapshot_greedy=True)
    trainer = HistoryTrainer(cfg, tmp_path, device=device)
    identity = trainer._snapshot_population()
    trainer.collect()
    snapshot = trainer.population.resolve(identity)
    assert snapshot.bos.device.type == "cpu"
    if device == "cpu":
        # Reproduce the flag inherited by the CPU copy on a CUDA host.
        snapshot.candidate_router_triton = True
    assert trainer.play_branches()["labels"] > 0
    assert all(identity in point.seats for point in trainer.branch_last[0])
    assert snapshot.candidate_router_triton
    assert trainer.actor.candidate_router_triton == cfg.candidate_router_triton


@pytest.mark.parametrize("global_batch", [False, True])
def test_sparse_branch_pairs_have_equal_weight_across_chunks_and_ranks(
        tmp_path, monkeypatch, global_batch) -> None:
    from train.history_ddp import HistoryDDPTrainer

    cfg = small_trainer(**BRANCH, ddp_global_minibatch=global_batch, branch_warmup_updates=0)
    trainer = HistoryDDPTrainer(cfg, tmp_path)
    trainer.collect()
    trainer.learn_summary()
    rows = trainer.buffer.samples
    data = trainer.buffer.compact()
    chunks = trainer.buffer.match_chunks(rows, 1)
    assert len(chunks) >= 3
    # One labelled match, several unlabelled ones, and unequal rank sizes.
    row = int(chunks[0][data["cand_count"][chunks[0]] >= 3][0])
    trainer.buffer.branch_labels[row] = (np.arange(3), np.array([0., 1., -3.], np.float32))
    head = trainer.actor.branch_head

    def gradients():
        return torch.cat([p.grad.flatten() for p in head.parameters()]).clone()

    full = trainer._accumulate_chunks(rows)
    expected = gradients()
    assert expected.norm() > 0 and full["branch_zero_loss"].item() == pytest.approx(5.)
    cfg.microbatch_matches = 1
    trainer.actor.zero_grad()
    split = trainer._accumulate_chunks(rows)
    for key in ("branch_loss", "branch_zero_loss", "branch_pairs_per_row"):
        torch.testing.assert_close(split[key], full[key])
    torch.testing.assert_close(gradients(), expected, atol=1e-6, rtol=1e-4)

    # Emulate a collective for two real ranks, plus an empty padded rank.
    trainer.world_size = 3
    parts = [np.concatenate(chunks[:2]), np.concatenate(chunks[2:]), None]
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor: None)
    totals = trainer._advantage_totals(parts).sum(0)
    assert totals[3:].tolist() == [2, 2]
    trainer.actor.zero_grad()
    for part in parts:
        trainer.backward_minibatch(part, totals)
    torch.testing.assert_close(gradients() / 2, expected, atol=1e-6, rtol=1e-4)


def test_switched_off_records_gain_no_fields(tmp_path) -> None:
    config = HistoryPPOConfig()
    assert not any(k.startswith("branch") for k in config_dict(config))
    assert borel2_stat_keys(config) == ()
    trainer = HistoryTrainer(small_trainer(), tmp_path)
    trainer.update()
    assert trainer.collector.branch_sampler is None
    assert not trainer.buffer.branch_labels
    payload = trainer.payload()
    assert "branch_start_update" not in payload["progress"]
    assert not any(k.startswith("branch") for k in payload["config"])
    on = small_trainer(**BRANCH)
    assert config_dict(on)["branch_points"] == 6
    assert "branch_coef" not in config_dict(on)
    assert "branch_loss" in borel2_stat_keys(on)
    assert "branch_loss" not in borel2_stat_keys(replace(on, branch_coef=0.0))


def test_unsupported_settings_are_refused() -> None:
    with pytest.raises(ValueError, match="branch head"):
        HistoryPPOConfig(branch_points=2)
    with pytest.raises(ValueError, match="tribute_policy"):
        HistoryPPOConfig(aux_heads="branch", branch_points=2, tribute_policy="learned")
    with pytest.raises(ValueError, match="rollout_joint_learner"):
        HistoryPPOConfig(aux_heads="branch", branch_points=2, rollout_joint_learner=True,
                         batch_snapshot_encoder=True, batch_snapshot_policies=True,
                         rollout_kv_cache=True, rollout_paged_cache=True)
    for bad in (dict(branch_points=-1), dict(branch_candidates=1), dict(branch_confident_share=1.5),
                dict(branch_coef=-0.1), dict(branch_coef=float("nan")), dict(branch_warmup_updates=-1)):
        with pytest.raises(ValueError):
            HistoryPPOConfig(aux_heads="branch", **bad)


def test_resume_continues_the_branch_schedule(tmp_path) -> None:
    config = small_trainer(updates=2, aux_heads="branch", branch_points=4, branch_warmup_updates=4,
                           branch_candidates=3)
    trainer = HistoryTrainer(config, tmp_path / "a")
    coefficients = []
    for _ in range(2):
        coefficients.append(trainer.update()["branch_coefficient"])
    path = trainer.save()
    resumed = HistoryTrainer(replace(config, updates=3), tmp_path / "b", resume=path)
    assert resumed.progress["branch_start_update"] == 0
    assert resumed.config.branch_candidates == 3 and resumed.config.branch_points == 4
    coefficients.append(resumed.update()["branch_coefficient"])
    assert coefficients == pytest.approx([config.branch_coef * k / 4 for k in (1, 2, 3)])
    # A lineage without branches starts its ramp at the resume.
    plain = HistoryTrainer(small_trainer(updates=1), tmp_path / "c")
    plain.update()
    base = plain.save()
    extended = HistoryTrainer(small_trainer(updates=2), tmp_path / "d", resume=base,
                              resume_overrides={"aux_heads": "branch", "branch_points": 4})
    assert extended.progress["branch_start_update"] == 1
    assert any(n.startswith("branch_head.") for n, _ in extended.actor.named_parameters())
    line = extended.update()
    assert line["branch"]["points"] > 0 and np.isfinite(line["branch_loss"])


def _ddp_worker(rank, world, port, root, queue):
    import torch.distributed as dist

    from train.history_ddp import HistoryDDPTrainer

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.set_num_threads(1)
    try:
        config = small_trainer(updates=2, aux_heads="branch", branch_points=4, branch_warmup_updates=0)
        trainer = HistoryDDPTrainer(config, os.path.join(root, f"rank-{rank}"),
                                    rank=rank, world_size=world)
        lines = [trainer.update() for _ in range(2)]
        checksum = float(sum(p.detach().double().sum() for p in trainer.parameters_all()))
        queue.put(dict(rank=rank, checksum=checksum,
                       global_time=lines[-1]["global_update_seconds"],
                       local_time=(lines[-1]["collect_seconds"] + lines[-1]["learn_seconds"]
                                   + lines[-1]["branch"]["seconds"]),
                       speed=lines[-1]["global_update_decisions_per_sec"],
                       decisions=lines[-1]["global_step_decisions"],
                       rows=sorted(trainer.branch_last[0][i].row for i in range(len(trainer.branch_last[0]))),
                       finite=all(np.isfinite(l["branch_loss"]) for l in lines),
                       points=[l["branch"]["points"] for l in lines]))
    finally:
        dist.destroy_process_group()


def test_two_processes_learn_from_their_own_branches(tmp_path) -> None:
    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    context = mp.get_context("spawn")
    queue = context.Queue()
    processes = [context.Process(target=_ddp_worker, args=(r, 2, port, str(tmp_path), queue))
                 for r in range(2)]
    for p in processes:
        p.start()
    results = sorted((queue.get(timeout=600) for _ in processes), key=lambda r: r["rank"])
    for p in processes:
        p.join(timeout=60)
        assert p.exitcode == 0
    assert results[0]["checksum"] == results[1]["checksum"]
    assert all(r["finite"] and all(n > 0 for n in r["points"]) for r in results)
    slowest = max(r["local_time"] for r in results)
    for r in results:
        assert r["global_time"] == pytest.approx(slowest)
        assert r["speed"] == pytest.approx(r["decisions"] / slowest)


def test_point_selection_reads_no_hidden_hand() -> None:
    """The sampler sees the rows' own probabilities: other hands do not move it."""
    rng = np.random.default_rng(5)
    n = 40
    rows = SimpleNamespace(
        acting=rng.random(n) < 0.7, phase=np.full(n, hb.PLAY), counts=rng.integers(1, 9, n),
        env_id=np.arange(n) % 4, match_id=np.zeros(n, np.int64), prefix=rng.integers(0, 50, n),
        seat=np.arange(n) % 4, choices=np.zeros(n, np.int32),
        top_log_probs=np.log(np.sort(rng.dirichlet(np.ones(4), n), axis=1)[:, ::-1][:, :2]),
        hidden=rng.integers(0, 2, (n, 3 * 54)))
    collector = SimpleNamespace(env=SimpleNamespace(row_state=lambda i: ("state", i)),
                                assignment=lambda env, match: np.zeros(4, np.int64))
    picks = []
    for _ in range(2):
        sampler = hb.BranchSampler(5, 0.4, (1,))
        sampler.start(3)
        sampler.observe(collector, rows, 100)
        picks.append([(p.row, p.kind, p.state) for p in sampler.points()])
        rows.hidden = rng.integers(0, 2, (n, 3 * 54))     # other hands change
    assert picks[0] == picks[1] and picks[0]
