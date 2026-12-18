"""Exploration schedule (Borel 2 component 5, train/history_exploration.py).

Acceptance (docs/reports/borel2-components-brief-2026-12-16.md, section 8): the
weighted entropy computed by hand on a small batch; unit weights equal the
global ``--entropy`` exactly; the PPO ratio does not depend on the weights;
microbatches and two processes agree; a resumed run continues the schedule; a
zero solo share draws nothing extra; relaxed tables follow seed and table.
"""
from __future__ import annotations

from dataclasses import replace
import os
import socket

import numpy as np
import pytest
import torch

from train import history_exploration as ex
from train.history_config import HistoryPPOConfig, config_dict
from train.history_population import HistoryPopulation
from train.history_ppo import HistoryTrainer, borel2_stat_keys, segment_entropy
from train.history_model import fresh_player, segment_log_softmax
from tests.helpers import small_trainer, torch_mode

ON = dict(entropy_floor=0.3, entropy_tighten_start=0, entropy_tighten_end=0)


def test_stage_and_weights_by_hand() -> None:
    config = HistoryPPOConfig(entropy_floor=0.4, entropy_clear_low=0.5, entropy_clear_high=0.9,
                              entropy_tighten_start=100, entropy_tighten_end=300)
    assert [ex.stage(config, d) for d in (0, 100, 200, 300, 900)] == [0.0, 0.0, 0.5, 1.0, 1.0]
    sharp = replace(config, entropy_tighten_start=50, entropy_tighten_end=50)
    assert (ex.stage(sharp, 49), ex.stage(sharp, 50)) == (0.0, 1.0)
    # Three decisions: top 0.4 (hesitant), 0.7 (half clear), 0.95 (clear).
    probs = [[0.4, 0.35, 0.25], [0.7, 0.3], [0.95, 0.03, 0.02]]
    log_probs = torch.log(torch.tensor([p for d in probs for p in d], dtype=torch.float64))
    rows = torch.tensor([i for i, d in enumerate(probs) for _ in d])
    weight = ex.entropy_weights(log_probs, rows, 3, config, 0.5)
    expected = [1.0, 1 - 0.6 * 0.5 * 0.5, 1 - 0.6 * 0.5 * 1.0]
    assert weight.tolist() == pytest.approx(expected)
    relaxed = ex.entropy_weights(log_probs, rows, 3, config, 0.5, torch.tensor([0, 0, 1]))
    assert relaxed.tolist() == pytest.approx(expected[:2] + [1.0])
    entropy = torch.tensor([-sum(p * np.log(p) for p in d) for d in probs], dtype=torch.float64)
    stats = ex.weighted_entropy(entropy, weight)
    assert stats["entropy_weighted"].item() == pytest.approx(
        sum(w * e for w, e in zip(expected, entropy.tolist())) / 3)
    assert stats["entropy_weight_mean"].item() == pytest.approx(sum(expected) / 3)
    assert stats["entropy_tightened_fraction"].item() == pytest.approx(2 / 3)
    full = ex.entropy_weights(log_probs, rows, 3, config, 1.0)
    assert full.min().item() == pytest.approx(0.4)          # never below the floor


def _batch(trainer: HistoryTrainer) -> np.ndarray:
    trainer.collect()
    trainer.buffer.finalize(trainer.refresh_values(), 1.0, 0.95)
    return trainer.buffer.samples[:120]


def test_trainer_weighted_entropy_matches_a_hand_computation(tmp_path) -> None:
    trainer = HistoryTrainer(small_trainer(**ON), tmp_path)
    rows = _batch(trainer)
    terms = trainer.minibatch_loss(rows)
    with torch.no_grad():
        inputs, _ = trainer.buffer.decision_inputs(rows, trainer.store, trainer.device)
        log_probs = trainer.actor.candidate_log_probs(inputs)
        probs = log_probs.exp()
        top = torch.zeros(inputs.decisions, dtype=torch.float64)
        entropy = torch.zeros(inputs.decisions, dtype=torch.float64)
        for i, (p, lp) in enumerate(zip(probs.double(), log_probs.double())):
            d = int(inputs.rows[i])
            top[d] = max(top[d], p)
            entropy[d] -= p * lp
        clear = ((top - 0.5) / 0.4).clamp(0, 1)
        weight = 1 - 0.7 * clear
        expected = (weight * entropy).mean().item()
    assert terms["entropy_weighted"].item() == pytest.approx(expected, rel=1e-5)
    assert terms["entropy"].item() == pytest.approx(entropy.mean().item(), rel=1e-5)
    assert terms["entropy_weight_mean"].item() == pytest.approx(weight.mean().item(), rel=1e-5)
    assert (terms["policy_total"] - terms["policy_loss"]).item() == pytest.approx(
        -trainer.config.entropy * terms["entropy_weighted"].item(), rel=1e-5, abs=1e-7)


def test_the_ratio_does_not_depend_on_the_weights(tmp_path) -> None:
    trainer = HistoryTrainer(small_trainer(**ON), tmp_path)
    rows = _batch(trainer)
    weighted = trainer.minibatch_loss(rows)
    trainer.config = replace(trainer.config, entropy_floor=1.0)
    plain = trainer.minibatch_loss(rows)
    for key in ("policy_loss", "approx_kl", "clip_fraction", "ratio_deviation", "entropy",
                "value_loss"):
        assert torch.equal(weighted[key], plain[key]), key
    assert "entropy_weighted" not in plain
    assert weighted["entropy_weight_mean"].item() < 1.0 or weighted["entropy_tightened_fraction"].item() == 0


def test_unit_weights_train_exactly_like_the_global_entropy(tmp_path) -> None:
    with torch_mode(threads=1, deterministic=True):
        runs = {}
        for name, extra in {"off": {}, "unit": dict(entropy_floor=0.3,
                                                     entropy_tighten_start=10 ** 12,
                                                     entropy_tighten_end=10 ** 12)}.items():
            trainer = HistoryTrainer(small_trainer(updates=2, **extra), tmp_path / name)
            lines = [trainer.update() for _ in range(2)]
            runs[name] = (trainer, lines)
    (off, off_lines), (unit, unit_lines) = runs["off"], runs["unit"]
    for a, b in zip(off_lines, unit_lines):
        for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"):
            assert a[key] == b[key], key
        assert b["entropy_weight_mean"] == 1.0 and b["entropy_weighted"] == b["entropy"]
        assert b["entropy_stage"] == 0.0
    for (name, p), q in zip(off.actor.state_dict().items(), unit.actor.state_dict().values()):
        assert torch.equal(p, q), name


def test_microbatches_match_the_whole_minibatch(tmp_path) -> None:
    grads, stats = [], []
    for name, micro in (("whole", 0), ("micro", 1)):
        trainer = HistoryTrainer(small_trainer(microbatch_matches=micro, **ON), tmp_path / name)
        rows = _batch(trainer)
        trainer.actor.zero_grad(set_to_none=True)
        trainer.critic.zero_grad(set_to_none=True)
        terms = trainer._accumulate_chunks(rows)
        assert trainer.microbatches == (1 if micro == 0 else len(trainer.buffer.match_chunks(rows, 1)))
        stats.append({k: float(terms[k].detach()) for k in ("entropy_weighted", "entropy_weight_mean",
                                                            "policy_loss")})
        grads.append(torch.cat([p.grad.reshape(-1) for p in trainer.actor.parameters()
                                if p.grad is not None]))
    # policy_loss is a mean of normalized advantages here (about 1e-7): absolute noise only.
    assert stats[0] == pytest.approx(stats[1], rel=1e-5, abs=1e-6)
    torch.testing.assert_close(grads[0], grads[1], rtol=1e-4, atol=1e-6)


def test_relaxed_tables_follow_seed_window_and_table(tmp_path) -> None:
    a = ex.relaxed_tables(3, 0, 5, 1000, 0.2)
    assert np.array_equal(a, ex.relaxed_tables(3, 0, 5, 1000, 0.2))
    assert not np.array_equal(a, ex.relaxed_tables(3, 0, 6, 1000, 0.2))
    assert not np.array_equal(a, ex.relaxed_tables(3, 1, 5, 1000, 0.2))
    assert 0.15 < a.mean() < 0.25
    config = small_trainer(entropy_relax_period=2, entropy_relax_share=0.5, num_envs=8, **ON)
    env = np.array([0, 1, 2, 3, 4, 5, 6, 7, 0, 1])
    version = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 5])
    rows = ex.relaxed_rows(config, 0, env, version)
    for r, (e, v) in enumerate(zip(env, version)):
        assert rows[r] == ex.relaxed_tables(config.seed, 0, v // 2, 8, 0.5)[e]
    trainer = HistoryTrainer(config, tmp_path)
    batch = _batch(trainer)
    data = trainer.buffer.compact()
    relaxed = ex.relaxed_rows(config, 0, data["env"][batch], data["version"][batch])
    assert relaxed.any()
    seen = {}
    original = ex.entropy_weights

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        seen["weight"] = out
        return out
    ex.entropy_weights = spy
    try:
        trainer.minibatch_loss(batch)
    finally:
        ex.entropy_weights = original
    assert torch.all(seen["weight"][torch.as_tensor(relaxed)] == 1.0)


def _old_assignment(population: HistoryPopulation) -> list[int]:
    """The assignment loop before the solo share existed."""
    seats = np.zeros(4, np.int64)
    eligible = sorted(population.models)[-population.recent:]
    if eligible:
        anchor = int(population.rng.integers(4))
        for seat in range(4):
            if seat != anchor and population.rng.random() < population.probability:
                pool = eligible
                if population.archive and population.rng.random() < population.archive_share:
                    pool = population.archive
                seats[seat] = population.rng.choice(pool)
    return seats.tolist()


def test_solo_tables_and_no_extra_draws_when_off() -> None:
    actor, _ = fresh_player(small_trainer().policy_config(), 3)
    make = lambda: HistoryPopulation(actor, "lineage", 5, snapshot_probability=0.3)
    empty = make()
    empty.solo_share = 1.0
    state = empty.rng.bit_generator.state
    assert empty.assignment(0, 0) == [0, 0, 0, 0]           # no snapshots: unchanged
    assert empty.rng.bit_generator.state == state
    current, old = make(), make()
    for population in (current, old):
        population.snapshot(1)
        population.snapshot(2)
    seats = [current.assignment(e, 0) for e in range(50)]
    assert seats == [_old_assignment(old) for _ in range(50)]
    assert current.rng.bit_generator.state == old.rng.bit_generator.state
    solo = make()
    solo.snapshot(1)
    solo.solo_share = 1.0
    for e in range(30):
        assigned = np.asarray(solo.assignment(e, 0))
        assert (assigned == 0).sum() == 1 and (assigned != 0).sum() == 3
    assert solo.solo_tables == solo.tables_assigned == 30
    assert "solo_share" not in solo.state_dict() and "solo_share" not in solo.config()


def test_resume_continues_the_schedule(tmp_path) -> None:
    config = small_trainer(updates=3, entropy_floor=0.3, entropy_tighten_start=200,
                           entropy_tighten_end=1100, solo_learner_share=0.5, snapshot_updates=1)
    straight = HistoryTrainer(config, tmp_path / "straight")
    expected = [straight.update()["entropy_stage"] for _ in range(3)]
    first = HistoryTrainer(replace(config, updates=2), tmp_path / "first")
    stages = [first.update()["entropy_stage"] for _ in range(2)]
    path = first.save()
    resumed = HistoryTrainer(config, tmp_path / "resumed", resume=path)
    assert resumed.config.entropy_floor == 0.3 and resumed.population.solo_share == 0.5
    stages.append(resumed.update()["entropy_stage"])
    assert stages == expected
    assert expected == pytest.approx([0.0, 160 / 900, 520 / 900])
    line = HistoryTrainer(config, tmp_path / "solo").update()
    assert line["tables_assigned"] == 4 and line["solo_learner_table_share"] == 0.0


def test_switched_off_records_gain_no_fields(tmp_path) -> None:
    config = HistoryPPOConfig()
    keys = config_dict(config)
    assert not any(k.startswith(("entropy_", "solo_")) for k in keys)
    assert borel2_stat_keys(config) == ()
    trainer = HistoryTrainer(small_trainer(snapshot_updates=1), tmp_path)
    line = trainer.update()
    assert not ({"entropy_stage", "entropy_weighted", "solo_learner_table_share",
                 "tables_assigned"} & set(line))
    payload = trainer.payload()
    assert not any(k.startswith(("entropy_", "solo_")) for k in payload["config"])
    assert "solo_share" not in payload["population"]
    on = small_trainer(entropy_floor=0.5)
    assert config_dict(on)["entropy_floor"] == 0.5 and "entropy_clear_low" not in config_dict(on)


def test_invalid_settings_are_refused() -> None:
    for bad in (dict(entropy_floor=0.0), dict(entropy_floor=1.5), dict(entropy_floor=float("nan")),
                dict(entropy_clear_low=0.9, entropy_clear_high=0.5),
                dict(entropy_tighten_start=10, entropy_tighten_end=5),
                dict(entropy_floor=0.5, entropy_relax_period=-1),
                dict(entropy_floor=0.5, entropy_relax_share=1.5),
                dict(entropy_relax_period=3), dict(solo_learner_share=-0.1)):
        with pytest.raises(ValueError):
            HistoryPPOConfig(**bad)


def _ddp_worker(rank, world, port, root, queue):
    import torch.distributed as dist

    from train.history_ddp import HistoryDDPTrainer

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.set_num_threads(1)
    try:
        config = small_trainer(updates=2, entropy_floor=0.3, entropy_tighten_start=0,
                               entropy_tighten_end=1440, entropy_relax_period=1,
                               solo_learner_share=0.5, snapshot_updates=1)
        trainer = HistoryDDPTrainer(config, os.path.join(root, f"rank-{rank}"),
                                    rank=rank, world_size=world)
        lines = [trainer.update() for _ in range(2)]
        checksum = float(sum(p.detach().double().sum() for p in trainer.parameters_all()))
        queue.put(dict(rank=rank, checksum=checksum, stages=[l["entropy_stage"] for l in lines],
                       finite=all(np.isfinite(l["entropy_weighted"]) for l in lines)))
    finally:
        dist.destroy_process_group()


def test_two_processes_share_the_schedule(tmp_path) -> None:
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
    # 360 decisions per process per update, two processes: the stage counts both.
    assert results[0]["stages"] == results[1]["stages"] == pytest.approx([0.0, 720 / 1440])
    assert all(r["finite"] for r in results)
