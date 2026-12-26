"""CPU checks for the Borel 2 learner's packed inputs and backward order."""
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import gd
import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.support.grid import config
from tests.support.rounds import build_stream, decision_inputs, make_caches, round_events
from train import (
    history_critic,
    history_learner,
    history_losses,
    history_rank_encoder,
    history_round_summary,
)
from train.common.buffer import EXCHANGE_PHASES
from train.history_ddp import HistoryDDPTrainer
from train.history_decoder import mask_public_obs
from train.history_model import fresh_player
from train.history_ppo import HistoryTrainer
from train.history_rollout import HIDDEN_DIM
from train.history_round_summary import decode_round_states, plan_rounds, round_plan_host_arrays
from train.history_transfers import upload_arrays
from train.q_critic import expected_value

pytestmark = pytest.mark.usefixtures("exact_torch")


def assert_same_grads(left, right):
    for (name, a), (other, b) in zip(left.named_parameters(), right.named_parameters(), strict=True):
        assert name == other
        if a.grad is None:
            assert b.grad is None, name
        else:
            assert b.grad is not None and torch.equal(a.grad, b.grad), name


@pytest.mark.parametrize("scale", [1.0, 0.75])
def test_staggered_backward_matches_joint_backward(tmp_path, monkeypatch, scale):
    cfg = config()
    joint = HistoryTrainer(cfg, tmp_path / "joint")
    staggered = HistoryTrainer(cfg, tmp_path / "staggered")
    joint.collect()
    _, n = joint.learn_summary()
    assert n > 8
    staggered.buffer, staggered.store = joint.buffer, joint.store
    rows = joint.buffer.samples[:8]
    # Compare to independent rank extraction as well as joint activation lifetimes.
    with monkeypatch.context() as patch:
        patch.setattr(history_losses, "rank_features", lambda *args: None)
        expected = joint.minibatch_loss(rows)
    assert expected["value_total"].requires_grad
    (scale * expected["policy_total"] + scale * expected["value_total"]).backward()

    def redundant_extraction(*args):
        pytest.fail("each encoder must consume the shared rank features")

    monkeypatch.setattr(history_rank_encoder, "rank_features", redundant_extraction)
    monkeypatch.setattr(history_critic, "rank_features", redundant_extraction)
    captured = {}

    def assert_critic_backward(*args):
        assert staggered.critic.head.weight.grad is not None

    def capture_target(module, args, kwargs, output):
        captured["target"] = kwargs["targets"][0]

    def capture_prediction(module, args, output):
        captured["prediction"] = output

    staggered.actor.rank_encoder.register_forward_pre_hook(assert_critic_backward)
    staggered.critic.rank_encoder.register_forward_hook(capture_target, with_kwargs=True)
    staggered.actor.teaching_head.register_forward_hook(capture_prediction)
    actual = staggered._accumulate_chunks(rows, scale)
    assert not actual["value_total"].requires_grad
    assert not captured["target"].requires_grad
    teaching = torch.nn.functional.mse_loss(captured["prediction"], captured["target"])
    assert torch.equal(actual["teaching_loss"], teaching)
    assert expected.keys() == actual.keys()
    for key in expected:
        assert torch.equal(expected[key], actual[key]), key
    for a, b in ((joint.actor, staggered.actor), (joint.critic, staggered.critic)):
        assert_same_grads(a, b)
    for trainer in (joint, staggered):
        trainer.actor_optimizer.step()
        trainer.critic_optimizer.step()
    for a, b in ((joint.actor, staggered.actor), (joint.critic, staggered.critic)):
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            assert torch.equal(x, y)


def test_masked_actor_and_critic_extract_rank_features_separately(tmp_path, monkeypatch):
    trainer = HistoryTrainer(config(private_obs_mode="card_counter"), tmp_path)
    trainer.collect()
    trainer.learn_summary()
    rows = trainer.buffer.samples[:8]
    assert len(rows) == 8
    extracted = {}

    def record(name):
        def extract(obs, *indices):
            assert name not in extracted
            extracted[name] = obs
            return history_losses.rank_features(obs, *indices)
        return extract

    monkeypatch.setattr(history_rank_encoder, "rank_features", record("actor"))
    monkeypatch.setattr(history_critic, "rank_features", record("critic"))
    trainer._accumulate_chunks(rows)
    full = torch.from_numpy(trainer.buffer.compact()["obs"][rows]).float()
    assert torch.equal(extracted["critic"], full)
    assert torch.equal(extracted["actor"], mask_public_obs(full, "card_counter"))
    assert not torch.equal(extracted["actor"], full)


@pytest.mark.parametrize("vrpo", [False, True])
@torch.no_grad()
def test_refresh_uses_only_completed_rows(tmp_path, monkeypatch, vrpo):
    cfg = config(vrpo=vrpo, critic_teaching=not vrpo, critic_calibration=True,
                 snapshot_greedy=vrpo)
    trainer = HistoryTrainer(cfg, tmp_path)
    buffer = trainer.buffer
    rng = np.random.default_rng(12)
    n = 12
    counts = np.tile([2, 3, 4], n // 3)
    offsets = np.r_[0, counts.cumsum()]
    buffer.add_step(
        keep=np.ones(n, bool), env_id=np.tile([0, 1, 0, 1], 3), match_id=np.zeros(n),
        round_index=np.zeros(n), seat=np.tile([0, 0, 1, 1], 3),
        phase=np.full(n, int(gd.Phase.Play)), obs=rng.integers(0, 2, (n, gd.OBS_DIM)),
        hidden=rng.integers(0, 3, (n, HIDDEN_DIM)),
        cand=rng.integers(0, 2, (int(offsets[-1]), gd.ACT_DIM)),
        offsets=offsets, chosen=counts - 1, logp=np.zeros(n), prefix=np.zeros(n), version=0,
        cand_probs=np.repeat(1.0 / counts, counts))
    buffer.finish_round(0, 0, 0, [2.0, -2.0])
    data = buffer.compact()
    obs, hidden = torch.from_numpy(data["obs"]), torch.from_numpy(data["hidden"])
    if vrpo:
        trainer.critic.q_candidate[2].weight.fill_(0.01)

    def reference(rows):
        if not vrpo:
            values = np.zeros(n, np.float32)
            values[rows] = trainer.critic(obs[rows], hidden[rows]).numpy()
            return values
        src = np.concatenate([np.arange(offsets[r], offsets[r + 1]) for r in rows])
        actions = torch.from_numpy(data["cand"][src])
        probs = torch.from_numpy(data["cand_probs"][src])
        counts_d = torch.from_numpy(counts[rows])
        flat = trainer.critic.forward_all(obs[rows], hidden[rows], actions, counts_d)
        q, v = np.zeros(n, np.float32), np.zeros(n, np.float32)
        q[rows] = flat[counts_d.cumsum(0) - 1].numpy()
        v[rows] = expected_value(flat, probs, counts_d).numpy()
        return q, v

    refresh = "refresh_vrpo_values" if vrpo else "refresh_values"
    completed = np.arange(0, n, 2)
    all_rows = reference(np.arange(n))
    expected = reference(completed)
    with monkeypatch.context() as patch:
        patch.setattr(trainer, refresh, lambda: all_rows)
        full_stats, _ = trainer.learn_summary()
        full_advantage, full_returns = buffer.advantage.copy(), buffer.returns.copy()
        patch.setattr(trainer, refresh, lambda: expected)
        expected_stats, expected_n = trainer.learn_summary()
        expected_advantage, expected_returns = buffer.advantage.copy(), buffer.returns.copy()

    seen = []
    trainer.critic.rank_encoder.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    actual_stats, actual_n = trainer.learn_summary()
    assert actual_n == expected_n == 6
    np.testing.assert_array_equal(buffer.advantage, expected_advantage)
    np.testing.assert_array_equal(buffer.returns, expected_returns)
    assert actual_stats["explained_variance"] == expected_stats["explained_variance"]
    assert actual_stats["critic_calibration"] == expected_stats["critic_calibration"]
    assert torch.equal(torch.cat(seen), obs[::2])

    # The old all-row batch can select different FP32 kernels for its larger matrix.
    np.testing.assert_allclose(buffer.advantage, full_advantage, rtol=0, atol=1e-6)
    np.testing.assert_allclose(buffer.returns, full_returns, rtol=0, atol=1e-6)
    assert actual_stats["explained_variance"] == pytest.approx(full_stats["explained_variance"], abs=1e-6)
    for bucket, old in full_stats["critic_calibration"].items():
        assert actual_stats["critic_calibration"][bucket] == pytest.approx(old, abs=1e-6)

    result = getattr(trainer, refresh)(chunk=3)
    for actual, old in zip(result if vrpo else (result,), expected if vrpo else (expected,), strict=True):
        np.testing.assert_array_equal(actual[1::2], np.zeros(6, np.float32))
        np.testing.assert_allclose(actual[::2], old[::2], rtol=0, atol=1e-6)
    assert [len(chunk) for chunk in seen] == [6, 3, 3]


def test_round_plan_uses_preuploaded_tensors_without_upload(monkeypatch):
    actor, _ = fresh_player(config().policy_config(), 7)
    events = round_events(2)
    stream = build_stream(events)
    inputs = decision_inputs([stream], [(0, 0, 5), (0, 1, len(events))])
    plan = plan_rounds([(stream.rounds, stream.prefix)], inputs.match_index.numpy(),
                       inputs.prefix.numpy(), inputs.round_index.numpy(),
                       summary_tokens=actor.config.round_summary_tokens,
                       max_summary_rounds=actor.config.max_rounds)
    inputs.round_plan = plan
    actor_cached, _ = fresh_player(actor.config, 7)
    expected = decode_round_states(actor, actor.private_query(inputs), None, inputs)
    expected.square().sum().backward()
    plan.device_tensors = upload_arrays(round_plan_host_arrays(plan), "cpu", packed=True)

    def forbidden_upload(*args):
        pytest.fail("the round plan is already on the device")

    monkeypatch.setattr(history_round_summary, "upload_arrays", forbidden_upload)
    actual = decode_round_states(actor_cached, actor_cached.private_query(inputs), None, inputs)
    actual.square().sum().backward()
    assert torch.equal(actual, expected)
    assert_same_grads(actor, actor_cached)


@torch.no_grad()
def test_grid_uses_cached_projections(monkeypatch):
    actor, _ = fresh_player(config().policy_config(), 7)
    events = round_events(2)
    stream = build_stream(events)
    inputs = decision_inputs([stream], [(0, 1, len(events))])
    cache = make_caches(actor, "paged-decoder-kv", "cpu")
    meta, encoded = cache.encode([(0, 0)], [stream], decision_rounds=[1])
    inputs = replace(inputs, streams=meta, one_decision_per_stream=True)
    meta.grid_kv = None
    expected = actor.candidate_log_probs(inputs, encoded)
    meta.grid_kv = actor.grid.history_kv(encoded).chunk(2, -1)

    def forbidden_projection(*args):
        pytest.fail("the grid history is already projected")

    monkeypatch.setattr(actor.grid.history_kv, "forward", forbidden_projection)
    assert torch.equal(actor.candidate_log_probs(inputs, encoded), expected)
    actor.candidate_router_triton = True
    assert actor.grid.use_triton
    actor.candidate_router_triton = False
    assert not actor.grid.use_triton
    actor.grid.use_triton = True
    assert torch.equal(actor.candidate_log_probs(inputs, encoded), expected)


@pytest.mark.parametrize("chunk_limit", [0, 1])
def test_prefetch_orders_inputs_before_step_and_preserves_two_updates(
        tmp_path, monkeypatch, chunk_limit):
    # Keep a middle minibatch that both consumes and prepares inputs in the split case.
    cfg = config(num_envs=5 if chunk_limit else 3, microbatch_matches=chunk_limit, epochs=2,
                 aux_heads="next,belief,outcome,lead,rank_count,can_beat")
    ref = HistoryTrainer(cfg, tmp_path / "ref")
    fast = HistoryTrainer(replace(cfg, learner_prefetch=True), tmp_path / "fast")
    events = []
    prepare = fast._prepare_inputs
    reduce = fast.reduce_gradients
    loss = fast.minibatch_loss

    def pack(rows):
        events.append(("pack", tuple(rows)))
        return prepare(rows)

    def consume(rows, **kwargs):
        if kwargs.get("prepared") is not None:
            events.append(("consume", tuple(rows)))
        return loss(rows, **kwargs)

    def finish(real):
        events.append(("reduce", ()))
        return reduce(real)

    monkeypatch.setattr(fast, "_prepare_inputs", pack)
    monkeypatch.setattr(fast, "minibatch_loss", consume)
    monkeypatch.setattr(fast, "reduce_gradients", finish)
    for _ in range(2):
        events.clear()
        left, right = ref.update(), fast.update()
        assert right["minibatches"] >= cfg.epochs * (3 if chunk_limit else 2)
        for key in (*fast.STAT_KEYS, "minibatches", "microbatches", "update_samples"):
            assert left[key] == right[key], key
        assert sum(k == "pack" for k, _ in events) == right["microbatches"]
        hits = [i for i, (k, _) in enumerate(events) if k == "consume"]
        assert len(hits) == right["minibatches"] - cfg.epochs
        for i in hits:
            assert events[i - 2:i] == [("pack", events[i][1]), ("reduce", ())]
        assert torch.equal(ref.generator.get_state(), fast.generator.get_state())
        for key in ("actor", "critic", "actor_optimizer", "critic_optimizer"):
            torch.testing.assert_close(getattr(ref, key).state_dict(), getattr(fast, key).state_dict(),
                                       rtol=0, atol=0)
        assert_same_grads(ref.actor, fast.actor)
        assert_same_grads(ref.critic, fast.critic)


@pytest.mark.parametrize("prefetch,tribute", [(False, "heuristic"), (True, "learned")])
def test_play_targets_are_computed_once_per_update(tmp_path, monkeypatch, prefetch, tribute):
    cfg = config(num_envs=3, epochs=2, microbatch_matches=1, tribute_policy=tribute)
    assert not cfg.learner_reuse_labels
    ref = HistoryTrainer(cfg, tmp_path / "ref")
    fast = HistoryTrainer(replace(cfg, learner_reuse_labels=True, learner_prefetch=prefetch),
                          tmp_path / "fast")
    for _ in range(2):
        left = ref.update()
        observed = {}
        expected = []

        def watch(fn):
            seen = observed[fn.__name__] = []

            def labels(buffer, store, rows):
                if not expected:
                    phase = buffer.compact()["phase"]
                    expected.extend(sorted(i for i in buffer.samples
                                           if phase[i] not in EXCHANGE_PHASES))
                seen.extend(rows.tolist())
                return fn(buffer, store, rows)
            return labels

        with monkeypatch.context() as patch:
            for name in ("opponent_response_labels", "next_leader_labels"):
                patch.setattr(history_learner, name, watch(getattr(history_learner, name)))
            right = fast.update()
        assert fast._play_label_cache is None
        assert right["minibatches"] > cfg.epochs
        assert expected and len(observed) == 2
        assert all(sorted(seen) == expected for seen in observed.values())
        for key in (*fast.STAT_KEYS, "minibatches", "microbatches", "update_samples"):
            assert left[key] == right[key], key
        for key in ("actor", "critic", "actor_optimizer", "critic_optimizer"):
            torch.testing.assert_close(getattr(ref, key).state_dict(), getattr(fast, key).state_dict(),
                                       rtol=0, atol=0)
        assert torch.equal(ref.generator.get_state(), fast.generator.get_state())


def test_play_target_cache_dropped_after_label_failure(tmp_path, monkeypatch):
    trainer = HistoryTrainer(config(epochs=2, learner_reuse_labels=True), tmp_path)
    trainer.collect()

    def fail(*args):
        assert trainer._play_label_cache
        raise RuntimeError("label failed")
    monkeypatch.setattr(history_learner, "next_leader_labels", fail)
    with pytest.raises(RuntimeError, match="label failed"):
        trainer.learn()
    assert trainer._play_label_cache is None


def test_prefetch_ddp_padding_and_mismatched_rows(tmp_path, monkeypatch):
    trainer = HistoryTrainer(config(learner_prefetch=True), tmp_path)
    trainer.collect()
    trainer.learn_summary()
    rows = trainer.buffer.samples[:6]
    assert len(rows) == 6
    prepared = trainer._prepare_inputs(rows)
    with pytest.raises(RuntimeError, match="scheduled rows"):
        trainer.minibatch_loss(rows[::-1], prepared=prepared)
    batches = [(None, None), (rows, None), (None, None)]
    monkeypatch.setattr(trainer, "epoch_batches", lambda _: iter(batches))
    first, mid, last = trainer._batch_schedule(len(rows))
    assert first[0] is None and first[2] is rows
    assert mid[0] is rows and mid[2] is None
    assert last == (None, None, None)


def ddp_worker(rank: int, root: str, prefetch: bool) -> None:
    torch.set_num_threads(1)
    root = Path(root)
    dist.init_process_group("gloo", init_method=(root / "rendezvous").as_uri(),
                            rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        cfg = config(ddp_global_minibatch=True, microbatch_matches=1,
                     num_envs=4 if prefetch else 2, learner_prefetch=prefetch)
        path = root / "checkpoint.pt"
        for update in range(2):
            trainer = HistoryDDPTrainer(cfg, root / f"rank-{rank}-{update}", rank=rank,
                                        world_size=2, resume=path if update else None)
            reductions = []
            reduce_gradients = trainer.reduce_gradients

            def reduce(real):
                if real:
                    assert trainer.actor.teaching_head.rank.weight.grad is not None
                    assert trainer.critic.head.weight.grad is not None
                reductions.append(real)
                return reduce_gradients(real)

            trainer.reduce_gradients = reduce
            assert trainer.progress["updates"] == update
            line = trainer.update()
            trainer.check_synchronized()
            assert len(reductions) == line["minibatches"] > 0
            assert line["microbatches"] > 0 and line["teaching_loss"] > 0
            if update == 0 and rank == 0:
                trainer.save(path)
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("prefetch", [False, True])
def test_grid_staggered_backward_and_resume_on_two_cpu_ranks(tmp_path, prefetch):
    mp.spawn(ddp_worker, args=(str(tmp_path), prefetch), nprocs=2)
