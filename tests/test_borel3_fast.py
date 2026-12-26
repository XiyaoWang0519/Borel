"""Same decisions, causal prefixes and full loss gradients under batching."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from bench.state_fingerprint import fingerprint
from train.borel3.batched import LearnerHistory, RoundView
from train.borel3.attention import Candidates
from train.borel3.critic_replay import CriticReplay
from train.borel3.model import Borel3Actor, Borel3Config
from train.borel3.play import Table, make_engine, play_rows
from train.borel3.rollout import _batched_play
from train.borel3.ppo import Trainer, TrainConfig
from train.common.inputs import StreamBatch

pytestmark = pytest.mark.usefixtures("single_thread")
SMALL = Borel3Config(width=32, head_dim=16, move_width=16)


def test_shared_prefixes_and_summary_gradients():
    engine = make_engine()
    t = Table.new(engine, 123)
    for _ in range(9):
        t.play(engine, engine.legal_actions(t.state)[0])
    stream = t.stream
    n = stream.prefix
    # Pair one finished round with two different prefixes in the next one.
    tokens, rnd, phase = stream.arrays()
    stream.extend_tokens(tokens, rnd + 1, phase)
    actor = Borel3Actor(SMALL)
    encoder = actor.history
    views = [RoundView.current(stream, s, 1, n * 2) for s in (1, 3)]
    observers = np.array([0, 1, 0])
    prefixes = np.array([n, n+3, n*2])
    # A longer match in the next group must never borrow this group's observer.
    shared = LearnerHistory(encoder, views, np.r_[observers, -1], np.r_[prefixes, 9*n])
    with pytest.raises(ValueError, match="outside"):
        shared.read(np.array([3]))
    expected, mask = encoder(StreamBatch.from_streams([stream], "cpu"),
                             torch.zeros(3, dtype=torch.long), torch.tensor(prefixes),
                             torch.tensor([1, 3, 1]), torch.ones(3, dtype=torch.long))
    targets = [torch.randn_like(x) for x in expected]
    sum((x[mask]*w[mask]).sum() for x, w in zip(expected, targets)).backward()
    grads = {n: p.grad.clone() for n, p in encoder.named_parameters()}
    encoder.zero_grad(set_to_none=True)
    for rows in (np.array([2, 1]), np.array([0])):
        layers, visible = shared.read(rows)
        assert torch.equal(visible, mask[rows, :visible.size(1)])
        loss = 0
        for x, y, w in zip(layers, expected, targets):
            torch.testing.assert_close(x[visible], y[rows][mask[rows]], rtol=1e-4, atol=1e-5)
            loss = loss + (x[visible]*w[rows][mask[rows]]).sum()
        loss.backward()
    shared.backward()
    for name, p in encoder.named_parameters():
        torch.testing.assert_close(p.grad, grads[name], rtol=2e-4, atol=5e-5)
    assert encoder.summary_queries.grad.abs().sum() > 0


@pytest.mark.parametrize("fast_learner,planning", [(False, False), (True, False), (True, True)])
def test_mixed_rollout_and_backward(tmp_path, fast_learner, planning):
    config = TrainConfig(seed=17, tables=2, depth=0, epochs=1, batch_rows=32,
                         plan_branches=planning, branch_points=2 if planning else 1,
                         finish_share=1. if planning else .1)
    model = replace(SMALL, feedback=planning)
    base = Trainer(model, config)
    fast = Trainer(model, replace(config, fast=True, fast_learner=fast_learner, early_exit=fast_learner))
    left, right = base.collect(), fast.collect()
    assert left.depths == right.depths and set(right.depths) == {1, 2, 4}
    assert torch.equal(base.sampler.get_state(), fast.sampler.get_state())
    assert list(left.pairs) == list(right.pairs)
    for i, pair in left.pairs.items():
        assert right.pairs[i].actions == pair.actions
        assert right.pairs[i].futures == pair.futures
    a, b = left.buffer.compact(), right.buffer.compact()
    for key in ("chosen", "cand", "cand_count", "prefix", "seat", "hidden", "obs"):
        np.testing.assert_array_equal(a[key], b[key])
    np.testing.assert_allclose(a["logp"], b["logp"], atol=1e-5)
    base._advantages(left, 0)
    metrics, other = {}, {}
    base._backward(left, 0, metrics)
    fast._backward(left, 0, other)
    assert other == pytest.approx(metrics, abs=1e-5)
    if planning:
        assert fast.actor.feedback.weight.grad.abs().sum() > 0
        assert fast.aux["future"].first.weight.grad.abs().sum() > 0
    for p, q in zip(base.policy, fast.policy, strict=True):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-4)
    for p, q in zip(base.critic.parameters(), fast.critic.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-4)
    # The next deal is the checkpoint boundary. Exercise actual update/resume.
    for table in fast.tables:
        fast.engine.begin_round(table.state)
    assert fast.update()["replay_error"] < 1e-5
    fast.save(tmp_path / "fast.pt")
    restored = Trainer.resume(tmp_path / "fast.pt")
    assert restored.config == fast.config and restored.version == fast.version
    assert fast.update() == restored.update()
    for name in ("actor", "critic", "aux", "optimizer"):
        assert fingerprint(getattr(fast, name).state_dict()) == fingerprint(getattr(restored, name).state_dict())
    assert torch.equal(fast.sampler.get_state(), restored.sampler.get_state())
    assert fingerprint([t.record() for t in fast.tables]) == fingerprint([t.record() for t in restored.tables])


@pytest.mark.parametrize("depths", [[4, 1, 1, 2], [2, 4, 4], [4, 1], [2, 2]])
@torch.no_grad()
def test_early_exit_only_runs_remaining_rows(depths):
    engine = make_engine()
    tables = [Table.new(engine, 123+i) for i in range(len(depths))]
    legal = [t.pending(engine)[:n] for t, n in zip(tables, [3, 45, 8, 2])]
    actor = Borel3Actor(SMALL)
    args = (actor, play_rows(engine, tables, legal), tables, list(range(len(tables))),
            torch.empty(0, 0), depths)
    left, right = (torch.Generator().manual_seed(7) for _ in range(2))
    expected = _batched_play(*args, left)
    sizes = []
    hook = actor.reason[0].query.register_forward_pre_hook(lambda _, x: sizes.append(len(x[0])))
    actual = _batched_play(*args, right, early_exit=True)
    hook.remove()
    assert sizes == [sum(d >= k for d in depths) for k in range(1, max(depths) + 1)]
    assert torch.equal(left.get_state(), right.get_state())
    for a, b in zip(expected, actual):
        np.testing.assert_allclose(a, b, atol=1e-5)


def test_tf32_requires_cuda():
    with pytest.raises(ValueError, match="TF32"):
        Trainer(SMALL, TrainConfig(tf32=True), "cpu")


def test_fast_learner_requires_fast_collection():
    with pytest.raises(ValueError, match="requires --fast"):
        TrainConfig(fast_learner=True)


def test_projected_history_independent_reason_layers():
    t = Table.new(make_engine(), 123)
    model = Borel3Actor(replace(SMALL, shared=False, feedback=True, balance=False))
    views = [RoundView.current(t.stream, 1, 0, 0)]
    h = LearnerHistory(model.history, views, np.array([0]), np.array([0]),
                       reason=tuple(model.reason))
    kv, valid = h.read(np.array([0]))
    assert valid.all() and len(kv) == 12
    obs = torch.zeros(1, 1849)
    cand = torch.zeros(2, 154)
    rows = torch.zeros(2, dtype=torch.long)
    layout = Candidates.packed(torch.tensor([0, 2]), rows, 2)
    raw = LearnerHistory(model.history, views, np.array([0]), np.array([0]))
    original, _ = raw.read(np.array([0]))
    expected = model._score(obs, cand, rows, layout, original, valid, (4,))[4]
    actual = model._score(obs, cand, rows, layout, kv, valid, (4,), projected=True)[4]
    torch.testing.assert_close(actual.board, expected.board)
    torch.testing.assert_close(actual.logits, expected.logits)
    actual.logits.sum().backward()
    h.backward()
    assert all(layer.kv.weight.grad.abs().sum() > 0 for layer in model.reason)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph")
def test_critic_replay_reuses_live_weights_and_clears_grads():
    class Critic(torch.nn.Linear):
        def forward(self, obs, hidden):
            return super().forward(obs + hidden).flatten()

    critic = Critic(8, 1).cuda()
    obs, hidden = torch.randn(2, 7, 8, device="cuda")
    targets = torch.randn(7, device="cuda")
    graph = CriticReplay(critic, obs[:3], hidden[:3], targets[:3])
    for n in (7, 6):
        critic.zero_grad(set_to_none=True)
        expected = critic(obs[:n], hidden[:n])
        grad = torch.autograd.grad((expected - targets[:n]).square().mean(), tuple(critic.parameters()))
        graph.begin(n)
        for i in range(0, 6, 3):
            s = slice(i, i + 3)
            torch.testing.assert_close(graph.replay(obs[s], hidden[s]), expected[s])
            graph.replay(obs[s], hidden[s], targets[s])
        if n > 6:
            ((critic(obs[6:], hidden[6:]) - targets[6:]).square().sum() / n).backward()
        for p, g in zip(critic.parameters(), grad, strict=True):
            torch.testing.assert_close(p.grad, g, atol=1e-5, rtol=5e-4)
        with torch.no_grad():
            critic.weight.add_(0.25)


@pytest.mark.parametrize("device,bf16", [
    ("cpu", True),
    pytest.param("cuda", False, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")),
    pytest.param("cuda", True, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")),
])
def test_checkpointed_public_history_across_updates(monkeypatch, device, bf16):
    from torch.utils.checkpoint import set_checkpoint_debug_enabled
    from train.borel3 import batched
    from train.common import precision

    # Trigger the production checkpoint branch with one table instead of a long match.
    monkeypatch.setattr(batched, "_SUMMARY_TOKEN_BUDGET", 1)
    model = replace(SMALL, width=192, head_dim=64) if device == "cuda" else SMALL
    trainer = Trainer(model,
                      TrainConfig(tables=1, epochs=1, depth=4, fast=True, fast_learner=True,
                                  fast_masked_attention=True, amp_bf16=bf16), device)
    if device == "cuda":
        assert trainer.precision.fast_masked_attention and trainer.precision.amp_bf16 == bf16
    else:
        # Simulate CUDA dispatch policy on CPU, keeping native tensor operations.
        trainer.precision = replace(trainer.precision, fast_masked_attention=True)
    encode = batched.encode_rounds
    backward = LearnerHistory.backward
    replayed = []
    packed = []
    private = batched.Layer.private

    def check_dispatch(layer, *args, **kwargs):
        if kwargs.get("projected") and args[4].flat is not None:
            assert kwargs["dense"] is not None
            packed.append(True)
        return private(layer, *args, **kwargs)

    monkeypatch.setattr(batched.Layer, "private", check_dispatch)

    def observe(encoder, views, summarize):
        if summarize and torch.is_grad_enabled():
            assert precision.current() == trainer.precision
            replayed.append(views[0].end - views[0].start)
        return encode(encoder, views, summarize)

    def worker_backward(history):
        # A CUDA autograd worker can start with an empty ContextVar context.
        with precision.scope(precision.Precision()):
            backward(history)

    monkeypatch.setattr(batched, "encode_rounds", observe)
    monkeypatch.setattr(LearnerHistory, "backward", worker_backward)
    with set_checkpoint_debug_enabled(True):
        for _ in range(3):
            trainer.update()
    assert packed
    assert len(replayed) == 2 * (4 + 8) and len(set(replayed)) > 1
    assert torch.isfinite(trainer.actor.history.summary_queries.grad).all()
