"""Focused CPU contracts for the Borel 3 reference architecture."""
from dataclasses import asdict, replace
from pathlib import Path
import subprocess
import sys
from textwrap import dedent

import gd
import numpy as np
import pytest
import torch

from eval.borel3 import Borel3Policy, review
from eval.botzone.numpy_actor import validate_architecture
from eval.duplicate import generate_deals
from train import ckpt
from train.borel3.attention import Candidates, Layer
from train.borel3.auxiliary import (AllocationHead, ENDED, Future, FutureHead, Pair,
                                   RankCountHead, rank_count_targets)
from train.borel3.history import PublicCache
from train.borel3.inputs import pack_observation, sequence_windows
from train.borel3.model import Borel3Actor, Borel3Config
from train.borel3.play import Table, continuation, decision_inputs, make_engine
from train.borel3.ppo import Trainer, TrainConfig, load_actor
from train.borel3.rollout import collect
from train.common.inputs import StreamBatch
from train.history_inference import BatchedHistoryCache
from train.history_learner_graphs import LearnerGraphs
from train.history_model import load_history_checkpoint
from train.history_snapshot_batch import SnapshotHeads
from train.rollout_targets import hidden_counts

pytestmark = pytest.mark.usefixtures("single_thread")
SMALL = Borel3Config(width=32, head_dim=16, move_width=16)


def test_training_and_evaluation_do_not_import_legacy_trainers():
    script = dedent("""
        import random
        import sys

        sys.path[:0] = sys.argv[1:]

        import torch
        from eval.borel3 import Borel3Policy
        from train.borel3.model import Borel3Config
        from train.borel3.play import Table, make_engine
        from train.borel3.ppo import TrainConfig, Trainer

        torch.set_num_threads(1)
        trainer = Trainer(Borel3Config(width=32, head_dim=16, move_width=16), TrainConfig())
        engine = make_engine()
        table = Table.new(engine, 123)
        policy = Borel3Policy(trainer.actor, depth=1)
        policy.start_match()
        actions = table.pending(engine)
        choice = policy.select(engine, table.state, actions, random.Random(123))
        assert 0 <= choice < len(actions)
        legacy = {"train.history_model", "train.history_ppo", "train.history_rollout",
                  "train.history_snapshot_batch", "train.history_inference"}
        assert not legacy.intersection(sys.modules), sorted(legacy.intersection(sys.modules))
    """)
    root = Path(__file__).resolve().parents[1]
    engine_path = Path(gd.__file__).resolve().parents[1]
    done = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(engine_path), str(root)],
                          capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr


def position(seed=123):
    engine = make_engine()
    table = Table.new(engine, seed)
    return engine, table, decision_inputs(engine, [table], [table.pending(engine)], "cpu")


@torch.no_grad()
def test_full_model_real_move_list_and_lossless_layouts():
    _, _, inputs = position()
    # Distinct markers also exercise normally empty history and exchange fields.
    marker = torch.arange(1849).float()[None]
    marker[:, :108] = inputs.obs[:, :108].roll(1, -1)
    obs = torch.cat((inputs.obs, marker))
    for slots in (59, 64):
        assert torch.equal(pack_observation(obs, slots).observation(), obs)
    windows = sequence_windows()
    assert windows[12, 0] and windows[12, 9] and not windows[13:].any()
    assert len(inputs.cand) == 1814
    actor = Borel3Actor()
    assert actor.config.slots == 64
    outputs = actor.exits(inputs)
    counts = RankCountHead(actor.config)
    for k in (1, 2, 4):
        out = outputs[k]
        assert out.board.shape == (1, 64, 384)
        assert counts(out.board, inputs.obs).shape == (1, 4, 15, 9)
        assert out.features.shape == (len(inputs.cand), 128)
        torch.testing.assert_close(out.log_probs.exp().sum(), torch.tensor(1.))


def test_block_attention_does_not_retain_padded_move_copies():
    # Only one row has a long legal list. All saved tensors for this small
    # layer should fit in less than one batch of padded move keys and values.
    rows, longest, width = 8, 4096, 16
    counts = torch.tensor([2] * (rows - 1) + [longest])
    offsets = torch.nn.functional.pad(counts.cumsum(0), (1, 0))
    moves = torch.randn(int(offsets[-1]), 2 * width, requires_grad=True)
    layout = Candidates.layout(offsets, len(moves), block_size=512)
    layer = Layer(width, heads=2)
    board = torch.randn(rows, 64, width)
    history = torch.randn(rows, 3, width)
    visible = torch.ones(rows, 3, dtype=torch.bool)
    saved = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        saved[storage.data_ptr()] = storage.nbytes()
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = layer.private(board, history, visible, moves, layout, balance=True)
    assert sum(saved.values()) < rows * longest * moves.size(1) * moves.element_size()
    out.sum().backward()
    assert moves.grad is not None and torch.isfinite(moves.grad).all()


def test_ragged_chunking_gradients_and_order():
    engine = make_engine()
    tables = [Table.new(engine, 123) for _ in range(3)]
    # Unequal lengths include a singleton and a row empty in the last blocks.
    legal = [t.pending(engine)[:n] for t, n in zip(tables, (1, 8, 51))]
    inputs = decision_inputs(engine, tables, legal, "cpu")
    actor = Borel3Actor(replace(SMALL, slots=64, shared=False, feedback=True))
    dense = actor(inputs, 4)
    split = actor(inputs, 4, block_size=11)
    torch.testing.assert_close(split.log_probs, dense.log_probs)
    assert split.log_probs[0] == 0
    head = AllocationHead(actor.config)
    assert head(dense.board, inputs.obs)[0].shape == (3, 54, 9)
    grads = [torch.autograd.grad(out.log_probs[2::4].sum(), tuple(actor.parameters()),
                                 allow_unused=True) for out in (dense, split)]
    for left, right in zip(*grads):
        torch.testing.assert_close(left, right, rtol=1e-4, atol=2e-5)
    order = torch.cat([torch.arange(0, 1), torch.arange(8, 0, -1), torch.arange(59, 8, -1)])
    permuted = actor(replace(inputs, cand=inputs.cand[order]), 4)
    torch.testing.assert_close(permuted.logits, dense.logits[order])


@pytest.mark.parametrize("feedback", [False, True])
@torch.no_grad()
def test_private_redeal_public_prefix_cache_rotation_and_summaries(feedback):
    engine, table, _ = position(25)
    actor = Borel3Actor(replace(SMALL, feedback=feedback))
    cache = PublicCache()
    # A short public prefix, then additional real decisions.
    for _ in range(5):
        table.play(engine, engine.legal_actions(table.state)[0])
    inputs = decision_inputs(engine, [table], [engine.legal_actions(table.state)], "cpu")
    current = actor(inputs, caches=[cache])
    other = Table(table.state.determinize_uniform(table.state.to_move, 834), table.stream)
    redeal = decision_inputs(engine, [other], [engine.legal_actions(other.state)], "cpu")
    assert torch.equal(actor(redeal, caches=[cache]).logits, current.logits)
    saved = [x.clone() for x in next(iter(cache.entries.values())).layers]
    changed = inputs.obs.clone()
    changed[:, :108] = changed[:, :108].reshape(1, 2, 54).roll(1, -1).flatten(1)
    actor(replace(inputs, obs=changed), caches=[cache])
    assert all(torch.equal(a, b) for a, b in zip(saved, next(iter(cache.entries.values())).layers))
    for _ in range(6):
        table.play(engine, engine.legal_actions(table.state)[0])
    stream = StreamBatch.from_streams([table.stream], "cpu")
    assert torch.equal(actor(replace(inputs, streams=stream)).logits, current.logits)
    later = replace(inputs, streams=stream, prefix=stream.lengths)
    torch.testing.assert_close(actor(later, caches=[cache]).logits, actor(later).logits)
    rotated = stream.tokens.clone()
    rotated[:, :, :4] = rotated[:, :, :4].roll(1, -1)
    torch.testing.assert_close(actor(replace(later, streams=replace(stream, tokens=rotated),
                                             seat=(later.seat + 1) % 4)).logits, actor(later).logits)
    boundary = replace(later, round_index=later.round_index + 1)
    summary = actor(boundary, caches=[cache])
    torch.testing.assert_close(summary.logits, actor(boundary).logits)
    assert next(iter(cache.entries.values())).summary.shape == (4, SMALL.width)
    actor.history.summary_queries[:, 0].add_(0.2)
    torch.testing.assert_close(actor(boundary, caches=[cache]).logits, actor(boundary).logits)
    assert not torch.equal(summary.logits, actor(boundary).logits)


@pytest.mark.parametrize("slots", [64, 59])
def test_rank_count_labels_privacy_and_gradients(slots):
    engine, table, inputs = position()
    seat = int(inputs.seat[0])
    hidden = torch.as_tensor(hidden_counts(table.state, seat))[None]
    labels = rank_count_targets(inputs.obs, hidden)
    expected = torch.zeros(1, 4, 15, dtype=torch.long)
    for rel in range(4):
        for card in table.state.hand((seat + rel) % 4):
            rank = card // 4 if card < 52 else 13 + (card - 52)
            expected[0, rel, rank] += 1
    assert torch.equal(labels, expected)
    other = Table(table.state.determinize_uniform(seat, 834), table.stream)
    redeal = decision_inputs(engine, [other], [engine.legal_actions(other.state)], "cpu")
    changed = torch.as_tensor(hidden_counts(other.state, seat))[None]
    assert not torch.equal(labels, rank_count_targets(redeal.obs, changed))
    config = replace(SMALL, slots=slots)
    actor = Borel3Actor(config)
    head = RankCountHead(config)
    # Only the loss has access to the other three hands.
    out = actor(inputs)
    logits = head(out.board, inputs.obs)
    with torch.no_grad():
        alternate = actor(redeal)
        assert torch.equal(out.logits, alternate.logits)
        assert torch.equal(logits, head(alternate.board, redeal.obs))
    assert logits.gather(-1, labels[..., None]).isfinite().all()
    assert not logits[:, :, 13:, 3:].isfinite().any()
    loss = head.loss(out.board, inputs.obs, hidden.flatten(1))
    assert loss.shape == (1,) and torch.isfinite(loss).all()
    loss.sum().backward()
    assert head.out.weight.grad.abs().sum() > 0
    assert actor.board.card.weight.grad.abs().sum() > 0


def test_rank_count_duplicates_wild_jokers_and_public_constraints():
    obs = torch.zeros(1, 1849, dtype=torch.uint8)
    obs[0, 748] = 1  # level 2
    obs[0, :4] = obs[0, 54:58] = 1  # eight twos, including both wild hearts
    obs[0, 53] = obs[0, 107] = 1  # both big jokers
    obs[0, 108 + 48:108 + 51] = 1  # three unseen aces
    obs[0, 108 + 52] = 1  # one unseen small joker
    obs[0, 648 + 1] = obs[0, 676 + 3] = obs[0, 704] = 1
    hidden = torch.zeros(1, 3, 54, dtype=torch.uint8)
    hidden[0, 0, 48] = hidden[0, 1, 49:51] = hidden[0, 1, 52] = 1
    labels = rank_count_targets(obs, hidden)
    assert labels[0, :, [0, 12, 13, 14]].tolist() == [
        [8, 0, 0, 2], [0, 1, 0, 0], [0, 2, 1, 0], [0, 0, 0, 0]]
    head = RankCountHead(SMALL)
    board = torch.zeros(1, 64, SMALL.width)
    allowed = head(board, obs).isfinite()[0]
    assert allowed[0, 0].all()
    assert allowed[2, 12].nonzero().flatten().tolist() == [2, 3]
    assert not allowed[3, :, 1:].any()
    obs[0, 1687 + 48] = 1  # the next seat's last card is publicly known
    scores = head(board, obs)
    assert scores[0, 2, 12].isfinite().nonzero().flatten().tolist() == [2]
    assert scores[0, 2, 13].isfinite().nonzero().flatten().tolist() == [1]
    assert torch.isfinite(head.loss(board, obs, hidden)).all()


def test_rank_count_disabled_and_early_59_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="coefficient"):
        TrainConfig(rank_count_coef=-0.01)
    model = replace(SMALL, slots=59)
    trainer = Trainer(model, TrainConfig(rank_count_coef=0.0))
    assert "rank_count" not in trainer.aux
    path = tmp_path / "disabled.pt"
    trainer.save(path)
    early = ckpt.load_checkpoint(path)
    del early["config"]["rank_count_coef"]
    del early["config"]["plan_branches"]
    legacy = tmp_path / "legacy.pt"
    ckpt.save_checkpoint(legacy, early)
    restored = Trainer.resume(legacy)
    assert restored.config == trainer.config and "rank_count" not in restored.aux
    early["run_identity"]["source"]["source_sha256"] = "different-source"
    ckpt.save_checkpoint(legacy, early)
    before = torch.get_rng_state()
    assert load_actor(legacy).config == model
    assert torch.equal(torch.get_rng_state(), before)
    with pytest.raises(ValueError, match="source mismatch"):
        Trainer.resume(legacy)


def test_training_checkpoint_rejects_partial_tables_and_stale_history(tmp_path):
    trainer = Trainer(SMALL, TrainConfig(tables=2))
    path = tmp_path / "start.pt"
    trainer.save(path)
    t = trainer.tables[1]
    t.play(trainer.engine, t.pending(trainer.engine)[0])
    assert t.stream.prefix == 1
    branch = t.record()
    assert Table.restore(branch).state.hash() == t.state.hash()
    with pytest.raises(ValueError, match="fresh deal"):
        trainer.save(path)
    # A refused save leaves the last good checkpoint intact.
    original = ckpt.load_checkpoint(path)
    first = original["tables"][1]
    assert Table.restore(first).state.at_deal_start
    for record, reason in ((branch, "fresh deal"),
                           (dict(first, events=branch["events"]), "public round history")):
        original["tables"][1] = record
        bad = tmp_path / "partial.pt"
        ckpt.save_checkpoint(bad, original)
        before = torch.get_rng_state()
        with pytest.raises(ValueError, match=reason):
            Trainer.resume(bad)
        assert torch.equal(before, torch.get_rng_state())


def test_planning_preserves_common_initialization():
    cfg = TrainConfig(seed=17, branch_points=0)
    plain = Trainer(SMALL, cfg).aux.state_dict()
    rng = torch.get_rng_state()
    planned = Trainer(SMALL, replace(cfg, plan_branches=True)).aux.state_dict()
    assert "future.first.weight" in planned
    for name, tensor in plain.items():
        assert torch.equal(planned[name], tensor), name
    assert torch.equal(torch.get_rng_state(), rng)


def test_public_bounds_and_missing_branch_targets():
    _, _, inputs = position()
    obs = inputs.obs.clone()
    face = int(obs[0, 162:216].argmax())
    obs[0, 1687 + face] = 1  # at least one copy in the next hand
    head = AllocationHead(SMALL)
    logits, active = head(torch.zeros(1, SMALL.slots, SMALL.width), obs)
    assert active[0, face]
    assert torch.where(logits[0, face].isfinite())[0].tolist() == [3, 6, 7]
    future = FutureHead(SMALL)
    z = torch.randn(1, 2, 16)
    stopped = Future((ENDED,) * 3, (), 2.)
    partial = Future((1,), ((7, 3, 2, 0),), None)
    future.loss(z, [Pair((0, 1), .2, (stopped, partial), False)]).sum().backward()
    assert not future.value.weight.grad.any()
    assert not future.count.weight.grad[4 * 28:].any()
    assert future.lead.weight.grad.abs().sum() > 0


def test_first_and_margin_masks():
    head = FutureHead(SMALL, plan_branches=True)
    z = torch.randn(3, 2, SMALL.move_width, requires_grad=True)
    a = Future((ENDED,) * 3, (), 2., first=2)
    b = replace(a, gain=-1., first=3)
    pair = Pair((0, 1), None, (a, b), False)
    unknown = replace(pair, futures=(replace(a, first=None), replace(b, first=None)))
    loss = head.loss(z, [pair, replace(pair, to_end=True), unknown])
    # The same early settlement teaches a margin only when chosen in advance.
    grad = torch.autograd.grad(loss[0], (head.first.weight, head.value.weight, z), retain_graph=True)
    assert grad[0].abs().sum() > 0 and not grad[1].any() and grad[2][0].abs().sum() > 0
    assert torch.autograd.grad(loss[1], head.value.weight, retain_graph=True)[0].abs().sum() > 0
    assert not torch.autograd.grad(loss[2], head.first.weight)[0].any()


def endgame():
    engine = make_engine()
    table = Table.new(engine, 101)
    rng = np.random.default_rng(70)
    while legal := table.pending(engine):
        if sum(len(table.state.hand(i)) for i in range(4)) <= 40:
            return engine, table, rng
        table.play(engine, legal[int(rng.integers(len(legal)))])
    raise AssertionError("expected an endgame decision")


def test_review_only_compares_valid_play_decisions():
    _, table, _ = endgame()
    actor = Borel3Actor(replace(SMALL, shared=False))
    with torch.no_grad():
        actor.readout.score.weight.zero_()  # guaranteed agreement
    result = review(table, actor)
    assert result["shallow"] == result["deep"] == result["difference"] == 0
    with pytest.raises(ValueError, match="deep must exceed shallow"):
        review(table, actor, shallow=4, deep=1)
    with pytest.raises(ValueError, match="continuation depth"):
        review(table, actor, continuation_depth=0)
    # A failed deep exit must not look like agreement on the first legal play.
    with torch.no_grad():
        actor.reason[-1].out.weight.fill_(torch.nan)
    with pytest.raises(FloatingPointError, match="non-finite"):
        review(table, actor)


def test_double_exchange_record_and_review():
    engine = make_engine()
    table = Table.new(engine, 17)
    deal = generate_deals(1, seed=17)[0]
    deal.prev_order = [0, 2, 1, 3]
    engine.set_deal(table.state, deal)
    assert table.state.at_deal_start
    actor = Borel3Actor(SMALL)
    for phase in (gd.Phase.Tribute, gd.Phase.BackTribute):
        assert table.state.phase == phase
        with pytest.raises(ValueError, match="play phase"):
            review(table, actor)
        table.play(engine, engine.legal_actions(table.state)[0])
        assert not gd.MatchState.deserialize(table.state.serialize()).at_deal_start
        with pytest.raises(ValueError, match="exchange"):
            table.record()
        table.play(engine, engine.legal_actions(table.state)[0])
        table = Table.restore(table.record())
        assert not table.state.at_deal_start
    assert table.state.phase == gd.Phase.Play and table.stream.prefix == 4


def test_extend_only_unresolved_endgames_to_first():
    engine, table, rng = endgame()
    torch.manual_seed(1)
    actor = Borel3Actor(replace(SMALL, feedback=True))
    root = table.record()
    assert table.state.to_move == 1 and table.state.order[0] == -1
    short = continuation(engine, actor, root, 0, depth=1, to_end=False)
    planned = continuation(engine, actor, root, 0, depth=1, to_end=False, plan_branches=True)
    full = continuation(engine, actor, root, 0, depth=1, to_end=True, plan_branches=True)
    assert all(min(sizes) > 0 for sizes in short.counts) and len(short.counts) == 3
    assert planned == replace(short, first=3) == replace(full, gain=None)
    assert full.gain < 0 and table.state.serialize() == root["state"]
    opening = Table.new(engine, 101).record()
    assert continuation(engine, actor, opening, 0, depth=1, to_end=False, plan_branches=True).first is None
    while table.state.order[0] < 0:
        legal = table.pending(engine)
        table.play(engine, legal[int(rng.integers(len(legal)))])
    assert table.pending(engine)
    assert continuation(engine, actor, table.record(), 0, depth=1, to_end=True, plan_branches=True).first is None


def test_branches_reuse_only_completed_public_rounds(monkeypatch):
    engine, table, rng = endgame()
    while legal := table.pending(engine):
        table.play(engine, legal[int(rng.integers(len(legal)))])
    engine.end_round(table.state)
    engine.begin_round(table.state)
    while legal := table.pending(engine):
        if sum(len(table.state.hand(i)) for i in range(4)) <= 40:
            break
        table.play(engine, legal[int(rng.integers(len(legal)))])
    assert legal
    torch.manual_seed(1)
    actor = Borel3Actor(replace(SMALL, feedback=True))
    root = table.record()

    def run():
        copy = Table.restore(root)
        result = collect(engine, actor, [copy], version=0, depth=0, fast=True,
                         sampler=torch.Generator().manual_seed(11), rng=np.random.default_rng(2),
                         branch_rng=np.random.default_rng(3), branch_points=2,
                         branch_depth=1, finish_share=0., plan_branches=True)
        assert not copy.cache.entries
        return result.pairs

    seen = {}
    keep = PublicCache.keep_summaries

    def check(cache):
        keep(cache)
        for key, entry in cache.entries.items():
            assert key[1] == 0 and entry.summary is not None and not entry.layers
            assert seen.setdefault(key, entry) is entry

    monkeypatch.setattr(PublicCache, "keep_summaries", check)
    cached = run()
    assert len(cached) == 2 and seen
    monkeypatch.setattr(PublicCache, "keep_summaries", lambda cache: cache.entries.clear())
    assert list(cached.items()) == list(run().items())


def test_priority_limits_probes_and_keeps_ordinary_fallback(monkeypatch):
    from train.borel3 import rollout

    with pytest.raises(ValueError, match="requires --plan-branches"):
        TrainConfig(prioritize_close=True)
    assert not TrainConfig(plan_branches=True).prioritize_close

    def draw(n, limit, quota, gaps, hits):
        probes = []

        def compare(engine, actor, table, shallow, deep, **kwargs):
            assert (shallow, deep) == (1, 4)
            i = table.stream.match_id
            probes.append(i)
            return [], 0, int(i in hits)

        monkeypatch.setattr(rollout, "depth_choices", compare)
        # Fix each gap by its position in the shuffled list. Stable ordering
        # on exact ties should keep the random order, not favor an early turn.
        order = list(range(n))
        np.random.default_rng(32).shuffle(order)
        engine = make_engine()
        roots = []
        for i in range(n):
            pos = order.index(i)
            event = Table.new(engine, i + 1, match=pos).record()
            scores = np.array([-100, pos, pos - gaps[pos]], np.float32)
            roots.append(rollout.Root(pos, 0, event, scores, None))
        out = rollout._prefer_disagreements(engine, None, roots, limit, quota,
                                            np.random.default_rng(32), prioritize_close=True)
        return probes, [(r.row, r.disagreement) for r in out]

    # The smallest gap is in the uniform slot. It cannot be screened.
    gaps = [0, 7, 6, 5, 4, 2, 1, 1, 3]
    probes, chosen = draw(9, 2, 1, gaps, {0, 4})
    assert probes == [6, 7, 5, 8]
    assert chosen == [(0, None), (1, None)]
    probes, chosen = draw(9, 2, 1, gaps, {7, 8})
    assert probes == [6, 7]
    assert chosen == [(0, None), (7, (0, 1))]
    # One hit and one fallback, with no duplicate and no replacement of
    # the uniform slots even when the pool barely covers the quota.
    probes, chosen = draw(5, 4, 2, gaps, {2})
    assert probes == [4, 3, 2]
    assert chosen == [(0, None), (1, None), (2, (0, 1)), (3, None)]
    probes, chosen = draw(1, 4, 2, gaps, set())
    assert probes == [0] and chosen == [(0, None)]


@pytest.mark.parametrize("priority", [False, True])
@pytest.mark.parametrize("batched", [False, True])
def test_disagreement_quota_fallback_and_main_trajectory(monkeypatch, batched, priority):
    engine, table, _ = endgame()
    torch.manual_seed(1)
    actor = Borel3Actor(replace(SMALL, feedback=True))
    original = actor.exits
    probes = []

    def exits(inputs, depths, **kwargs):
        out = original(inputs, depths, **kwargs)
        if depths == (1, 4):
            probes.append(True)
            out[1].logits.zero_()[0] = 1
            out[4].logits.zero_()[int(disagree)] = 1
        return out

    def run(points):
        sampler = torch.Generator().manual_seed(11)
        copy = Table.restore(table.record())
        result = collect(engine, actor, [copy], version=0, depth=0, sampler=sampler,
                         fast=batched, batch_branches=batched, rng=np.random.default_rng(2),
                         prioritize_close=priority,
                         branch_rng=np.random.default_rng(3), branch_points=points,
                         branch_depth=1, finish_share=0., plan_branches=True)
        return result, sampler.get_state(), copy

    baseline, draws, record = run(0)
    monkeypatch.setattr(actor, "exits", exits)
    for disagree in (False, True):
        probes.clear()
        result, after, final = run(2)
        assert len(probes) == (1 if disagree else 4)
        assert len(result.pairs) == 2
        fixed = [p.actions for p in result.pairs.values() if p.probability is None]
        assert fixed == ([(0, 1)] if disagree else [])
        assert torch.equal(after, draws) and result.depths == baseline.depths
        # Raw engine structs include padding. Compare the game state and rewards.
        assert final.state.hash() == record.state.hash()
        assert [t.reward for t in result.buffer.trajectories] == [
            t.reward for t in baseline.buffer.trajectories]
        for left, right in zip(final.stream.arrays(), record.stream.arrays(), strict=True):
            np.testing.assert_array_equal(left, right)
        for key in ("chosen", "logp", "prefix"):
            np.testing.assert_array_equal(result.buffer.compact()[key], baseline.buffer.compact()[key])


@pytest.mark.parametrize("slots,planning,priority", [
    (64, False, False), (59, False, False), (64, True, False), (64, True, True)])
def test_self_play_update_and_resume(tmp_path, slots, planning, priority):
    model = replace(SMALL, slots=slots, feedback=planning)
    trainer = Trainer(model, TrainConfig(seed=17, depth=0, epochs=1, finish_share=1.,
                                         plan_branches=planning, prioritize_close=priority))
    initial = trainer.aux["rank_count"].out.weight.detach().clone()
    metrics = trainer.update()
    assert metrics["replay_error"] < 1e-5
    assert metrics["pairs"] == 1 and all(metrics["depths"].values())
    assert metrics["future"] > 0 and metrics["allocation"] > 0
    assert metrics["rank_count"] > 0
    assert not torch.equal(initial, trainer.aux["rank_count"].out.weight)
    assert trainer.aux["future"].value.weight.grad is not None
    assert trainer.actor.move[0].weight.grad.abs().sum() > 0
    path = tmp_path / "borel3.pt"
    trainer.save(path)
    with pytest.raises(ValueError, match="not a history_ppo"):
        load_history_checkpoint(path)
    for call in (lambda: validate_architecture(asdict(model)),
                 lambda: BatchedHistoryCache(trainer.actor),
                 lambda: SnapshotHeads().slot(1, trainer.actor),
                 lambda: LearnerGraphs(trainer.actor, 1)):
        with pytest.raises(ValueError, match="Borel 3"):
            call()
    other = Trainer.resume(path)
    assert other.actor.config == model
    assert other.config.prioritize_close is priority
    assert other.config == trainer.config
    assert (other.aux["future"].first is not None) == planning
    if planning:
        assert metrics["margin_pairs"] == metrics["pairs"]
        assert 0 <= metrics["first_pairs"] <= metrics["pairs"]
        assert 0 <= metrics["disagreement_pairs"] <= metrics["pairs"]
    assert torch.equal(other.aux["rank_count"].out.weight, trainer.aux["rank_count"].out.weight)
    assert other.version == 1 and other.lineage == trainer.lineage
    assert other.tables[0].state.round_index == 1
    assert torch.equal(trainer.sampler.get_state(), other.sampler.get_state())
    assert other.optimizer.state_dict()["state"]
    engine = trainer.engine
    tables = [trainer.tables[0], other.tables[0]]
    legal = [t.pending(engine) for t in tables]
    inputs = decision_inputs(engine, tables, legal, "cpu")
    with torch.no_grad():
        out = other.actor(inputs)
        first, second = out.log_probs.chunk(2)
        assert torch.equal(first, second)
        actor = load_actor(path)
        assert actor.config == model
        torch.testing.assert_close(actor(inputs).log_probs, trainer.actor(inputs).log_probs)
        policy = Borel3Policy(actor, 1)
        policy.start_match()
        policy.stream.extend_tokens(*tables[0].stream.arrays())
        assert policy.select(engine, tables[0].state, legal[0], None) == int(out.logits.chunk(2)[0].argmax())

    assert trainer.update() == other.update()
    for key in ("actor", "critic", "aux", "optimizer"):
        torch.testing.assert_close(getattr(trainer, key).state_dict(),
                                   getattr(other, key).state_dict(), rtol=0, atol=0)
    assert torch.equal(trainer.sampler.get_state(), other.sampler.get_state())
    for a, b in zip(trainer.tables, other.tables, strict=True):
        assert a.state.serialize() == b.state.serialize()
        assert a.stream.match_id == b.stream.match_id
        for left, right in zip(a.stream.arrays(), b.stream.arrays(), strict=True):
            np.testing.assert_array_equal(left, right)
