"""eval.danlm.batched_arena: cached/batched inference against the scalar references.

The slab cache test needs only ``gd`` and torch. The DanLM tests run only where
DanLM's compiled package and checkpoint are present (the Python 3.12 venv with
``DANLM_ROOT``); they are skipped elsewhere.
"""
from __future__ import annotations
import importlib

import os
from pathlib import Path
import random
import sys

import pytest

torch = pytest.importorskip("torch")
import gd  # noqa: E402

from eval.danlm.batched_arena import SlabHistoryCache, Uploader  # noqa: E402
from eval.history_events import apply_and_observe  # noqa: E402
from train.history_inference import BatchedHistoryCache  # noqa: E402
from train.history_model import HistoryPolicyConfig, fresh_player  # noqa: E402
from train.public_history import PublicStream  # noqa: E402


def _play_streams(count: int, steps: int, seed: int) -> list[list]:
    """Public event lists of ``count`` random rounds (``steps`` events at most each)."""
    rng = random.Random(seed)
    engine = gd.Engine(gd.RuleConfig.house(), gd.ActionConfig())
    engine.auto_pass = False
    out = []
    for r in range(count):
        state = gd.MatchState()
        engine.new_match(state, seed + r)
        events = []
        while len(events) < steps and int(state.phase) in (int(gd.Phase.Play), int(gd.Phase.Tribute),
                                                         int(gd.Phase.BackTribute)):
            actions = engine.legal_actions(state)
            events.append(apply_and_observe(engine, state, actions[rng.randrange(len(actions))]))
        out.append(events)
    return out


@pytest.mark.parametrize("decoder", [False, True])
def test_slab_cache_matches_batched_history_cache(decoder):
    config = (HistoryPolicyConfig(width=32, layers=2, heads=4, private_decoder_layers=1,
                                  private_query_slots=2) if decoder
              else HistoryPolicyConfig(width=32, layers=2, heads=4))
    actor, _ = fresh_player(config, seed=3)
    actor.eval()
    rounds = _play_streams(5, 60, seed=11)
    streams = [PublicStream() for _ in rounds]
    reference = BatchedHistoryCache(actor)
    slab = SlabHistoryCache(actor, slots=len(rounds) + 2, upload=Uploader("cpu"), capacity=32)
    slots = [2, 0, 5, 1, 3]                      # slot ids need not follow stream order
    rng = random.Random(0)
    fed = [0] * len(rounds)
    for step in range(12):
        for i, events in enumerate(rounds):     # uneven growth, some streams idle
            for _ in range(rng.randrange(0, 9)):
                if fed[i] < len(events):
                    streams[i].append(events[fed[i]])
                    fed[i] += 1
        if step == 6:                            # a new match in one slot
            streams[1].reset(7)
            fed[1] = 0
        chosen = sorted(rng.sample(range(len(rounds)), 3))
        sub = [streams[i] for i in chosen]
        prefix = torch.tensor([s.prefix for s in sub])
        with torch.no_grad():
            meta_ref, memory_ref = reference.encode([(i, s.generation) for i, s in zip(chosen, sub)], sub)
            meta, memory = slab.encode([slots[i] for i in chosen], sub,
                                       torch.tensor([slots[i] for i in chosen]), prefix)
        assert memory.shape == memory_ref.shape
        for row, s in enumerate(sub):
            n = s.prefix + 1
            torch.testing.assert_close(memory[row, :n], memory_ref[row, :n], rtol=1e-5, atol=1e-5)
        assert torch.equal(meta.lengths, meta_ref.lengths)
        if decoder:
            for row, s in enumerate(sub):
                n = s.prefix + 1
                assert torch.equal(meta.pos_seat[row, :n], meta_ref.pos_seat[row, :n])
                assert torch.equal(meta.pos_round[row, :n], meta_ref.pos_round[row, :n])


# -- DanLM-dependent tests ------------------------------------------------------------

_root = os.environ.get("DANLM_ROOT", ".work/external/DanLM")
if os.path.isdir(_root) and _root not in sys.path:
    sys.path.insert(0, _root)


def _danlm_or_skip():
    pytest.importorskip("danzero.engine.game")
    from eval.danlm import arena

    if not (arena.danlm_root() / arena.DEFAULT_DANLM_CHECKPOINT).is_file():
        pytest.skip("DanLM checkpoint not present")
    return arena


def test_cached_danlm_forward_matches_original():
    arena = _danlm_or_skip()
    from eval.danlm.batched_arena import DanLMBatchedModel

    seats = arena.DanLMSeats()
    model = seats.agents[0]._model
    calls = []
    original = model.forward

    def record(*args, **kwargs):
        out = original(*args, **kwargs)
        calls.append((args, kwargs, out.detach().clone()))
        return out

    model.forward = record
    try:
        for deal in arena.generate_deals(2, 5, 0.5):
            arena.LockstepRound(deal, ("danlm",) * 4, None, seats, random.Random(0)).play()
    finally:
        del model.forward
    assert len(calls) > 50
    sequential = DanLMBatchedModel(model, "cpu", slots=4)
    batched = DanLMBatchedModel(model, "cpu", slots=len(calls))
    with torch.no_grad():
        for args, kwargs, ref in calls:            # one agent slot per seat, cache reused
            q, _ = sequential.forward([(int(kwargs["self_abs"][0]), *args, kwargs["self_abs"])])
            torch.testing.assert_close(q, ref[0], rtol=0, atol=1e-4)
            assert int(q.argmax()) == int(ref[0].argmax()) or \
                float(ref[0].max() - ref[0][int(q.argmax())]) < 1e-4
        q, sizes = batched.forward([(i, *a, k["self_abs"]) for i, (a, k, _) in enumerate(calls)])
        for part, (_, _, ref) in zip(q.split(sizes), calls):
            torch.testing.assert_close(part, ref[0], rtol=0, atol=1e-4)
    assert sequential.encoded_tokens < sequential.requested_tokens / 3


def test_batched_arena_matches_scalar_arena(tmp_path: Path):
    arena = _danlm_or_skip()
    from eval.danlm import batched_arena
    from train.history_model import checkpoint_payload, save_history_checkpoint

    config = HistoryPolicyConfig(width=32, layers=2, heads=4, response_mode="auxiliary")
    actor, critic = fresh_player(config, seed=1)
    path = tmp_path / "random.pt"
    save_history_checkpoint(path, checkpoint_payload(actor, critic, lineage="test", seed=1))
    deals, seed = 3, 2026111001
    scalar = arena.run_duplicate(str(path), deals, seed, arena.DEFAULT_DANLM_CHECKPOINT, 1, 0.5,
                                 bootstrap_samples=50)
    batched = batched_arena.run_duplicate(str(path), deals, seed, arena.DEFAULT_DANLM_CHECKPOINT,
                                          1, 0.5, device="cpu", slots=4, bootstrap_samples=50)
    assert batched["deal_set_sha256"] == scalar["deal_set_sha256"]
    assert batched["per_deal"] == scalar["per_deal"]
    assert batched["divergences"]["counts"] == scalar["divergences"]["counts"]
    for key in ("levels_per_round", "round_win_rate", "scored_deals", "checkpoint_name"):
        assert batched[key] == scalar[key]
    assert batched["evaluator"]["danlm_calls"] > 0 and batched["evaluator"]["ours_calls"] > 0


@pytest.mark.parametrize("module, args", [
    pytest.param('eval.danlm.batched_arena', ['duplicate', '--checkpoint', 'unused'], id="eval.danlm.batched_arena-args2"),
])
def test_eval_requires_output(module, args, capsys):
    with pytest.raises(SystemExit) as error:
        importlib.import_module(module).main(args)
    assert error.value.code == 2
    assert "--output" in capsys.readouterr().err
