"""Borel 2 component 3: the ``rank_count`` and ``can_beat`` auxiliary heads.

Acceptance of the brief (docs/reports/borel2-components-brief-2026-12-16.md,
section 6): can_beat labels equal the oracle's independent legality on random
hands, wild cards, four jokers, straight flushes and one-play finishes; both
heads run with microbatches, learner length groups, two processes and resume;
a batch without labels gives a zero loss that keeps the graph; ``extend_actor``
adds them on resume; the actor's probabilities never depend on the other
seats' hidden cards; with the heads off nothing changes.
"""
from __future__ import annotations

from dataclasses import asdict, fields, replace
import json
import os
import random
import socket
import time

import gd
import gd_reference as g
import numpy as np
import pytest
import torch

from train.history_aux import (CAN_BEAT_LOGITS, RANK_COUNT_LOGITS, RANK_COUNT_PER_SEAT,
                               can_beat_loss, can_beat_targets, rank_count_loss,
                               rank_count_targets, select_label_candidates)
from train.history_config import HistoryPPOConfig, config_dict
from train.history_model import (HistoryPolicyConfig, extend_actor, fresh_player,
                                 load_history_checkpoint)
from train.history_ppo import HistoryTrainer
from tests.helpers import small_trainer, torch_mode

HEADS = "rank_count,can_beat"


# ---- can_beat labels against the oracle ---------------------------------------------

def _oracle_label(hand: list[int], level: int, top: tuple) -> tuple[int, int]:
    cls = finish = 0
    for kind, _, cards in g.legal_actions(hand, level, top):
        if kind == g.PASS:
            continue
        cls = max(cls, 1 if kind in g.BOMB_CLASS else 2)
        finish |= len(cards) == len(hand)
    return cls, int(finish)


def _candidates(rng: random.Random, level: int, hand: list[int]):
    """(encoded row, oracle reading) of every play a seat holding ``hand`` could lead."""
    engine = gd.Engine()
    deck = [c for c in range(54) for _ in range(2)]
    for c in hand:
        deck.remove(c)
    rng.shuffle(deck)
    deal = gd.DealSpec()
    deal.hands = [sorted(hand)] + [sorted(deck[i * 27:(i + 1) * 27]) for i in range(3)]
    deal.level, deal.team_levels, deal.leader = level, [level, level], 0
    state = gd.MatchState()
    engine.set_deal(state, deal)
    return [(engine.encode_action(a, state, 0), a.as_tuple()[:2])
            for a in engine.legal_actions(state) if not a.is_pass]


def _counts(hand: list[int]) -> np.ndarray:
    out = np.zeros(54, np.uint8)
    for c in hand:
        out[c] += 1
    return out


def _check(items) -> list[tuple[int, int]]:
    """Binding labels of ``(encoded, hand, level, reading)`` items, each equal to the oracle's."""
    got = gd.can_beat_labels(np.stack([i[0] for i in items]),
                             np.stack([_counts(i[1]) for i in items]),
                             np.asarray([i[2] for i in items], np.int32))
    out = []
    for (enc, hand, level, top), label in zip(items, got):
        want = _oracle_label(hand, level, top)
        assert tuple(int(x) for x in label) == want, (top, [g.cstr(c) for c in hand], level)
        out.append(want)
    return out


def _full_hand(rng: random.Random) -> list[int]:
    deck = [c for c in range(54) for _ in range(2)]
    rng.shuffle(deck)
    return sorted(deck[:27])


def test_can_beat_labels_match_the_oracle_on_random_hands() -> None:
    rng = random.Random(11)
    items = []
    for _ in range(40):
        level = rng.randrange(13)
        cands = _candidates(rng, level, _full_hand(rng))
        by_type: dict[str, list] = {}
        for enc, top in cands:
            by_type.setdefault(top[0], []).append((enc, top))
        for members in by_type.values():        # every type the hand can lead
            for enc, top in rng.sample(members, min(2, len(members))):
                deck = [c for c in range(54) for _ in range(2)]
                rng.shuffle(deck)
                items.append((enc, sorted(deck[:rng.randint(1, 10)]), level, top))
    labels = _check(items)
    assert {label[0] for label in labels} == {0, 1, 2}
    assert any(label[1] for label in labels)


def test_can_beat_labels_cover_wilds_jokers_straight_flushes_and_finishing() -> None:
    rng = random.Random(5)
    level = 7                                     # nines; the wild card is the heart nine
    wild = level * 4 + 1
    cid = g.cid
    cands = dict((top, enc) for enc, top in _candidates(rng, level, [
        cid("S3"), cid("H3"), cid("C3"), cid("D3"),             # a 4-bomb of threes
        cid("S5"), cid("S6"), cid("S7"), cid("S8"), cid("ST"),  # spade 5-T with a wild
        wild, cid("C4"), cid("D4"), cid("SK"), cid("HK"), cid("CQ"),
        cid("SQ"), cid("HQ"), cid("DJ"), cid("CJ"), 52, 52, 53, 53,
        cid("DA"), cid("CA"), cid("S2"), cid("H2")]))
    pair_k = next(top for top in cands if top[0] == g.PAIR and top[1] == g.power(11, level))
    bomb4 = next(top for top in cands if top[0] == g.BOMB and top[1][0] == 4)
    joker_bomb = next(top for top in cands if top[0] == g.JOKER_BOMB)
    flush = next(top for top in cands if top[0] == g.STRAIGHT_FLUSH)
    single_q = next(top for top in cands if top[0] == g.SINGLE and top[1] == g.power(10, level))
    hands = {
        "wild_makes_a_pair": [wild, cid("SA")],                    # wild + ace: pair of aces
        "wild_alone": [wild],
        "four_jokers": [52, 52, 53, 53, cid("S2")],
        "four_jokers_only": [52, 52, 53, 53],
        "flush_with_wild": [cid("D5"), cid("D6"), cid("D7"), wild, cid("D9")],
        "natural_flush": [cid("H4"), cid("H5"), cid("H6"), cid("H7"), cid("H8")],
        "five_bomb": [cid("S6"), cid("H6"), cid("C6"), cid("D6"), wild],
        "pair_aces": [cid("SA"), cid("HA")],
        "nothing": [cid("S2"), cid("C4")],
    }
    items = [(cands[top], hand, level, top)
             for top in (pair_k, bomb4, joker_bomb, flush, single_q) for hand in hands.values()]
    labels = dict(zip([(t, name) for t in (pair_k, bomb4, joker_bomb, flush, single_q)
                       for name in hands], _check(items)))
    assert labels[(pair_k, "wild_makes_a_pair")] == (2, 1)       # one play empties the hand
    assert labels[(pair_k, "pair_aces")] == (2, 1)
    assert labels[(pair_k, "four_jokers_only")] == (2, 1)        # joker pair answers, joker bomb empties
    assert labels[(bomb4, "four_jokers_only")] == (1, 1)         # the joker bomb, all four
    assert labels[(bomb4, "flush_with_wild")] == (1, 1)          # straight flush > 4-bomb
    assert labels[(flush, "five_bomb")] == (0, 0)                # 5-bomb < straight flush
    assert labels[(joker_bomb, "four_jokers")] == (0, 0)         # nothing beats it
    assert labels[(single_q, "wild_alone")] == (2, 1)            # a lone wild is a level card
    assert labels[(single_q, "nothing")] == (0, 0)


def test_can_beat_labels_refuse_passes_and_mark_empty_hands() -> None:
    rng = random.Random(2)
    enc, top = _candidates(rng, 3, _full_hand(rng))[0]
    with pytest.raises(ValueError):
        gd.can_beat_labels(np.zeros((1, gd.ACT_DIM), np.float32), np.zeros((1, 54), np.uint8),
                           np.zeros(1, np.int32))
    hidden = np.zeros((1, 3, 54), np.uint8)
    hidden[0, 1, 53] = 2
    labels = can_beat_targets(enc[None], hidden, np.asarray([3]))
    assert labels.shape == (1, 3, 2)
    assert (labels[0, 0] == -1).all() and (labels[0, 2] == -1).all()
    assert tuple(labels[0, 1]) == _oracle_label([53, 53], 3, top)


# ---- rank_count on hand-made data ----------------------------------------------------

def _hidden(*hands: list[int]) -> torch.Tensor:
    return torch.as_tensor(np.stack([_counts(h) for h in hands]))[None]


def test_rank_count_targets_and_public_bounds() -> None:
    cid = g.cid
    level = 3                                            # fives; the wild card is the heart five
    hidden = _hidden([cid("S5"), cid("H5"), 53], [cid("H5"), cid("SA")], [])
    t = rank_count_targets(hidden, torch.tensor([level]))
    target = t["target"][0]
    assert target.shape == (3, 16)
    assert target[0, 3] == 2 and target[0, 15] == 1 and target[0, 14] == 1   # fives, wild, RJ
    assert target[1, 3] == 1 and target[1, 15] == 1 and target[1, 12] == 1
    assert t["size"].tolist() == [[3, 2, 0]] and t["valid"].tolist() == [[True, True, False]]
    # Three fives unseen between hands of 3 and 2 cards (5 in all).
    assert t["total"][0, 0, 3] == 3 and t["high"][0, 0, 3] == 3 and t["high"][0, 1, 3] == 2
    assert t["low"][0, 0, 3] == 1 and t["low"][0, 1, 3] == 0      # 3 + 3 - 5 must be there


def test_rank_count_loss_masks_baseline_and_empty_seats() -> None:
    cid = g.cid
    hidden = _hidden([cid("S5"), cid("H5"), 53], [cid("H5"), cid("SA")], [])
    level = torch.tensor([3])
    target = rank_count_targets(hidden, level)["target"][0]
    perfect = torch.full((1, RANK_COUNT_LOGITS), -20.0)
    for seat in range(3):
        base = seat * RANK_COUNT_PER_SEAT
        for k in range(16):
            offset = base + (k * 9 if k < 13 else 13 * 9 + (k - 13) * 3)
            perfect[0, offset + int(target[seat, k])] = 20.0
    stats = rank_count_loss(perfect, hidden, level)
    assert stats["rank_count_loss"] < 1e-6 and stats["rank_count_accuracy"] == 1.0
    # Uniform logits: the loss is the mean log of the allowed class counts.
    t = rank_count_targets(hidden, level)
    allowed = (t["high"] - t["low"] + 1)[0, :2].double()
    uniform = rank_count_loss(torch.zeros(1, RANK_COUNT_LOGITS), hidden, level)
    assert float(uniform["rank_count_loss"]) == pytest.approx(float(allowed.log().mean()), rel=1e-5)
    # Hypergeometric baseline of one count by hand: 3 fives unseen in 5 cards, the 3-card
    # hand holds 2: C(3,2) C(2,1) / C(5,3) = 6 / 10.
    from math import comb, log
    assert comb(3, 2) * comb(2, 1) / comb(5, 3) == pytest.approx(0.6)
    k, total, size = target[:2], t["total"][0, :2], t["size"][0, :2, None].expand(2, 16)
    expected = -np.mean([log(comb(int(K), int(x)) * comb(5 - int(K), int(n) - int(x)) / comb(5, int(n)))
                         for x, K, n in zip(k.flatten(), total.flatten(), size.flatten())])
    assert float(uniform["rank_count_baseline"]) == pytest.approx(expected, rel=1e-6)
    # A huge logit on an impossible class changes nothing: it is masked.
    impossible = torch.zeros(1, RANK_COUNT_LOGITS)
    impossible[0, 3 * 9 + 8] = 1e4                       # 8 fives in a 3-card hand
    assert torch.equal(rank_count_loss(impossible, hidden, level)["rank_count_loss"],
                       uniform["rank_count_loss"])
    # No seat holding cards: zero loss, graph kept.
    logits = torch.zeros(1, RANK_COUNT_LOGITS, requires_grad=True)
    empty = rank_count_loss(logits, _hidden([], [], []), level)
    assert float(empty["rank_count_loss"].detach()) == 0.0
    empty["rank_count_loss"].backward()
    assert logits.grad is not None and float(logits.grad.abs().sum()) == 0.0


def test_can_beat_loss_and_zero_label_batches() -> None:
    logits = torch.zeros(2, CAN_BEAT_LOGITS, requires_grad=True)
    labels = torch.tensor([[[2, 1], [0, 0], [-1, -1]], [[1, 0], [-1, -1], [2, 0]]])
    stats = can_beat_loss(logits, labels)
    assert float(stats["can_beat_class_loss"]) == pytest.approx(np.log(3))
    assert float(stats["can_beat_finish_loss"]) == pytest.approx(np.log(2))
    assert float(stats["can_beat_baseline"]) == pytest.approx(0.5)     # 2 of 4 are class 2
    none = torch.full((2, 3, 2), -1)
    logits.grad = None
    empty = can_beat_loss(logits, none)
    assert float(empty["can_beat_loss"].detach()) == 0.0
    empty["can_beat_loss"].backward()
    assert logits.grad is not None and float(logits.grad.abs().sum()) == 0.0


def test_select_label_candidates() -> None:
    # Two decisions: 4 and 3 candidates; candidate 0 of each is a pass.
    logits = torch.tensor([5.0, 1.0, 3.0, 2.0, 9.0, 0.0, 4.0])
    rows = torch.tensor([0, 0, 0, 0, 1, 1, 1])
    offsets = torch.tensor([0, 4, 7])
    is_pass = torch.tensor([True, False, False, False, True, False, False])
    chosen = torch.tensor([1, 4])                         # decision 1 executed its pass
    picked = select_label_candidates(logits, rows, offsets, chosen, is_pass, 2)
    assert picked.tolist() == [1, 2, 6, 5]               # executed first; passes never count
    picked = select_label_candidates(logits, rows, offsets, chosen, is_pass, 4)
    assert picked.tolist() == [1, 2, 3, 6, 5]
    only = select_label_candidates(logits, rows, offsets, chosen, is_pass, 4,
                                   torch.tensor([1]))
    assert only.tolist() == [6, 5]


# ---- the heads in the model and the trainer ------------------------------------------

def test_heads_change_nothing_else_and_register_last(tmp_path) -> None:
    from eval.botzone.export import policy_weights
    from train.history_population import snapshot_weights

    trainer = HistoryTrainer(small_trainer(), tmp_path / "plain")
    trainer.collect()
    rows = trainer.buffer.completed_rows()
    inputs, _ = trainer.buffer.decision_inputs(rows, trainer.store, "cpu")
    base_cfg = HistoryPolicyConfig(width=32, layers=1, heads=4, aux_heads="next,lead")
    base, base_critic = fresh_player(base_cfg, 3)
    full, critic = fresh_player(replace(base_cfg, aux_heads="next,lead," + HEADS), 3)
    for name, value in base.state_dict().items():
        assert torch.equal(full.state_dict()[name], value), name
    for name, value in base_critic.state_dict().items():
        assert torch.equal(critic.state_dict()[name], value), name
    names = [n for n, _ in full.named_parameters()]
    added = [n for n in names if n not in base.state_dict()]
    assert names[-len(added):] == added                       # registered last
    assert {n.split(".")[0] for n in added} == {"rank_count_head", "can_beat_head"}
    with torch.no_grad():
        assert torch.equal(base.candidate_log_probs(inputs), full.candidate_log_probs(inputs))
    extended = extend_actor(base, full.config)
    with torch.no_grad():
        assert torch.equal(base.candidate_log_probs(inputs), extended.candidate_log_probs(inputs))
    # Snapshots and the Botzone export never carry the new heads.
    assert snapshot_weights(full).keys() == snapshot_weights(base).keys()
    a, b = policy_weights(full.state_dict()), policy_weights(base.state_dict())
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    # The scoring paths without the hook are the same with the heads.
    with pytest.raises(ValueError):
        base.candidate_outputs(torch.zeros(1, 32), inputs.cand[:2], torch.tensor([0, 2]),
                               beat_select=lambda logits: torch.tensor([0]), beat_out=[])


def test_switched_off_configuration_and_checkpoint_gain_no_fields(tmp_path) -> None:
    config = HistoryPPOConfig()
    quiet = {f.name for f in fields(HistoryPPOConfig) if f.metadata.get("quiet")}
    assert "can_beat_candidates" in quiet
    assert set(config_dict(config)) == set(asdict(config)) - quiet
    assert HistoryPPOConfig.from_payload(config_dict(config)) == config
    trainer = HistoryTrainer(small_trainer(updates=1), tmp_path)
    trainer.run()
    _, _, payload = load_history_checkpoint(tmp_path / "latest.pt")
    assert not quiet & set(payload["config"])
    assert "aux_heads" not in payload["model_config"]
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert not quiet & set(manifest["config"]) and "borel2" not in manifest["auxiliary_heads"]
    assert not {"rank_count_loss", "can_beat_loss"} & set(trainer.STAT_KEYS)
    changed = config_dict(replace(config, can_beat_candidates=3))
    assert changed["can_beat_candidates"] == 3


def test_trainer_learns_both_heads_on_every_scorer_path(tmp_path) -> None:
    router = dict(candidate_router_rounds=1, candidate_router_width=32, candidate_router_heads=4,
                  candidate_router_slots=4, candidate_context=False)
    for name, extra in {"legacy": {}, "factored": dict(factor_scorer_input=True),
                        "router": router}.items():
        trainer = HistoryTrainer(small_trainer(aux_heads=HEADS, **extra), tmp_path / name)
        before = {n: p.detach().clone() for n, p in trainer.actor.named_parameters()}
        line = trainer.update()
        for key in ("rank_count_loss", "rank_count_baseline", "rank_count_accuracy",
                    "can_beat_loss", "can_beat_accuracy", "can_beat_baseline",
                    "can_beat_labels_per_row"):
            assert np.isfinite(line[key]), (name, key)
        assert 0 < line["can_beat_labels_per_row"] <= 3 * 4
        changed = {n for n, p in trainer.actor.named_parameters() if not torch.equal(before[n], p)}
        assert any(n.startswith("can_beat_head.") for n in changed)
        assert any(n.startswith("rank_count_head.") for n in changed)
        manifest = json.loads((tmp_path / name / "manifest.json").read_text())
        assert manifest["auxiliary_heads"]["borel2"]["can_beat_candidates"] == 4


def test_labels_follow_the_selected_candidates_and_match_the_binding(tmp_path, monkeypatch) -> None:
    trainer = HistoryTrainer(small_trainer(aux_heads=HEADS, can_beat_candidates=3), tmp_path)
    trainer.collect()
    trainer.buffer.finalize(trainer.refresh_values(), 1.0, 0.95)
    rows = trainer.buffer.samples
    seen = []
    original = trainer.can_beat_labels

    def spy(inputs, row, picked):
        labels = original(inputs, row, picked)
        seen.append((inputs, row, picked, labels))
        return labels

    monkeypatch.setattr(trainer, "can_beat_labels", spy)
    trainer.minibatch_loss(rows)
    (inputs, row, picked, labels), = seen
    counts = (inputs.offsets[1:] - inputs.offsets[:-1])
    per_row = torch.bincount(inputs.rows[picked], minlength=len(counts))
    assert int(per_row.max()) <= 3
    assert not (inputs.cand[picked, gd.ACT_TYPE] > 0.5).any()           # never a pass
    # The executed candidate is labelled whenever it is not a pass.
    chosen = trainer.buffer.training_batch(rows, trainer.store, "cpu").chosen
    executed = chosen[~(inputs.cand[chosen, gd.ACT_TYPE] > 0.5)]
    assert set(executed.tolist()) <= set(picked.tolist())
    # Spot check against a direct binding call.
    decision = inputs.rows[picked[:20]]
    hidden = row["hidden"][decision].numpy().reshape(-1, 3, 54)
    levels = trainer.round_levels(inputs.obs[decision]).numpy()
    for i in range(len(decision)):
        for seat in range(3):
            if hidden[i, seat].sum() == 0:
                assert (labels[i, seat] == -1).all()
                continue
            direct = gd.can_beat_labels(inputs.cand[picked[i]][None].numpy(),
                                        hidden[i, seat][None], levels[i:i + 1].astype(np.int32))
            assert labels[i, seat].tolist() == [int(x) for x in direct[0]]


def test_policy_ignores_the_hidden_hands_the_labels_read(tmp_path) -> None:
    """Swap cards between the other seats' hands, keeping every public count (hand
    sizes, unseen copies): the labels move, the probabilities and the chosen
    candidates for labelling do not."""
    with torch_mode(threads=1, deterministic=True):
        trainer = HistoryTrainer(small_trainer(aux_heads=HEADS), tmp_path)
        trainer.collect()
        trainer.buffer.finalize(trainer.refresh_values(), 1.0, 0.95)
        rows = trainer.buffer.samples
        picks = []
        original = trainer.can_beat_labels

        def spy(inputs, row, picked):
            picks.append(picked.clone())
            return original(inputs, row, picked)

        trainer.can_beat_labels = spy
        before = trainer.minibatch_loss(rows)
        hidden = trainer.buffer.compact()["hidden"]
        swapped = 0
        for r in rows:
            h = hidden[r].reshape(3, 54)
            a, b = np.flatnonzero(h[0]), np.flatnonzero(h[1])
            if len(a) and len(b) and a[0] != b[-1]:
                h[0, a[0]] -= 1
                h[1, a[0]] += 1
                h[1, b[-1]] -= 1
                h[0, b[-1]] += 1
                swapped += 1
        assert swapped > len(rows) // 2
        after = trainer.minibatch_loss(rows)
    for key in ("policy_loss", "entropy", "approx_kl"):
        assert torch.equal(before[key], after[key]), key
    assert torch.equal(picks[0], picks[1])
    assert not torch.equal(before["rank_count_loss"], after["rank_count_loss"])


def test_length_groups_and_microbatches_run_the_heads(tmp_path) -> None:
    trainer = HistoryTrainer(small_trainer(aux_heads=HEADS, num_envs=6, steps_per_update=150),
                             tmp_path)
    trainer.collect()
    trainer.buffer.finalize(trainer.refresh_values(), 1.0, 0.95)
    rows = trainer.buffer.samples
    full = trainer.minibatch_loss(rows)
    trainer.config = replace(trainer.config, learner_length_groups=2)
    grouped = trainer.minibatch_loss(rows)
    for key in ("rank_count_loss", "can_beat_loss", "aux_loss"):
        assert torch.allclose(full[key], grouped[key], rtol=1e-4, atol=1e-5), key
    trainer.config = replace(trainer.config, learner_length_groups=0, microbatch_matches=1)
    trainer.actor.zero_grad(set_to_none=True)
    combined = trainer._accumulate_chunks(rows)
    assert trainer.microbatches > 1
    assert np.isfinite(float(combined["can_beat_loss"]))
    grads = [p.grad for n, p in trainer.actor.named_parameters() if n.startswith("can_beat_head.")]
    assert all(gr is not None and torch.isfinite(gr).all() for gr in grads)


def test_resume_adds_the_heads_to_a_trained_lineage(tmp_path) -> None:
    trainer = HistoryTrainer(small_trainer(updates=2, snapshot_updates=1, aux_heads="next,lead"),
                             tmp_path / "base")
    trainer.run()
    checkpoint = tmp_path / "base" / "latest.pt"
    saved, _, payload = load_history_checkpoint(checkpoint)
    resumed = HistoryTrainer(small_trainer(updates=3), tmp_path / "extended", resume=checkpoint,
                             resume_overrides={"aux_heads": "next,lead," + HEADS,
                                               "can_beat_candidates": 2})
    assert resumed.actor.aux_head_names == ("next", "lead", "rank_count", "can_beat")
    assert resumed.progress["aux_start_update"] == 2
    for name, value in saved.state_dict().items():
        assert torch.equal(resumed.actor.state_dict()[name], value), name
    state = resumed.actor_optimizer.state_dict()["state"]
    count = len(list(saved.parameters()))
    assert len(state) == count and torch.equal(
        state[0]["exp_avg"], payload["optimizer"]["actor"]["state"][0]["exp_avg"])
    line = resumed.update()
    assert np.isfinite(line["can_beat_loss"]) and np.isfinite(line["rank_count_loss"])
    resumed.save()
    again = HistoryTrainer(small_trainer(updates=4), tmp_path / "again",
                           resume=tmp_path / "extended" / "latest.pt")
    assert again.config.can_beat_candidates == 2
    assert np.isfinite(again.update()["can_beat_loss"])


def test_label_generation_time_on_this_cpu(tmp_path) -> None:
    """Records the label cost per 1000 Play decisions (printed; asserted only loosely)."""
    trainer = HistoryTrainer(small_trainer(aux_heads=HEADS, num_envs=8, steps_per_update=400),
                             tmp_path)
    trainer.collect()
    trainer.buffer.finalize(trainer.refresh_values(), 1.0, 0.95)
    rows = trainer.buffer.samples
    seen = []
    original = trainer.can_beat_labels

    def timed(inputs, row, picked):
        start = time.perf_counter()
        labels = original(inputs, row, picked)
        seen.append((time.perf_counter() - start, len(picked)))
        return labels

    trainer.can_beat_labels = timed
    trainer.minibatch_loss(rows)
    seconds, picked = seen[0]
    per_thousand = seconds / len(rows) * 1000
    print(json.dumps({"rows": len(rows), "labelled_candidates": picked,
                      "seconds_per_1000_decisions": per_thousand}))
    assert per_thousand < 60


# ---- two processes ---------------------------------------------------------------------

def _ddp_worker(rank, world, port, root, queue):
    import torch.distributed as dist

    from train.history_ddp import HistoryDDPTrainer

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.set_num_threads(1)
    try:
        config = small_trainer(updates=2, aux_heads=HEADS)
        trainer = HistoryDDPTrainer(config, os.path.join(root, f"rank-{rank}"),
                                    rank=rank, world_size=world)
        lines = [trainer.update() for _ in range(2)]
        checksum = float(sum(p.detach().double().sum() for p in trainer.parameters_all()))
        queue.put(dict(rank=rank, checksum=checksum,
                       finite=all(np.isfinite(l["can_beat_loss"]) and np.isfinite(l["rank_count_loss"])
                                  for l in lines)))
    finally:
        dist.destroy_process_group()


def test_two_processes_keep_the_heads_synchronized(tmp_path) -> None:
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
    assert results[0]["finite"] and results[1]["finite"]
