"""The ``lead`` auxiliary head: who leads the next trick after the executed play.

Labels are read from the public stream alone, so they are checked against the
engine's own leading flag on real games. The head must leave the policy, every
other parameter and the critic as they were, register last (resume keeps Adam
moments by position), and be addable to a trained run of the large model.
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import gd
import tests.test_history_large_trunk as large_trunk
from test_history_response import action, add, synthetic
from train.history_aux import lead_loss, parse_aux_heads
from train.history_model import (HistoryPolicyConfig, extend_actor, fresh_player,
                                 load_history_checkpoint)
from train.history_ppo import HistoryPPOConfig, HistoryTrainer
from train.history_response import (LEAD_CLASSES, LEAD_ROUND_END, PLAY_ACTION_TYPES,
                                    next_leader_labels, trick_leads)
from train.public_history import PublicStream

OBS_TRICK_LEADING = 967          # encoder.h kObsTrickLeading
TOKEN_TYPE = slice(4 + 108, 4 + 121)
# The Nov 27 from-scratch model in small: private decoder, response head, the
# three earlier auxiliary heads, afterstate and context scorer inputs.
LARGE = dict(large_trunk.SMALL, **large_trunk.HEADS, candidate_afterstate=True,
             candidate_context=True, critic_seat_identity=True, negative_slope=0.01,
             hidden_norm=True)
PASS = dict(kind=0)


# ---- labels -------------------------------------------------------------------

@pytest.mark.parametrize("following,expected", [
    # synthetic(): seat 3 played, then the observer (seat 0) made the labelled play.
    ([dict(seat=1, **PASS), dict(seat=2, **PASS), dict(seat=3, **PASS), dict(seat=0)], 0),
    ([dict(seat=1), dict(seat=2, **PASS), dict(seat=3, **PASS), dict(seat=0, **PASS),
      dict(seat=1, kind=2)], 1),
    # The partner takes the trick: the response target skips partner events, this one counts them.
    ([dict(seat=1, **PASS), dict(seat=2, kind=3), dict(seat=3, **PASS), dict(seat=0, **PASS),
      dict(seat=1, **PASS), dict(seat=2)], 2),
    ([dict(seat=1, **PASS), dict(seat=2, **PASS), dict(seat=3, kind=7), dict(seat=0, **PASS),
      dict(seat=1, **PASS), dict(seat=2, **PASS), dict(seat=3)], 3),
    # The observer went out on the play: everyone passes and the lead moves on.
    ([dict(seat=1, **PASS), dict(seat=2, **PASS), dict(seat=3, **PASS), dict(seat=2)], 2),
    # A beat is not a lead: the trick is still open when the round ends.
    ([dict(seat=1, kind=2), dict(seat=2, kind=3)], LEAD_ROUND_END),
    ([], LEAD_ROUND_END),
    # A lead of the next round does not count.
    ([dict(seat=1, **PASS), dict(seat=3, rnd=1)], LEAD_ROUND_END),
])
def test_next_leader_label(following, expected):
    buffer, store = synthetic(following)
    rows = np.array([0])
    assert next_leader_labels(buffer, store, rows).tolist() == [expected]
    # Repeated and reordered rows give the same per-row answer.
    assert next_leader_labels(buffer, store, np.zeros(9, np.int64)).tolist() == [expected] * 9


def test_a_passing_observer_is_labelled_from_the_trick_already_open():
    """The labelled action is a pass, so the trick's holder is found behind it."""
    store_events = [dict(seat=1, **PASS), dict(seat=2, **PASS), dict(seat=3)]
    buffer, store = synthetic(store_events)          # seat 3 top play, seat 0 "kind 1" play
    stream, data = store.stream(0, 0), buffer.compact()
    stream._tokens[1, TOKEN_TYPE] = 0
    stream._tokens[1, TOKEN_TYPE.start] = 1          # the observer's event becomes a pass
    data["cand"][0] = action(0)
    assert next_leader_labels(buffer, store, np.array([0])).tolist() == [3]


@pytest.mark.parametrize("change,message", [
    ("incomplete", "completed round"),
    ("missing", "executed action missing"),
    ("own_seat", "stored action"),
    ("own_candidate", "stored action"),
    ("empty_type", "invalid public action type"),
])
def test_label_validation(change, message):
    buffer, store = synthetic([dict(seat=2), dict(seat=1)])
    stream, data = store.stream(0, 0), buffer.compact()
    if change == "incomplete":
        buffer.trajectories[0].complete = False
    elif change == "missing":
        data["prefix"][0] = stream.prefix
    elif change == "own_seat":
        stream._tokens[1, 1] = 1
    elif change == "own_candidate":
        data["cand"][0] = action(3)
    else:
        stream._tokens[3, TOKEN_TYPE] = 0
    with pytest.raises(ValueError, match=message):
        next_leader_labels(buffer, store, np.array([0]))


def engine_games(seed: int, steps: int, greedy: bool, num_envs: int = 6):
    """Engine self-play: public streams, and every decision with the engine's
    own leading flag and the candidate it executed."""
    env = gd.VecEnv(num_envs, num_threads=1, seed=seed, log_public_actions=True)
    env.reset()
    rng = np.random.default_rng(seed)
    streams: dict[tuple[int, int], PublicStream] = {}
    decisions = []
    for _ in range(steps):
        batch = env.pending()
        for event in env.drain_public_actions():
            streams.setdefault((int(event.env_id), int(event.match_id)),
                               PublicStream()).append(event)
        obs = np.asarray(batch.obs)
        offsets = np.asarray(batch.offsets, dtype=np.int64)
        choice = (np.asarray(batch.greedy_choice, dtype=np.int64) if greedy
                  else rng.integers(0, np.diff(offsets)))
        for row in range(len(batch.seat)):
            key = (int(batch.env_id[row]), int(batch.match_id[row]))
            stream = streams.setdefault(key, PublicStream())
            decisions.append(dict(env=key[0], match=key[1], seat=int(batch.seat[row]),
                                  prefix=stream.prefix,
                                  leading=bool(obs[row, OBS_TRICK_LEADING]),
                                  cand=np.array(batch.cand[offsets[row] + choice[row]], copy=True)))
        env.step(np.asarray(choice, dtype=np.int32))
    return streams, decisions


@pytest.mark.parametrize("seed,greedy", [(11, True), (12, False)])
def test_labels_match_the_engine_leading_flag(seed, greedy):
    streams, decisions = engine_games(seed, 2500, greedy)
    # Keep decisions whose event exists and is a Play action in a finished round.
    final_round = {key: int(stream.rounds[-1]) for key, stream in streams.items() if stream.prefix}
    records, engine_lead = [], {}
    for decision in decisions:
        key = (decision["env"], decision["match"])
        stream, prefix = streams[key], decision["prefix"]
        if prefix >= stream.prefix:
            continue
        token = stream.tokens[prefix]
        if int(token[TOKEN_TYPE].argmax()) >= PLAY_ACTION_TYPES:
            continue                                   # tribute exchange
        engine_lead[(*key, prefix)] = decision["leading"]
        if int(stream.rounds[prefix]) < final_round[key]:
            records.append(dict(decision, round=int(stream.rounds[prefix]),
                                phase=int(stream.phases[prefix])))
    assert len(records) > 5000

    # 1. Which events open a trick, read from the stream, equals the engine's flag;
    #    an engine-resolved event (no decision) is never a lead.
    leads = {}
    for key, stream in streams.items():
        lead, seat = trick_leads(*stream.arrays())
        for index in np.flatnonzero(lead).tolist():
            assert (*key, index) in engine_lead, "a lead without a decision"
        leads[key] = (lead, seat)
    for (env, match, prefix), flag in engine_lead.items():
        assert bool(leads[(env, match)][0][prefix]) == flag

    # 2. The labels equal a direct forward scan over the engine's flags.
    data = {field: np.array([record[field] for record in records], np.int64)
            for field in ("env", "match", "round", "seat", "prefix", "phase")}
    count = len(records)
    data.update(traj=np.zeros(count, np.int64), cand_start=np.arange(count),
                chosen=np.zeros(count, np.int64),
                cand=np.stack([record["cand"] for record in records]))
    buffer = SimpleNamespace(compact=lambda: data,
                             trajectories=[SimpleNamespace(complete=True)])
    store = SimpleNamespace(stream=lambda env, match: streams[(env, match)])
    rows = np.random.default_rng(seed).permutation(count)
    labels = next_leader_labels(buffer, store, rows)
    for row, label in zip(rows.tolist(), labels.tolist()):
        record = records[row]
        key = (record["env"], record["match"])
        stream = streams[key]
        expected = LEAD_ROUND_END
        for index in range(record["prefix"] + 1, stream.prefix):
            if int(stream.rounds[index]) != record["round"]:
                break
            if engine_lead.get((*key, index)):
                expected = (int(stream.tokens[index, :4].argmax()) - record["seat"]) % 4
                break
        assert label == expected
    assert set(np.unique(labels)) == set(range(LEAD_CLASSES))


def test_lead_loss_values():
    logits = torch.tensor([[9.0, 0, 0, 0, 0], [0, 9.0, 0, 0, 0], [0, 0, 0, 0, 9.0], [9.0, 0, 0, 0, 0]])
    stats = lead_loss(logits, torch.tensor([0, 1, 4, 2]))
    assert stats["lead_accuracy"].item() == pytest.approx(0.75)
    assert stats["lead_baseline"].item() == pytest.approx(0.25)
    uniform = lead_loss(torch.zeros(6, LEAD_CLASSES), torch.tensor([0, 0, 0, 1, 2, 3]))
    assert uniform["lead_loss"].item() == pytest.approx(np.log(LEAD_CLASSES))
    assert uniform["lead_baseline"].item() == pytest.approx(0.5)
    assert lead_loss(torch.zeros(0, LEAD_CLASSES), torch.zeros(0, dtype=torch.long))["lead_loss"] == 0


# ---- model --------------------------------------------------------------------

def test_the_head_changes_nothing_else_and_registers_last(tmp_path):
    assert parse_aux_heads("lead,next") == ("next", "lead")
    base_config = HistoryPolicyConfig(**LARGE)
    lead_config = replace(base_config, aux_heads="next,belief,outcome,lead")
    base_actor, base_critic = fresh_player(base_config, 5)
    actor, critic = fresh_player(lead_config, 5)
    for name, value in base_actor.state_dict().items():
        assert torch.equal(actor.state_dict()[name], value), name
    for name, value in base_critic.state_dict().items():
        assert torch.equal(critic.state_dict()[name], value), name
    added = set(actor.state_dict()) - set(base_actor.state_dict())
    assert added and all(name.startswith("lead_head.") for name in added)
    assert added <= actor.auxiliary_parameter_names()
    # Resume keeps the saved Adam moments by position: the new parameters come last.
    names = [name for name, _ in actor.named_parameters()]
    assert names[:len(names) - len(added)] == [name for name, _ in base_actor.named_parameters()]

    trainer = HistoryTrainer(HistoryPPOConfig(**LARGE, num_envs=3, steps_per_update=120, seed=17,
                                              torch_threads=1, minibatch_matches=3, epochs=1,
                                              updates=1), tmp_path)
    trainer.collect()
    rows = trainer.buffer.completed_rows()
    inputs, chosen = trainer.buffer.decision_inputs(rows, trainer.store, "cpu")
    extended = extend_actor(base_actor, lead_config)
    with torch.no_grad():
        reference = base_actor.candidate_log_probs(inputs)
        assert torch.equal(reference, actor.candidate_log_probs(inputs))
        assert torch.equal(reference, extended.candidate_log_probs(inputs))
        # Asking for the head's output does not change the logits, and the head
        # is row-wise: a subset of candidates gives the same values.
        state = actor.decision_states(None, inputs)
        plain, _ = actor.candidate_outputs(state, inputs.cand, inputs.offsets, rows=inputs.rows,
                                           obs=inputs.obs)
        every = torch.arange(len(inputs.cand))
        some, all_rows = [], []
        with_head, _ = actor.candidate_outputs(state, inputs.cand, inputs.offsets, rows=inputs.rows,
                                               obs=inputs.obs, lead_rows=chosen, lead_out=some)
        actor.candidate_outputs(state, inputs.cand, inputs.offsets, rows=inputs.rows,
                                obs=inputs.obs, lead_rows=every, lead_out=all_rows)
        assert torch.equal(plain, with_head)
        assert some[0].shape == (len(chosen), LEAD_CLASSES)
        torch.testing.assert_close(some[0], all_rows[0][chosen], rtol=1e-5, atol=1e-6)
        with pytest.raises(ValueError):
            base_actor.candidate_outputs(state, inputs.cand, inputs.offsets, rows=inputs.rows,
                                         obs=inputs.obs, lead_rows=chosen, lead_out=[])
    with pytest.raises(ValueError):
        extend_actor(actor, base_config)             # heads are never removed


# ---- trainer ------------------------------------------------------------------

def large_config(**overrides) -> HistoryPPOConfig:
    values = dict(LARGE, num_envs=3, steps_per_update=120, seed=17, torch_threads=1,
                  minibatch_matches=3, snapshot_updates=1, snapshot_probability=1.0,
                  epochs=1, updates=1)
    values.update(overrides)
    return HistoryPPOConfig(**values)


def test_resume_adds_the_head_to_a_trained_large_model(tmp_path):
    output = tmp_path / "base"
    trainer = HistoryTrainer(large_config(updates=2), output)
    trainer.run()
    assert trainer.population.models, "a snapshot must exist to exercise the population load"
    saved_actor, _, payload = load_history_checkpoint(output / "latest.pt")
    assert payload["model_config"]["aux_heads"] == "next,belief,outcome"

    resumed = HistoryTrainer(large_config(updates=3), tmp_path / "lead", resume=output / "latest.pt",
                             resume_overrides={"aux_heads": "next,belief,outcome,lead"})
    assert resumed.actor.aux_head_names == ("next", "belief", "outcome", "lead")
    assert resumed.config_changes[-1]["changes"]["aux_heads"] == [
        "next,belief,outcome", "next,belief,outcome,lead"]
    for name, value in saved_actor.state_dict().items():
        assert torch.equal(resumed.actor.state_dict()[name], value), name
    resumed.collect()
    rows = resumed.buffer.completed_rows()
    inputs, _ = resumed.buffer.decision_inputs(rows, resumed.store, "cpu")
    with torch.no_grad():
        assert torch.equal(saved_actor.candidate_log_probs(inputs),
                           resumed.actor.candidate_log_probs(inputs))
    # Every earlier parameter keeps its own Adam moments; the new head starts fresh.
    state = resumed.actor_optimizer.state_dict()["state"]
    saved_state = payload["optimizer"]["actor"]["state"]
    base_count = len(list(saved_actor.parameters()))
    assert len(state) == base_count == len(saved_state)
    for index, parameter in enumerate(saved_actor.parameters()):
        assert torch.equal(state[index]["exp_avg"], saved_state[index]["exp_avg"])
        assert state[index]["exp_avg"].shape == parameter.shape
    assert len(resumed.population.models) == len(payload["population"]["snapshots"])

    before = {name: value.detach().clone() for name, value in resumed.actor.named_parameters()}
    line = resumed.update()
    for key in ("lead_loss", "lead_accuracy", "lead_baseline", "aux_loss", "response_loss"):
        assert key in line and np.isfinite(line[key]), key
    assert 0 < line["lead_loss"] < 2 * np.log(LEAD_CLASSES)
    assert 0.2 <= line["lead_baseline"] <= 1 and 0 <= line["lead_accuracy"] <= 1
    changed = {name for name, value in resumed.actor.named_parameters()
               if not torch.equal(before[name], value)}
    assert {name for name in before if name.startswith("lead_head.")} <= changed
    resumed.save()
    reloaded, _, record = load_history_checkpoint(tmp_path / "lead" / "latest.pt")
    assert record["model_config"]["aux_heads"] == "next,belief,outcome,lead"
    again = HistoryTrainer(large_config(updates=4), tmp_path / "again",
                           resume=tmp_path / "lead" / "latest.pt")
    assert np.isfinite(again.update()["lead_loss"])


def test_a_head_registered_before_existing_parameters_is_refused(tmp_path):
    """The three earlier heads sit before the private decoder, so adding one of
    them to a decoder model would shift its Adam moments: resume must refuse."""
    output = tmp_path / "base"
    HistoryTrainer(large_config(updates=1, aux_heads="next"), output).run()
    with pytest.raises(ValueError, match="new parameters must come last"):
        HistoryTrainer(large_config(updates=2, aux_heads="next"), tmp_path / "bad",
                       resume=output / "latest.pt",
                       resume_overrides={"aux_heads": "next,belief"})
    # The lead head registers last and is accepted on the same checkpoint.
    ok = HistoryTrainer(large_config(updates=2, aux_heads="next"), tmp_path / "ok",
                        resume=output / "latest.pt",
                        resume_overrides={"aux_heads": "next,lead"})
    assert np.isfinite(ok.update()["lead_loss"])


def test_training_from_scratch_with_the_head(tmp_path):
    trainer = HistoryTrainer(large_config(aux_heads="next,belief,outcome,lead", updates=2,
                                          learner_length_groups=2), tmp_path)
    line = trainer.update()
    assert np.isfinite(line["lead_loss"]) and line["aux_loss"] > line["lead_loss"] > 0
    import json
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["auxiliary_heads"]["heads"] == ["next", "belief", "outcome", "lead"]
    assert manifest["auxiliary_heads"]["lead_schema"] == "next_trick_leader_or_round_end_v1"
