"""Frozen snapshot seats playing their highest-scored candidate (``snapshot_greedy``).

Off by default: the collector then samples snapshot seats exactly as before
(the existing suites pin that path). On, every snapshot seat takes the argmax
of its own policy, by the same rule as ``HistoryActor.act(greedy=True)``, in
both the per-identity and the merged path, and draws nothing from the
generator. Learner seats always sample.
"""
import json

import pytest
import torch

from train.history_model import HistoryActor
from train.history_ppo import (HistoryPPOConfig, HistoryTrainer, build_parser, config_from_args,
                               parse_resume_overrides)
from train.history_snapshot_batch import SnapshotHeads, merged_greedy, merged_log_probs
from test_history_snapshot_batch import (SPECS, TIMING_KEYS, Step, _DecoderStep, _decoder_players,
                                         _merged_decoder, assert_same_collection, merged,
                                         players, run_collector)

pytestmark = pytest.mark.usefixtures("exact_torch")


def _sharpen(policies):
    """Fresh actors score candidates almost equally; spread the scores so that
    FP32 reduction-order noise between the two paths cannot flip an argmax."""
    with torch.no_grad():
        for actor in policies.values():
            actor.fusion[-1].weight.mul_(40.0)
    return policies


@pytest.mark.parametrize("name", ["one-per-stream", "multi-decision"])
def test_merged_greedy_matches_each_identitys_greedy_act(device, name):
    step = Step(SPECS[name], seed=11, shorter_prefix=name == "multi-decision")
    policies = _sharpen(players({i for i, _, _ in SPECS[name]}, device))
    groups, layout, fields, log_probs = merged(step, policies, device)
    choice, logp = merged_greedy(log_probs, log_probs, layout, fields)
    with torch.no_grad():
        expected = [policies[g.identity].act(step.inputs(g, device), None, True,
                                             max_candidates=g.max_candidates) for g in groups]
    assert torch.equal(choice, torch.cat([c for c, _ in expected]))
    assert float((logp - torch.cat([p for _, p in expected])).abs().max()) < 2e-5
    # The chosen candidate is the best one of its own decision.
    starts = torch.as_tensor(step.offsets[layout.rows], device=device)
    counts = torch.as_tensor(step.counts[layout.rows], device=device)
    assert bool(((choice >= 0) & (choice < counts)).all())
    merged_starts = torch.cumsum(counts, 0) - counts
    best = torch.stack([log_probs[s:s + c].max() for s, c in zip(merged_starts, counts)])
    assert torch.equal(logp, best)
    assert len(starts) == len(choice)


def test_merged_greedy_reads_logits_for_wide_trunk_actors(device):
    # Wide-trunk actors: act(greedy=True) takes the argmax of the logits.
    spec = SPECS["mixed"]
    step = _DecoderStep(spec, seed=14, zero_prefix_rows=(0, 3))
    idents = sorted({i for i, _, _ in spec})
    policies = _sharpen(_decoder_players(idents, device, decoder_layers=3, query_slots=4,
                                         obs_mode="card_counter", private_hidden=40))
    groups, layout, fields, log_probs = _merged_decoder(step, policies, device)
    # The helper returns log-probabilities only; ask the merged call for logits too.
    from train.history_decoder import extract_stream_pos
    from train.history_model import StreamBatch
    heads = SnapshotHeads()
    slots = [heads.slot(g.identity, policies[g.identity]) for g in groups]
    cfg = policies[idents[0]].config
    memory = torch.zeros(layout.streams, layout.length, cfg.width, device=device)
    pos_seat = torch.zeros((layout.streams, layout.length), dtype=torch.uint8, device=device)
    pos_round = torch.zeros_like(pos_seat)
    with torch.no_grad():
        for group, (first, last) in zip(groups, layout.group_streams):
            batch = StreamBatch.from_streams(group.streams, device)
            encoded = policies[group.identity].encode_batch(batch)
            span = min(layout.length, encoded.shape[1])
            memory[first:last, :span] = encoded[:, :span]
            seat, round_ = extract_stream_pos(batch, encoded.shape[1], cfg.max_rounds, device)
            pos_seat[first:last, :span] = seat[:, :span].to(torch.uint8)
            pos_round[first:last, :span] = round_[:, :span].to(torch.uint8)
        again, logits = merged_log_probs(heads, layout, fields, memory, pos_seat=pos_seat,
                                         pos_round=pos_round, group_slots=slots,
                                         return_logits=True)
        expected = torch.cat([policies[g.identity].act(step.inputs_with_round(g, device), None,
                                                       True, max_candidates=g.max_candidates)[0]
                              for g in groups])
    assert torch.equal(again, log_probs) and logits.shape == log_probs.shape
    choice, logp = merged_greedy(log_probs, logits, layout, fields)
    assert torch.equal(choice, expected)
    assert torch.isfinite(logp).all()


@pytest.mark.parametrize("merge", [False, True])
def test_collector_snapshot_seats_play_their_argmax(device, merge, monkeypatch):
    # Record what every snapshot seat was asked to do and what it answered.
    calls = []
    plain_act = HistoryActor.act

    def spy(self, inputs, generator=None, greedy=False, **kwargs):
        choice, logp = plain_act(self, inputs, generator, greedy, **kwargs)
        if self is policies[0]:     # the learner seat always samples
            return choice, logp
        with torch.no_grad():
            log_probs = self.candidate_log_probs(inputs, encoded=kwargs.get("encoded"))
        calls.append((bool(greedy), choice.clone(), logp.clone(), log_probs,
                      inputs.offsets.clone()))
        return choice, logp

    monkeypatch.setattr(HistoryActor, "act", spy)
    policies = _sharpen(players((0, 1, 2, 3), device))
    greedy_run, _ = run_collector(device, merge, kv_cache=True, policies=policies,
                                  snapshot_greedy=True)
    if not merge:
        assert calls and all(greedy for greedy, *_ in calls)
        for _, choice, logp, log_probs, offsets in calls:
            for row, (begin, end) in enumerate(zip(offsets[:-1].tolist(), offsets[1:].tolist())):
                assert float(log_probs[begin:end].max()) == float(log_probs[begin + int(choice[row])])
    calls.clear()
    sampled_run, _ = run_collector(device, merge, kv_cache=True, policies=policies)
    assert not merge or not calls              # the merged path never calls act
    assert all(not greedy for greedy, *_ in calls)
    # Different games: a sampling snapshot does not always take its top choice.
    assert any(a.tobytes() != b.tobytes()
               for a, b in zip(greedy_run.choice_log, sampled_run.choice_log))
    assert greedy_run.snapshot_greedy and not sampled_run.snapshot_greedy


def test_collector_greedy_merged_matches_per_identity_rollout(device):
    runs = [run_collector(device, merge, kv_cache=True,
                          policies=_sharpen(players((0, 1, 2, 3), device)),
                          snapshot_greedy=True)[0] for merge in (False, True)]
    assert_same_collection(*runs)
    assert runs[1].snapshot_heads is not None and runs[0].snapshot_heads is None


def test_collector_greedy_wide_trunk_merged_matches_per_identity(device):
    cache = dict(kv_cache=True, paged_cache=True, page_span=True, batch_snapshot_encoder=True)
    runs = []
    for merge in (False, True):
        policies = _sharpen(_decoder_players((0, 1, 2, 3), device,
                                             decoder_layers=3, query_slots=4,
                                             obs_mode="card_counter", private_hidden=40))
        runs.append(run_collector(device, merge, steps=48, policies=policies,
                                  snapshot_greedy=True, **cache)[0])
    assert_same_collection(*runs, float_atol=2e-5)


@pytest.mark.parametrize("greedy", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_merged_learner_draws_and_refreshes_its_slot(device, greedy, fused):
    def update(chunk, policies, collector):
        if chunk == 2:
            return
        collector.invalidate_learner_cache()
        # A stale slot would still choose with the previous learner.
        weight, bos = policies[0].fusion[-1].weight, policies[0].bos
        if fused:
            # Fused Adam can update the storage without bumping Tensor._version.
            opt = torch.optim.Adam([weight, bos], lr=0.12, fused=True)
            weight.grad = weight.detach().sign()
            bos.grad = torch.ones_like(bos)
            opt.step()
        else:
            with torch.no_grad():
                weight.neg_()
                bos.add_(0.25)

    def collect(joint):
        policies = _sharpen(_decoder_players((0, 1, 2, 3), device, decoder_layers=3,
                                             query_slots=4, obs_mode="card_counter",
                                             private_hidden=40))
        return run_collector(device, True, steps=48, policies=policies, kv_cache=True,
                             paged_cache=True, page_span=True, batch_snapshot_encoder=True,
                             decoder_kv_cache=True, snapshot_decoder_kv_cache=True,
                             snapshot_greedy=greedy, joint_learner=joint, between=update)

    plain, _ = collect(False)
    joint, stats = collect(True)
    assert_same_collection(plain, joint, float_atol=3e-5)
    assert joint.snapshot_heads.writes == plain.snapshot_heads.writes + 3
    assert sum(x.policy_batches for x in stats) <= 48
    assert 0 in joint.caches and joint.caches[0].entries
    remaining = {i: len(c.entries) for i, c in joint.caches.items() if i}
    assert sum(remaining.values()) > 0
    joint.invalidate_learner_cache()
    assert not joint.caches[0].entries
    assert remaining == {i: len(c.entries) for i, c in joint.caches.items() if i}


@pytest.mark.parametrize("invalidate", [False, True])
def test_joint_learner_refuses_a_stale_slot(device, invalidate):
    """A fused Adam step leaves the parameter signature unchanged. Without
    ``invalidate_learner_cache`` the next collection must stop, not play with
    the previous weights."""
    seen = {}

    def update(chunk, policies, collector):
        heads = seen["heads"] = collector.snapshot_heads
        assert heads.stale(0, policies[0]) == []
        if chunk:
            return      # unchanged weights: the next collection keeps the slot and passes
        if invalidate:
            collector.invalidate_learner_cache()
        weight = policies[0].fusion[-1].weight
        signature = heads._signature(policies[0])
        opt = torch.optim.Adam([weight], lr=0.12, fused=True)
        weight.grad = weight.detach().sign()
        opt.step()
        assert heads._signature(policies[0]) == signature    # the blind spot this guards
        assert bool(heads.stale(0, policies[0])) is not invalidate
        seen["writes"] = heads.writes

    def collect():
        policies = _sharpen(_decoder_players((0, 1, 2, 3), device, decoder_layers=3,
                                             query_slots=4, obs_mode="card_counter",
                                             private_hidden=40))
        return run_collector(device, True, steps=24, policies=policies, kv_cache=True,
                             paged_cache=True, page_span=True, batch_snapshot_encoder=True,
                             decoder_kv_cache=True, snapshot_decoder_kv_cache=True,
                             joint_learner=True, between=update)

    if invalidate:
        collect()
        assert seen["heads"].writes == seen["writes"] + 1
    else:
        with pytest.raises(RuntimeError, match="stacked inference weights are stale"):
            collect()
        assert 0 not in seen["heads"].slots     # the next lookup rewrites it


def test_joint_learner_needs_one_cache_layout():
    assert not HistoryPPOConfig().rollout_joint_learner
    with pytest.raises(ValueError, match="rollout_joint_learner"):
        HistoryPPOConfig(rollout_joint_learner=True)
    assert parse_resume_overrides(["rollout_joint_learner=true"]) == {"rollout_joint_learner": True}


def test_cli_resume_and_manifest(tmp_path):
    parser = build_parser()
    assert config_from_args(parser.parse_args(["--output", "x", "--snapshot-greedy"])).snapshot_greedy
    assert not config_from_args(parser.parse_args(["--output", "x"])).snapshot_greedy
    base = dict(width=16, layers=1, heads=4, num_envs=4, steps_per_update=96, epochs=1,
                minibatch_matches=1, snapshot_updates=1, seed=5, causal_sdpa=True,
                rollout_kv_cache=True, snapshot_probability=1.0)
    start = HistoryTrainer(HistoryPPOConfig(**base), tmp_path / "start")
    for _ in range(3):
        start.update()
    assert not start.collector.snapshot_greedy
    assert json.loads((tmp_path / "start" / "manifest.json").read_text()
                      )["population"]["snapshot_play"] == "sampled"
    checkpoint = start.save()
    trainers, lines = {}, {}
    for name, merge in (("plain", "false"), ("merged", "true")):
        trainer = HistoryTrainer(
            HistoryPPOConfig(updates=6), tmp_path / name, resume=checkpoint,
            resume_overrides=parse_resume_overrides(
                ["snapshot_greedy=true", f"batch_snapshot_policies={merge}"]))
        assert trainer.config.snapshot_greedy and trainer.collector.snapshot_greedy
        assert trainer.config_changes[-1]["changes"]["snapshot_greedy"] == [False, True]
        lines[name] = [trainer.update() for _ in range(3)]
        trainers[name] = trainer
        manifest = json.loads((tmp_path / name / "manifest.json").read_text())
        assert manifest["population"]["snapshot_play"] == "greedy"
    # Both paths play the same greedy snapshots: same games, same learner.
    for before, after in zip(lines["plain"], lines["merged"]):
        assert ({k: v for k, v in before.items() if k not in TIMING_KEYS}
                == {k: v for k, v in after.items() if k not in TIMING_KEYS})
    for a, b in zip(trainers["plain"].actor.parameters(), trainers["merged"].actor.parameters()):
        assert torch.equal(a, b)
    # A later resume keeps the stored setting.
    saved = trainers["merged"].save()
    again = HistoryTrainer(HistoryPPOConfig(updates=7), tmp_path / "again", resume=saved)
    assert again.config.snapshot_greedy and again.collector.snapshot_greedy
