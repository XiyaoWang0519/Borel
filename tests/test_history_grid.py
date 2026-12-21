"""Borel 2 grid, history reviews and privileged training targets."""
from dataclasses import replace
import json
import random

import gd

import pytest
import torch

from eval import q_offline
from eval.botzone.numpy_actor import validate_architecture
from eval.exploration_audit import Transform
from eval.export_actor import export_actor
from eval.history_policy import HistoryPolicy, load_history_policy
from train import history_rollout, history_round_summary
from train.history_config import HistoryPPOConfig, config_dict
from train.history_model import config_record, fresh_player, save_history_checkpoint
from train.history_population import snapshot_weights
from train.history_ppo import HistoryTrainer
from test_history_round_summary import build_stream, cut, decision_inputs, make_caches, round_events

pytestmark = pytest.mark.usefixtures("exact_torch")


def config(**changes):
    options = dict(width=32, heads=4, layers=1, private_hidden=32, trunk_hidden=64,
                   private_decoder_layers=2, private_query_slots=4, round_summary_tokens=4,
                   private_rank_layers=1, private_rank_width=16, private_rank_heads=4,
                   candidate_afterstate=True, candidate_rank_readout=True,
                   candidate_router_rounds=4, candidate_router_width=32, candidate_router_heads=4,
                   candidate_router_slots=8, grid_layers=2, grid_width=16, critic_rank_layers=1,
                   critic_rank_width=32, critic_rank_heads=4, critic_teaching=True,
                   teaching_warmup_updates=2, aux_heads="next,belief,outcome,lead",
                   aux_coef=0.1, aux_warmup_updates=0, response_mode="auxiliary",
                   response_coef=0.1, num_envs=2, steps_per_update=96, epochs=1,
                   minibatch_matches=2, snapshot_updates=1, seed=11, updates=2)
    return HistoryPPOConfig(**{**options, **changes})


def test_grid_config_and_rejections():
    for record in (config_dict(HistoryPPOConfig()), config_record(HistoryPPOConfig().policy_config())):
        assert not any(k.startswith(("grid_", "teaching_", "critic_teaching")) for k in record)
    for changes in (dict(grid_reviews="1,4"), dict(critic_rank_layers=0),
                    dict(grid_layers=0),
                    dict(candidate_rank_readout=False), dict(teaching_warmup_updates=-1)):
        with pytest.raises(ValueError):
            config(**changes)
    model = config().policy_config()
    with pytest.raises(ValueError, match="grid"):
        validate_architecture(config_record(model))


@torch.no_grad()
def test_grid_cache_and_future():
    actor = fresh_player(config().policy_config(), 1)[0].eval()
    events = round_events(3)
    p = cut(events, 1, 4)
    picks = [(0, 1, p)]
    stream = build_stream(events, upto=p)
    inputs = decision_inputs([stream], picks)
    reference = actor(inputs)
    full = decision_inputs([build_stream(events)], picks + [(0, 1, p + 6), (0, 2, len(events))])
    torch.testing.assert_close(actor(full)[:3], reference)
    for kind in ("batched", "paged-decoder-kv"):
        cache = make_caches(actor, kind, "cpu")
        meta, memory = cache.encode([(0, 0)], [stream], decision_rounds=[1])
        cached = replace(inputs, streams=meta, one_decision_per_stream=True)
        original = memory.clone()
        torch.testing.assert_close(actor.candidate_log_probs(cached, memory), reference)
        assert torch.equal(memory, original)


def test_grid_pass_reviews_and_teaching():
    model = config().policy_config()
    actor, critic = fresh_player(model, 7)
    events = round_events(2)
    inputs = decision_inputs([build_stream(events)], [(0, 1, len(events))])
    inputs.cand[0].zero_()
    out = actor.rank_out()
    state = actor.decision_states(None, inputs, rank_out=out)
    ctx = actor.rank_tokens(out)
    assert ctx.slots.shape == (1, 68, 16)
    assert ctx.allowed[0, :, 0].all()
    assert (ctx.allowed[0, :4, 1:].sum(0) == 1).all()
    predictions = []
    logits, _ = actor.candidate_outputs(state, inputs.cand, inputs.offsets, obs=inputs.obs,
                                        rank_tokens=ctx, teaching_out=predictions)
    grads = torch.autograd.grad(logits[0], [ctx.slots, actor.grid.write_gate,
                                *(q[1].weight for q in actor.grid.review_query.values())],
                                retain_graph=True)
    assert all(g.abs().sum() > 0 for g in grads)
    assert grads[0][:, 64:].abs().sum() > 0
    targets = []
    hidden = torch.zeros(1, 3, 54)
    critic(inputs.obs, hidden, targets=targets)
    assert predictions[0].shape == targets[0].shape == (1, 16, 32)
    assert not targets[0].requires_grad
    (predictions[0] - targets[0]).square().mean().backward()
    assert all(p.grad is None for p in critic.parameters())
    assert actor.teaching_head.rank.weight.grad.abs().sum() > 0
    _, baseline = fresh_player(replace(model, critic_teaching=False, grid_layers=0), 7)
    assert all(torch.equal(a, b) for a, b in zip(critic.parameters(), baseline.parameters()))
    plain, _ = fresh_player(replace(model, critic_teaching=False), 7)
    plain.load_state_dict({k: v for k, v in actor.state_dict().items()
                           if not k.startswith("teaching_head.")})
    assert not any(k.startswith("teaching_head.") for k in snapshot_weights(actor))
    assert torch.equal(plain(inputs), actor(inputs))


def test_grid_ppo_and_resume(tmp_path, monkeypatch):
    cfg = config(batch_snapshot_policies=True, batch_snapshot_encoder=True,
                 rollout_kv_cache=True, rollout_paged_cache=True, rollout_decoder_kv_cache=True,
                 rollout_snapshot_decoder_kv_cache=True, rollout_joint_learner=True,
                 rollout_prefill_learner_cache=True)
    trainer = HistoryTrainer(cfg, tmp_path / "run", device="cpu")
    minibatch_loss = trainer.minibatch_loss
    uploads = 0

    def checked_loss(*args, **kwargs):
        upload = history_rollout.upload_arrays

        def track(arrays, device):
            nonlocal uploads
            uploads += 1
            return upload(arrays, device)

        def forbid_upload(*args):
            pytest.fail("the learner's round plan must travel in the minibatch upload")

        with monkeypatch.context() as patch:
            patch.setattr(history_rollout, "upload_arrays", track)
            patch.setattr(history_round_summary, "upload_arrays", forbid_upload)
            calls_before = uploads
            result = minibatch_loss(*args, **kwargs)
            assert uploads == calls_before + 1
        return result

    monkeypatch.setattr(trainer, "minibatch_loss", checked_loss)
    first = trainer.update()
    assert uploads and first["teaching_loss"] > 0
    assert first["teaching_coefficient"] == pytest.approx(0.05)
    assert first["aux_coefficient"] == pytest.approx(0.1)
    path = trainer.save()
    artifact = tmp_path / "grid.actor.pt"
    export_actor(path, artifact)
    deployed = load_history_policy(artifact).actor
    assert not hasattr(deployed, "teaching_head")
    events = round_events(2)
    inputs = decision_inputs([build_stream(events)], [(0, 1, len(events))])
    assert torch.equal(trainer.actor(inputs), deployed(inputs))
    resumed = HistoryTrainer(cfg, tmp_path / "resume", resume=path)
    second = resumed.update()
    assert second["teaching_coefficient"] == pytest.approx(0.1)
    assert second["teaching_loss"] > 0


def test_grid_resume_adds_heads_without_moving_adam_state(tmp_path):
    cfg = config()
    trainer = HistoryTrainer(cfg, tmp_path / "run")
    assert trainer.update()["minibatches"] > 0
    resumed = HistoryTrainer(cfg, tmp_path / "extended", resume=trainer.save(),
                             resume_overrides={"aux_heads": cfg.aux_heads + ",rank_count,can_beat"})
    old = dict(trainer.actor.named_parameters())
    for name, param in resumed.actor.named_parameters():
        if name not in old:
            assert name.startswith(("rank_count_head.", "can_beat_head."))
            assert param not in resumed.actor_optimizer.state
            continue
        assert torch.equal(param, old[name]), name
        torch.testing.assert_close(resumed.actor_optimizer.state.get(param),
                                   trainer.actor_optimizer.state.get(old[name]), rtol=0, atol=0)
    line = resumed.update()
    assert line["rank_count_loss"] > 0 and line["can_beat_loss"] > 0
    assert line["teaching_coefficient"] == pytest.approx(0.1)
    again = HistoryTrainer(cfg, tmp_path / "again", resume=resumed.save())
    torch.testing.assert_close(again.actor_optimizer.state_dict(),
                               resumed.actor_optimizer.state_dict(), rtol=0, atol=0)


def test_teaching_warmup_skips_empty_updates_and_survives_resume(tmp_path):
    cfg = config(steps_per_update=1, epochs=2, teaching_warmup_updates=4)
    trainer = HistoryTrainer(cfg, tmp_path / "run")
    empty = trainer.update()
    assert empty["update"] == 1 and empty["minibatches"] == 0
    assert empty["teaching_coefficient"] is None
    trainer.config.steps_per_update = 128
    first = trainer.update()
    assert first["minibatches"] >= 2
    assert first["teaching_coefficient"] == pytest.approx(0.025)
    resumed = HistoryTrainer(cfg, tmp_path / "resume", resume=trainer.save())
    assert resumed.update()["teaching_coefficient"] == pytest.approx(0.05)


@pytest.mark.parametrize("trained", [False, True])
def test_teaching_resume_from_legacy_progress(tmp_path, trained):
    cfg = config(steps_per_update=96 if trained else 1)
    trainer = HistoryTrainer(cfg, tmp_path / "run")
    assert bool(trainer.update()["minibatches"]) == trained
    payload = trainer.payload()
    del payload["progress"]["teaching_updates"]
    path = tmp_path / "legacy.pt"
    save_history_checkpoint(path, payload)
    resumed = HistoryTrainer(cfg, tmp_path / "resume", resume=path)
    assert resumed.progress["teaching_updates"] == int(trained)


def test_grid_offline_compare_fits_both_critics(tmp_path):
    checkpoint = HistoryTrainer(config(), tmp_path / "run").save()
    output = tmp_path / "compare.json"
    command = ["compare", "--threads", "1", "--epochs", "1", "--bootstrap", "0",
               "--critic-rank-layers", "1", "--critic-rank-width", "32",
               "--critic-rank-heads", "4", "--output", str(output)]
    for split in ("train", "val", "test"):
        path = str(tmp_path / f"{split}.pkl")
        assert q_offline.main([
            "collect", "--checkpoint", str(checkpoint), "--split", split, "--rounds", "1",
            "--point-rate", "0.25" if split == "test" else "0", "--truth-rollouts", "2",
            "--threads", "1", "--output", path]) == 0
        command.extend(["--" + split, path])
    assert q_offline.main(command) == 0
    assert set(json.loads(output.read_text())["fit"]) == {"checkpoint_v", "mlp_v", "rank_v"}


@torch.no_grad()
def test_legal_hidden_redeal_with_wild_straight_flush():
    engine = gd.Engine()
    actor, critic = fresh_player(config().policy_config(), 7)
    policy = HistoryPolicy(actor)
    original = q_offline.make_deal(random.Random(0), 0.0)
    for transform in (Transform(0), Transform(1), Transform(2, (2, 1, 3, 0))):
        deal = transform.deal(original)
        scores, targets = [], []
        for _ in range(2):
            state = gd.MatchState()
            engine.set_deal(state, deal)
            actions = engine.legal_actions(state)
            assert len(actions) > 500
            assert any(a.type == "StraightFlush" and deal.level * 4 + 1 in a.cards for a in actions)
            inputs = policy.decision_inputs(engine, state, actions)
            hidden = torch.as_tensor(q_offline.hidden_counts(state, state.to_move))[None]
            critic(inputs.obs, hidden, targets=targets)
            scores.append(actor(inputs))
            hands = deal.hands
            i, j = (deal.leader + 1) % 4, (deal.leader + 2) % 4
            hands[i], hands[j] = hands[j], hands[i]
            deal.hands = hands
        assert torch.isfinite(scores[0]).all() and torch.equal(*scores)
        assert not torch.equal(*targets)
