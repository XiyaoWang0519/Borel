"""Factorized candidate scorer first layer, auxiliary zero-bridge cleanup,
and resumed Adam step placement on CPU."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import torch

import tests.test_history_large_trunk as large_trunk
import tests.test_history_snapshot_batch as snapshot_batch
from train.history_config import build_parser, config_from_args, parse_resume_overrides
from train.history_model import (HistoryPolicyConfig, RESPONSE_CLASSES, config_record,
                                 fresh_player)
from train.history_ppo import (HistoryPPOConfig, HistoryTrainer, _move_optimizer_steps_to_cpu)
from train.history_snapshot_batch import SnapshotHeads, merged_log_probs

SMALL_DECODER = dict(large_trunk.SMALL, **large_trunk.HEADS)


def _sample_inputs(tmp_path, **overrides):
    cfg = HistoryPPOConfig(**{
        **dict(SMALL_DECODER, num_envs=3, steps_per_update=90, seed=11, torch_threads=1,
               minibatch_matches=2, snapshot_updates=1, snapshot_probability=1.0,
               epochs=1, updates=1),
        **overrides,
    })
    trainer = HistoryTrainer(cfg, tmp_path)
    trainer.collect()
    rows = np.arange(0, min(len(trainer.buffer), 48))
    inputs, _ = trainer.buffer.decision_inputs(rows, trainer.store, trainer.device)
    return trainer, inputs


@pytest.mark.parametrize("candidate_afterstate,candidate_context,hidden_norm,negative_slope", [
    (False, False, False, 0.0),
    (True, False, False, 0.0),
    (False, True, False, 0.0),
    (True, True, True, 0.01),
])
@pytest.mark.parametrize("response_mode,use_chosen_rows,with_lead", [
    ("none", False, False),
    ("auxiliary", False, False),
    ("auxiliary", True, False),
    ("auxiliary", True, True),
    ("auxiliary", False, True),
])
def test_factor_scorer_input_matches_reference_forward_and_gradients(
    tmp_path, candidate_afterstate, candidate_context, hidden_norm, negative_slope,
    response_mode, use_chosen_rows, with_lead,
):
    aux_heads = "lead" if with_lead else ""
    trainer, inputs = _sample_inputs(
        tmp_path,
        candidate_afterstate=candidate_afterstate,
        candidate_context=candidate_context,
        hidden_norm=hidden_norm,
        negative_slope=negative_slope,
        response_mode=response_mode,
        aux_heads=aux_heads,
    )
    ref_actor = copy.deepcopy(trainer.actor).train()
    fast_actor = copy.deepcopy(trainer.actor).train()
    ref_actor.factor_scorer_input = False
    fast_actor.factor_scorer_input = True

    chosen_idx = inputs.offsets[:-1]  # one valid candidate per decision
    other_idx = torch.clamp(inputs.offsets[:-1] + 1, max=len(inputs.cand) - 1)
    response_rows = chosen_idx if (response_mode == "auxiliary" and use_chosen_rows) else None
    lead_rows = chosen_idx if with_lead else None

    def run(actor, *, resp_rows, ld_rows):
        actor.zero_grad(set_to_none=True)
        encoded = actor.encode_batch(inputs.streams)
        state = actor.decision_states(encoded, inputs)
        lead_out: list[torch.Tensor] = []
        logits, response = actor.candidate_outputs(
            state, inputs.cand, inputs.offsets, rows=inputs.rows, obs=inputs.obs,
            predict=(response_mode == "auxiliary"),
            response_rows=resp_rows,
            lead_rows=ld_rows,
            lead_out=lead_out if with_lead else None,
        )
        loss = (logits ** 2).mean()
        if response is not None:
            loss = loss + 0.3 * (response ** 2).mean()
        if lead_out:
            loss = loss + 0.2 * (lead_out[0] ** 2).mean()
        loss.backward()
        grads = {name: (None if p.grad is None else p.grad.detach().clone())
                 for name, p in actor.named_parameters()}
        return logits.detach(), (None if response is None else response.detach()), (
            lead_out[0].detach() if lead_out else None), grads

    ref_logits, ref_resp, ref_lead, ref_grads = run(
        ref_actor, resp_rows=response_rows, ld_rows=lead_rows)
    fast_logits, fast_resp, fast_lead, fast_grads = run(
        fast_actor, resp_rows=response_rows, ld_rows=lead_rows)

    torch.testing.assert_close(fast_logits, ref_logits, rtol=1e-4, atol=2e-5)
    if ref_resp is not None:
        # Over every candidate the response head's first layer is split like the
        # scorer's, so it gets the scorer's tolerance; chosen rows are unsplit.
        tolerance = (dict(rtol=1e-4, atol=2e-5) if response_rows is None
                     else dict(rtol=1e-5, atol=1e-6))
        torch.testing.assert_close(fast_resp, ref_resp, **tolerance)
    if ref_lead is not None:
        torch.testing.assert_close(fast_lead, ref_lead, rtol=1e-5, atol=1e-6)
    for name in ref_grads:
        assert (ref_grads[name] is None) == (fast_grads[name] is None), name
        if ref_grads[name] is not None:
            torch.testing.assert_close(fast_grads[name], ref_grads[name], rtol=1e-4, atol=2e-5)
    if response_mode == "auxiliary":
        # Auxiliary mode keeps an exact-zero gradient on response_bridge.weight
        # without running a full-candidate all-zero matmul.
        for grads in (ref_grads, fast_grads):
            assert grads["response_bridge.weight"] is not None
            assert torch.equal(grads["response_bridge.weight"],
                               torch.zeros_like(grads["response_bridge.weight"]))

    # Also verify distinct response_rows vs lead_rows do not alias chosen_fused.
    if response_mode == "auxiliary" and use_chosen_rows and with_lead:
        r2, resp2, lead2, _ = run(ref_actor, resp_rows=other_idx, ld_rows=chosen_idx)
        f2, fresp2, flead2, _ = run(fast_actor, resp_rows=other_idx, ld_rows=chosen_idx)
        torch.testing.assert_close(f2, r2, rtol=1e-4, atol=2e-5)
        torch.testing.assert_close(fresp2, resp2, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(flead2, lead2, rtol=1e-5, atol=1e-6)


def test_factor_scorer_input_rejects_explicit_and_handles_empty_candidates():
    with pytest.raises(ValueError, match="explicit"):
        HistoryPPOConfig(factor_scorer_input=True, response_mode="explicit")
    explicit_actor, _ = fresh_player(
        HistoryPolicyConfig(width=16, layers=1, heads=2, response_mode="explicit"), 3)
    explicit_actor.factor_scorer_input = True
    state = torch.zeros(1, explicit_actor.config.state_width)
    cand = torch.zeros(2, explicit_actor.config.act_dim, dtype=torch.uint8)
    offsets = torch.tensor([0, 2], dtype=torch.long)
    with pytest.raises(ValueError, match="explicit"):
        explicit_actor.candidate_outputs(state, cand, offsets)

    aux_actor, _ = fresh_player(
        HistoryPolicyConfig(width=16, layers=1, heads=2, response_mode="auxiliary",
                            candidate_context=True, hidden_norm=True), 5)
    aux_actor.factor_scorer_input = True
    empty_state = torch.zeros(1, aux_actor.config.state_width, requires_grad=True)
    empty_cand = torch.zeros(0, aux_actor.config.act_dim, dtype=torch.uint8)
    empty_offsets = torch.tensor([0, 0], dtype=torch.long)
    logits, resp = aux_actor.candidate_outputs(empty_state, empty_cand, empty_offsets, predict=True)
    assert logits.shape == (0,) and resp.shape == (0, RESPONSE_CLASSES)
    (logits.sum() + resp.sum()).backward()
    assert aux_actor.response_bridge.weight.grad is not None
    assert torch.equal(aux_actor.response_bridge.weight.grad,
                       torch.zeros_like(aux_actor.response_bridge.weight))


@pytest.mark.parametrize("candidate_context,hidden_norm,negative_slope", [
    (False, False, 0.0),
    (True, False, 0.0),
    (True, True, 0.01),
])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))])
def test_merged_snapshot_factor_scorer_matches_reference(
    candidate_context, hidden_norm, negative_slope, device,
):
    from train.history_decoder import extract_stream_pos
    from train.history_model import StreamBatch
    step = snapshot_batch._DecoderStep(snapshot_batch.SPECS["mixed"], seed=19,
                                       zero_prefix_rows=(0, 3))
    idents = sorted({i for i, _, _ in snapshot_batch.SPECS["mixed"]})
    cfg = HistoryPolicyConfig(
        width=32, layers=1, heads=4, max_rounds=8,
        private_decoder_layers=3, private_query_slots=4,
        private_hidden=48, private_layers=2, trunk_hidden=64,
        private_obs_mode="card_counter_tribute",
        candidate_afterstate=True, candidate_context=candidate_context,
        hidden_norm=hidden_norm, negative_slope=negative_slope,
    )
    policies = {i: fresh_player(cfg, 100 + i)[0].to(device).eval() for i in idents}
    heads = SnapshotHeads(capacity=len(idents))
    groups = step.groups()
    slots = [heads.slot(g.identity, policies[g.identity]) for g in groups]
    layout = snapshot_batch.merged_layout(
        groups, slots, step.prefix, step.obs, step.seat, step.cand,
        step.offsets, step.counts, step.env_id, step.match_id,
    )
    fields = dict(zip(snapshot_batch.LAYOUT_FIELDS,
                      (torch.as_tensor(a, device=device) for a in layout.arrays)))
    round_rows, stream_pad = snapshot_batch.decoder_extra_arrays(layout, slots, step.round_index)
    fields["round_index"] = torch.as_tensor(round_rows, device=device)
    fields["stream_pad"] = torch.as_tensor(stream_pad, device=device)
    memory = torch.zeros(layout.streams, layout.length, cfg.width, device=device)
    pos_seat = torch.zeros((layout.streams, layout.length), dtype=torch.uint8, device=device)
    pos_round = torch.zeros((layout.streams, layout.length), dtype=torch.uint8, device=device)
    with torch.no_grad():
        for group, (first, last) in zip(groups, layout.group_streams):
            sb = StreamBatch.from_streams(group.streams, device)
            encoded = policies[group.identity].encode_batch(sb)
            span = min(layout.length, encoded.shape[1])
            memory[first:last, :span] = encoded[:, :span]
            ps, pr = extract_stream_pos(sb, encoded.shape[1], cfg.max_rounds, memory.device)
            pos_seat[first:last, :span] = ps[:, :span].to(torch.uint8)
            pos_round[first:last, :span] = pr[:, :span].to(torch.uint8)
        plain = merged_log_probs(
            heads, layout, fields, memory, pos_seat=pos_seat, pos_round=pos_round,
            group_slots=slots, compact_kv=True, factor_scorer_input=False,
        )
        factored = merged_log_probs(
            heads, layout, fields, memory, pos_seat=pos_seat, pos_round=pos_round,
            group_slots=slots, compact_kv=True, factor_scorer_input=True,
        )
        reference = torch.cat([
            policies[g.identity].candidate_log_probs(step.inputs_with_round(g, device))
            for g in groups
        ])
    torch.testing.assert_close(factored, plain, rtol=1e-4, atol=2e-5)
    torch.testing.assert_close(factored, reference, rtol=1e-4, atol=2e-5)


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))])
def test_factor_scorer_cli_resume_manifest_and_rollout_recompute(tmp_path, device):
    args = build_parser().parse_args(["--output", str(tmp_path / "cli"), "--factor-scorer-input"])
    assert config_from_args(args).factor_scorer_input is True
    assert config_from_args(build_parser().parse_args(["--output", "x"])).factor_scorer_input is False

    base = HistoryPPOConfig(
        width=32, heads=2, layers=1, private_decoder_layers=3, private_query_slots=4,
        private_hidden=64, private_layers=3, trunk_hidden=96,
        private_obs_mode="card_counter_tribute",
        candidate_afterstate=True, candidate_context=True,
        hidden_norm=True, negative_slope=0.01, response_mode="auxiliary",
        learner_chosen_response=True, aux_heads="lead",
        rollout_kv_cache=True, rollout_paged_cache=True, rollout_page_span=True,
        batch_snapshot_policies=True, batch_snapshot_encoder=True,
        rollout_batched_attention=True, rollout_wide_projection=True,
        rollout_decoder_kv_cache=True, rollout_compact_snapshot_kv=True,
        num_envs=4, steps_per_update=80, epochs=1, minibatch_matches=2,
        snapshot_updates=1, snapshot_probability=1.0, seed=13, updates=1,
    )
    first = HistoryTrainer(base, tmp_path / "origin", device=device)
    first._snapshot_population()
    first.update()
    ckpt = first.save()
    saved_model_cfg = torch.load(ckpt, map_location="cpu", weights_only=False)["model_config"]
    assert "factor_scorer_input" not in saved_model_cfg

    overrides = parse_resume_overrides(["factor_scorer_input=true"])
    resumed = HistoryTrainer(HistoryPPOConfig(updates=2), tmp_path / "resumed", device=device,
                             resume=ckpt, resume_overrides=overrides)
    assert resumed.config.factor_scorer_input is True
    assert resumed.actor.factor_scorer_input is True
    assert resumed.rollout_actor.factor_scorer_input is True
    assert resumed.collector.factor_scorer_input is True
    assert config_record(resumed.actor.config) == saved_model_cfg
    manifest = json.loads((tmp_path / "resumed" / "manifest.json").read_text())
    assert manifest["inference"]["factor_scorer_input"] is True

    resumed.collect()
    data = resumed.buffer.compact()
    rows = np.arange(0, len(data["logp"]), 5)
    with torch.no_grad():
        recomputed, _ = resumed.recompute_log_probs(rows)
    np.testing.assert_allclose(recomputed.cpu().numpy(), data["logp"][rows], rtol=0, atol=1e-4)
    line = resumed.update()
    assert np.isfinite(line["actor_grad_norm"]) and line["actor_grad_norm"] > 0


def test_move_optimizer_steps_to_cpu_unit_behavior():
    class _FakeCudaStep(torch.Tensor):
        """Tensor wrapper reporting a non-CPU device so CPU hosts exercise the branch."""

        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        @property
        def device(self):
            return torch.device("meta")

        def cpu(self):
            return torch.tensor(float(self.item()), dtype=self.dtype)

    param = torch.nn.Parameter(torch.randn(4))
    opt = torch.optim.Adam([param], lr=1e-3)
    opt.state[param] = {"step": _FakeCudaStep(torch.tensor(5.0)),
                        "exp_avg": torch.zeros(4), "exp_avg_sq": torch.zeros(4)}
    assert opt.state[param]["step"].device.type != "cpu"
    _move_optimizer_steps_to_cpu(opt)
    assert opt.state[param]["step"].device.type == "cpu"
    assert float(opt.state[param]["step"].item()) == 5.0

    # Capturable/fused optimizers keep their device step tensors intact.
    opt_cap = torch.optim.Adam([param], lr=1e-3, capturable=True)
    fake_step = _FakeCudaStep(torch.tensor(7.0))
    opt_cap.state[param] = {"step": fake_step}
    _move_optimizer_steps_to_cpu(opt_cap)
    assert opt_cap.state[param]["step"] is fake_step


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))])
def test_resumed_optimizers_keep_steps_on_cpu_across_all_load_paths(tmp_path, device, monkeypatch):
    import train.history_ppo as history_ppo
    cfg = HistoryPPOConfig(width=16, layers=1, heads=2, num_envs=4, steps_per_update=120,
                           epochs=1, minibatch_matches=1, snapshot_updates=1, seed=7, updates=2)
    origin = HistoryTrainer(cfg, tmp_path / "origin", device=device)
    line0 = origin.update()
    assert line0["minibatches"] > 0
    ckpt = origin.save()

    called = []
    orig_move = history_ppo._move_optimizer_steps_to_cpu

    def spy(optimizer):
        called.append(len(optimizer.state))
        return orig_move(optimizer)

    monkeypatch.setattr(history_ppo, "_move_optimizer_steps_to_cpu", spy)

    def assert_all_steps_cpu(trainer):
        for opt in (trainer.actor_optimizer, trainer.critic_optimizer):
            assert opt.state, "expected populated Adam state after update()"
            for state in opt.state.values():
                step = state.get("step")
                assert isinstance(step, torch.Tensor) and step.device.type == "cpu"

    # 1. Standard resume.
    resumed = HistoryTrainer(HistoryPPOConfig(updates=3), tmp_path / "resume",
                             device=device, resume=ckpt)
    assert_all_steps_cpu(resumed)
    assert len(called) == 2 and all(n > 0 for n in called)

    # 2. Extended actor resume (adding an auxiliary head exercises load_extended_optimizers).
    called.clear()
    extended = HistoryTrainer(HistoryPPOConfig(updates=3), tmp_path / "extended", device=device,
                              resume=ckpt, resume_overrides={"aux_heads": "outcome"})
    assert_all_steps_cpu(extended)
    assert len(called) == 2 and all(n > 0 for n in called)

    # 3. init_checkpoint (exercises load_init_optimizers).
    called.clear()
    inited = HistoryTrainer(
        HistoryPPOConfig(width=16, layers=1, heads=2, num_envs=4, steps_per_update=120,
                         epochs=1, minibatch_matches=1, snapshot_updates=1, seed=7, updates=2,
                         init_checkpoint=str(ckpt)),
        tmp_path / "inited", device=device,
    )
    assert_all_steps_cpu(inited)
    assert len(called) == 2 and all(n > 0 for n in called)

    # Resumed update produces valid finite steps without error.
    line = resumed.update()
    assert np.isfinite(line["actor_grad_norm"]) and line["actor_grad_norm"] > 0
