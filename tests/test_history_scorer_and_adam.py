"""Factorized candidate scorer first layer, auxiliary zero-bridge cleanup,
and resumed Adam step placement on CPU."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

import tests.test_history_large_trunk as large_trunk
from train.history_ppo import (HistoryPPOConfig, HistoryTrainer, _move_optimizer_steps_to_cpu)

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
    (True, True, True, 0.01),
])
@pytest.mark.parametrize("response_mode,use_chosen_rows,with_lead", [
    ("auxiliary", True, True),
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
