"""Replay the two trainer-owned fused Adam steps within a single learn().

Only the optimizer kernels are captured. Gradients have already been reduced,
clipped and checked on the host. The first real step initializes state eagerly.
Parameter and optimizer storage must stay fixed from capture to last replay.
"""
from __future__ import annotations

import torch
from torch.optim import optimizer as _optim


class AdamStepGraph:
    """Scoped to one update. No graph or gradient references enter a checkpoint."""

    def __init__(self, actor: torch.optim.Adam, critic: torch.optim.Adam, *,
                 fixed_grads: bool) -> None:
        self.optimizers = (actor, critic)
        self.fixed_grads = fixed_grads
        self.graph: torch.cuda.CUDAGraph | None = None
        self.replays = 0
        self.warm = False
        self.disabled = False
        self.groups = [group for opt in self.optimizers for group in opt.param_groups]
        self.options = [{k: v for k, v in group.items() if k != "params"} for group in self.groups]
        self.params = [p for group in self.groups for p in group["params"]]
        self.device = self.params[0].device
        self.states = [opt.state for opt in self.optimizers]
        self.active: list[torch.Tensor] = []
        self.inputs: list[torch.Tensor] = []
        self.mask: list[bool] = []

    def _unchanged(self) -> bool:
        # Hooks may replace inputs, change state or inspect each real step.
        if _optim._global_optimizer_pre_hooks or _optim._global_optimizer_post_hooks:
            return False
        for opt, state in zip(self.optimizers, self.states):
            if (type(opt) is not torch.optim.Adam or opt.state is not state
                    or opt._optimizer_step_pre_hooks or opt._optimizer_step_post_hooks
                    or "step" in vars(opt) or hasattr(opt, "grad_scale") or hasattr(opt, "found_inf")):
                return False
        groups = [group for opt in self.optimizers for group in opt.param_groups]
        if len(groups) != len(self.groups):
            return False
        for new, old, options in zip(groups, self.groups, self.options):
            if (new is not old or not old["fused"] or old["capturable"] or old["differentiable"]
                    or old["amsgrad"] or not isinstance(old["lr"], float)
                    or {k: v for k, v in new.items() if k != "params"} != options):
                return False
        params = [p for group in groups for p in group["params"]]
        return len(params) == len(self.params) and all(a is b for a, b in zip(params, self.params))

    def _capture(self, grads: list[torch.Tensor | None]) -> bool | None:
        self.mask = [g is not None for g in grads]
        self.active.clear()
        for opt in self.optimizers:
            for group in opt.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = opt.state.get(p)
                    if not state:
                        return None  # First use of a previously inactive parameter.
                    if (p.dtype != torch.float32 or p.device != self.device
                            or p.grad.layout != torch.strided or p.grad.requires_grad
                            or any(state[k].device != self.device or state[k].dtype != torch.float32
                                   for k in ("step", "exp_avg", "exp_avg_sq"))):
                        return False
                    self.active.append(p)
        if not self.active:
            return None
        # IPC reductions overwrite the same views each time. Otherwise keep
        # private inputs, since zero_grad(set_to_none=True) replaces p.grad.
        original = [p.grad for p in self.active]
        self.inputs = original if self.fixed_grads else [torch.empty_like(g) for g in original]
        self.stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            self.graph = torch.cuda.CUDAGraph()
            for p, grad in zip(self.active, self.inputs):
                p.grad = grad
            for group in self.groups:
                group["capturable"] = True
            try:
                self.graph.capture_begin()
                try:
                    for opt in self.optimizers:
                        opt.step()
                finally:
                    self.graph.capture_end()
            finally:
                for group in self.groups:
                    group["capturable"] = False
                for p, grad in zip(self.active, original):
                    p.grad = grad
        current.wait_stream(self.stream)
        return True

    def _replay(self) -> bool | None:
        """True for one replay, None for one eager pair, False to stop using the graph."""
        if self.device.type != "cuda" or not self._unchanged():
            return False
        grads = [p.grad for p in self.params]
        if self.graph is None:
            ready = self._capture(grads)
            if not ready:
                return ready
        # Missing gradients skip Adam's moment and step updates. A zero
        # gradient would be different. Use eager calls on this minibatch.
        if self.mask != [g is not None for g in grads]:
            return None
        present = [g for g in grads if g is not None]
        if self.fixed_grads:
            if any(a is not b for a, b in zip(present, self.inputs)):
                return False
        else:
            if any(g.layout != torch.strided or g.requires_grad for g in present):
                return False
            torch._foreach_copy_(self.inputs, present)
        assert self.graph is not None
        self.graph.replay()
        self.replays += 1
        return True

    def step(self) -> None:
        if self.warm and not self.disabled:
            replayed = self._replay()
            if replayed:
                return
            self.disabled = replayed is False
        for opt in self.optimizers:
            opt.step()
        self.warm = True
