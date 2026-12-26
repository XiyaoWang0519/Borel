"""Opaque FP32 Triton launches for full-graph learner capture.

Keep launch decisions (device limits, tiling and scratch budgets) at runtime.
Expose softmax statistics as non-differentiable outputs for AOTAutograd.
Only the real kernels import Triton, so fake forward/backward work on CPU.
"""
import torch
from torch import Tensor
from torch.library import custom_op


def _setup(ctx, inputs, output):
    # All three schemas put optional tensors before scalar launch options.
    n = next(i for i, x in enumerate(inputs) if x is not None and not isinstance(x, Tensor))
    ctx.save_for_backward(*inputs[:n], *output)
    ctx.options = inputs[n:]
    ctx.mark_non_differentiable(output[1])


def _qkv_meta(q, k, v, *args):
    return q.new_empty(q.shape), k.new_empty(k.shape), v.new_empty(v.shape)


@custom_op("guanzero::router", mutates_args=())
def router(q: Tensor, k: Tensor, v: Tensor, offsets: Tensor, rows: Tensor,
           tiled: bool, partials: bool) -> tuple[Tensor, Tensor]:
    from train.history_candidate_router_kernel import _launch_feedback_fwd, _launch_report_fwd

    launch = _launch_report_fwd if q.ndim == 4 else _launch_feedback_fwd
    return launch(q, k, v, offsets, True, rows if tiled else None)


@router.register_fake
def _router_fake(q, k, v, offsets, rows, tiled, partials):
    return q.new_empty(q.shape), q.new_empty(q.shape[:-1])


@custom_op("guanzero::router_backward", mutates_args=())
def router_backward(q: Tensor, k: Tensor, v: Tensor, offsets: Tensor, rows: Tensor,
                    out: Tensor, lse: Tensor, grad: Tensor,
                    partials: bool) -> tuple[Tensor, Tensor, Tensor]:
    from train.history_candidate_router_kernel import (
        _backward_rows, _launch_feedback_bwd, _launch_report_bwd, _prep_3d, _prep_4d)

    if q.ndim == 4:
        q, *sq = _prep_4d(q)
        k, *sk = _prep_3d(k)
        v, *sv = _prep_3d(v)
        launch, board, candidates = _launch_report_bwd, q, k
    else:
        q, *sq = _prep_3d(q)
        k, *sk = _prep_4d(k)
        v, *sv = _prep_4d(v)
        launch, board, candidates = _launch_feedback_bwd, k, q
    backward_rows = _backward_rows(rows if partials else None, board, candidates)
    return launch(q, k, v, out, lse, offsets, backward_rows, grad, (*sq, *sk, *sv), False)


router_backward.register_fake(_qkv_meta)


def _router_grad(ctx, grad, _):
    return *router_backward(*ctx.saved_tensors, grad, ctx.options[1]), None, None, None, None


router.register_autograd(_router_grad, setup_context=_setup)


@custom_op("guanzero::grid", mutates_args=())
def grid(q: Tensor, k: Tensor, v: Tensor, pos: Tensor, match: Tensor, prefix: Tensor,
         seat: Tensor, offsets: Tensor, decisions: Tensor, review: bool, four_warps: bool,
         partials: bool, shared: bool) -> tuple[Tensor, Tensor]:
    from train.history_grid_kernel import _forward
    return _forward(q, k, v, pos, match, prefix, seat, review, True, four_warps, shared)


@grid.register_fake
def _grid_fake(q, k, v, pos, match, prefix, seat, offsets, decisions, review, four_warps,
               partials, shared):
    shape = (*q.shape[:2], 4, q.size(-1)) if review else q.shape
    return q.new_empty(shape), q.new_empty(shape[:-1])


@custom_op("guanzero::grid_backward", mutates_args=())
def grid_backward(q: Tensor, k: Tensor, v: Tensor, pos: Tensor, match: Tensor, prefix: Tensor,
                  seat: Tensor, offsets: Tensor, decisions: Tensor, out: Tensor, lse: Tensor,
                  grad: Tensor, review: bool, four_warps: bool,
                  partials: bool) -> tuple[Tensor, Tensor, Tensor]:
    from train.history_grid_kernel import _backward, _use_review_partials
    tensors = q, k, v, pos, match, prefix, seat, offsets, decisions, out, lse
    split = partials and _use_review_partials(len(q), k.size(1), k.size(-1), review)
    return _backward(tensors, grad, review, four_warps, split)


grid_backward.register_fake(_qkv_meta)


def _grid_grad(ctx, grad, _):
    return *grid_backward(*ctx.saved_tensors, grad, *ctx.options[:3]), *(None,) * 10


grid.register_autograd(_grid_grad, setup_context=_setup)


@custom_op("guanzero::tiled", mutates_args=())
def tiled(q: Tensor, k: Tensor, v: Tensor, mask: Tensor, starts: Tensor | None,
          counts: Tensor | None, visible: Tensor | None, length: int, board: int,
          balance: bool, bf16: bool) -> tuple[Tensor, Tensor]:
    from train.common.masked_attention import _launch
    out, stats = q.new_empty(q.shape), q.new_empty(*q.shape[:-1], 2)
    _launch((q, k, v, mask, starts, counts, visible, out, stats), length, board, balance, bf16)
    return out, stats


@tiled.register_fake
def _tiled_fake(q, k, v, *args):
    return q.new_empty(q.shape), q.new_empty(*q.shape[:-1], 2)


@custom_op("guanzero::tiled_backward", mutates_args=())
def tiled_backward(q: Tensor, k: Tensor, v: Tensor, mask: Tensor, starts: Tensor | None,
                   counts: Tensor | None, visible: Tensor | None, out: Tensor, stats: Tensor,
                   grad: Tensor, length: int, board: int, balance: bool, bf16: bool,
                   bias_grad: bool) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    from train.common.masked_attention import _launch
    db = q.new_empty(mask.shape if bias_grad else (0,))
    tensors = q, k, v, mask, starts, counts, visible, out, stats
    return *_launch(tensors, length, board, balance, bf16, grad, db if bias_grad else None), db


@tiled_backward.register_fake
def _tiled_backward_fake(q, k, v, mask, *args):
    return *_qkv_meta(q, k, v), q.new_empty(mask.shape if args[-1] else (0,))


def _tiled_grad(ctx, grad, _):
    bias_grad = ctx.needs_input_grad[3]
    dq, dk, dv, db = tiled_backward(*ctx.saved_tensors, grad, *ctx.options, bias_grad)
    return dq, dk, dv, db if bias_grad else None, *(None,) * 7


tiled.register_autograd(_tiled_grad, setup_context=_setup)
