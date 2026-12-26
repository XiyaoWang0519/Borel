"""Candidate router over real candidates and slot-padded snapshot decisions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from train.common import precision
from train.history_activation import activate
from train.history_candidate_router import feedback_attention, report_attention, require_router_triton
from train.history_snapshot_layout import _pad
from train.history_transfers import upload_arrays

if TYPE_CHECKING:
    from train.history_snapshot_layout import MergedLayout
    from train.history_snapshot_weights import SnapshotHeads


@dataclass(frozen=True)
class _CandBucket:
    """One candidate-linear execution bucket over non-empty snapshot identities."""
    slots: tuple[int, ...]
    width: int
    slices: tuple[tuple[int, int], ...]
    slot_tensor: Tensor | None = None
    src: Tensor | None = None
    dst: Tensor | None = None

    @property
    def single(self) -> bool:
        return len(self.slots) == 1

    @property
    def padded_rows(self) -> int:
        return len(self.slots) * self.width


def _plan_candidate_buckets(slots_seq: Sequence[int],
                            group_cands: Sequence[tuple[int, int]],
                            device: torch.device,
                            launch_penalty: int = 64) -> list[_CandBucket]:
    """Partition active identities into length-sorted candidate buckets.

    Uses exact 1D dynamic programming over the active identities (typically <= 20)
    to minimize ``sum(B_k * max_k + launch_penalty)``: balanced identities collapse
    into one ``baddbmm``, while long-tail outliers isolate into their own single-
    identity buckets with zero padding.
    """
    items = [(int(slot), begin, end, end - begin)
             for slot, (begin, end) in zip(slots_seq, group_cands) if end > begin]
    if not items:
        return []
    ordered = sorted(items, key=lambda it: it[3])
    k = len(ordered)
    dp = [0] + [1 << 60] * k
    prev = [0] * (k + 1)
    for end_i in range(1, k + 1):
        max_c = ordered[end_i - 1][3]
        for start_i in range(end_i):
            cost = dp[start_i] + (end_i - start_i) * max_c + launch_penalty
            if cost < dp[end_i]:
                dp[end_i] = cost
                prev[end_i] = start_i
    ranges: list[tuple[int, int]] = []
    cur = k
    while cur > 0:
        ranges.append((prev[cur], cur))
        cur = prev[cur]
    ranges.reverse()

    buckets: list[_CandBucket] = []
    for a, b in ranges:
        part = ordered[a:b]
        slot_tuple = tuple(it[0] for it in part)
        slice_tuple = tuple((it[1], it[2]) for it in part)
        width = part[-1][3]
        if len(part) == 1:
            buckets.append(_CandBucket(slot_tuple, width, slice_tuple))
        else:
            src_np = np.concatenate([np.arange(lo, hi, dtype=np.int64) for lo, hi in slice_tuple])
            dst_np = np.concatenate([np.arange(idx * width, idx * width + (hi - lo), dtype=np.int64)
                                     for idx, (lo, hi) in enumerate(slice_tuple)])
            indices = upload_arrays((np.asarray(slot_tuple, np.int64), src_np, dst_np), device)
            buckets.append(_CandBucket(slot_tuple, width, slice_tuple, *indices))
    return buckets


def _merged_candidate_router(
    heads: SnapshotHeads,
    layout: MergedLayout,
    fields: dict[str, Tensor],
    state: Tensor,
    actions: Tensor,
    group_slots: Sequence[int] | None,
    *,
    use_triton: bool = False,
    cand_addon: Tensor | None = None,
    exchange=None,
) -> Tensor:
    """Batched unpadded snapshot router forward over stacked ``SnapshotHeads`` weights.

    Board-side layers run once over ``[S, M * slots, D]``; candidate LayerNorms and
    gates run once over all real candidates; report and feedback cross-attention run
    once across all identities with zero candidate padding; candidate linear layers
    use bounded-padding length buckets (1–3 ``baddbmm`` calls instead of one Python
    loop per identity).
    """
    tensors, cfg = heads.by_span[layout.slots], heads.config
    S, M = layout.slots, layout.rows_per_slot
    rows = len(layout.rows)
    total_cands = actions.shape[0]
    if total_cands == 0 or rows == 0:
        return state.new_empty(0)
    D = cfg.candidate_router_width
    H = cfg.candidate_router_heads
    B_slots = cfg.candidate_router_slots
    R = cfg.candidate_router_rounds
    d = D // H
    scale = d ** -0.5
    slope = cfg.negative_slope
    eps = heads.eps
    if use_triton:
        require_router_triton(state.device, state.dtype, B_slots, d)

    row_pad = fields["row_pad"]
    cand_row = fields["cand_row"]
    row_slots = row_pad // M
    cand_slots = row_slots[cand_row]
    slots_seq = (group_slots if group_slots is not None else
                 [int((row_pad[begin] // M).item()) for begin, _ in layout.group_rows])
    buckets = _plan_candidate_buckets(slots_seq, layout.group_cands, actions.device)
    if not buckets:
        return state.new_empty(0)
    # Candidates are in row order. Avoid a CUDA sync for bincount's output size.
    cand_offsets = (torch.searchsorted(cand_row, torch.arange(rows + 1, device=cand_row.device))
                    if use_triton else None)

    def board_linear(x_b: Tensor, name: str) -> Tensor:
        w = tensors[f"cr.{name}.weight"].transpose(-2, -1)
        b = tensors[f"cr.{name}.bias"].unsqueeze(1)
        return precision.baddbmm(b, x_b, w)

    def board_norm(x_b: Tensor, name: str) -> Tensor:
        w = tensors[f"cr.{name}.weight"]
        b = tensors[f"cr.{name}.bias"]
        dim = w.shape[-1]
        shape = (S, *([1] * (x_b.ndim - 2)), dim)
        return torch.addcmul(b.view(shape), F.layer_norm(x_b, (dim,), eps=eps), w.view(shape))

    def cand_norm(x_c: Tensor, name: str) -> Tensor:
        w = tensors[f"cr.{name}.weight"].index_select(0, cand_slots)
        b = tensors[f"cr.{name}.bias"].index_select(0, cand_slots)
        dim = w.shape[-1]
        if x_c.ndim == 3:
            w = w[:, None, :]
            b = b[:, None, :]
        return torch.addcmul(b, F.layer_norm(x_c, (dim,), eps=eps), w)

    def cand_linear(x_c: Tensor, name: str) -> Tensor:
        w_all = tensors[f"cr.{name}.weight"]
        b_all = tensors[f"cr.{name}.bias"]
        out_dim = b_all.shape[-1]
        if len(buckets) == 1 and buckets[0].single:
            slot = buckets[0].slots[0]
            lo, hi = buckets[0].slices[0]
            return precision.addmm(b_all[slot], x_c[lo:hi], w_all[slot].t())
        out = x_c.new_empty((total_cands, out_dim))
        in_dim = x_c.shape[-1]
        for bk in buckets:
            if bk.single:
                slot = bk.slots[0]
                lo, hi = bk.slices[0]
                out[lo:hi] = precision.addmm(b_all[slot], x_c[lo:hi], w_all[slot].t())
            else:
                assert bk.slot_tensor is not None and bk.src is not None and bk.dst is not None
                B = len(bk.slots)
                buf = x_c.new_zeros((B * bk.width, in_dim))
                buf.index_copy_(0, bk.dst, x_c.index_select(0, bk.src))
                y = precision.baddbmm(b_all[bk.slot_tensor, None, :], buf.view(B, bk.width, in_dim),
                                  w_all[bk.slot_tensor].transpose(-2, -1))
                out.index_copy_(0, bk.src, y.flatten(0, 1).index_select(0, bk.dst))
        return out

    def cand_mlp2(x_c: Tensor, first: str, second: str) -> Tensor:
        w0_all, b0_all = tensors[f"cr.{first}.weight"], tensors[f"cr.{first}.bias"]
        w1_all, b1_all = tensors[f"cr.{second}.weight"], tensors[f"cr.{second}.bias"]
        out_dim = b1_all.shape[-1]
        if precision.current().fp8_ffn and "cand_ffn" in first:
            return precision.group_ffn(x_c, slots_seq, layout.group_cands, slope,
                                       w0_all, b0_all, w1_all, b1_all)
        if len(buckets) == 1 and buckets[0].single:
            slot = buckets[0].slots[0]
            lo, hi = buckets[0].slices[0]
            h = activate(precision.addmm(b0_all[slot], x_c[lo:hi], w0_all[slot].t()), slope)
            return precision.addmm(b1_all[slot], h, w1_all[slot].t())
        out = x_c.new_empty((total_cands, out_dim))
        in_dim = x_c.shape[-1]
        for bk in buckets:
            if bk.single:
                slot = bk.slots[0]
                lo, hi = bk.slices[0]
                h = activate(precision.addmm(b0_all[slot], x_c[lo:hi], w0_all[slot].t()), slope)
                out[lo:hi] = precision.addmm(b1_all[slot], h, w1_all[slot].t())
            else:
                assert bk.slot_tensor is not None and bk.src is not None and bk.dst is not None
                B = len(bk.slots)
                buf = x_c.new_zeros((B * bk.width, in_dim))
                buf.index_copy_(0, bk.dst, x_c.index_select(0, bk.src))
                h = activate(precision.baddbmm(b0_all[bk.slot_tensor, None, :],
                                           buf.view(B, bk.width, in_dim),
                                           w0_all[bk.slot_tensor].transpose(-2, -1)), slope)
                y = precision.baddbmm(b1_all[bk.slot_tensor, None, :], h,
                                  w1_all[bk.slot_tensor].transpose(-2, -1))
                out.index_copy_(0, bk.src, y.flatten(0, 1).index_select(0, bk.dst))
        return out

    # Prelude: action_tower (a0 -> a1) + cand_in_proj in one bucket pass, plus board_in_proj.
    a0_w, a0_b = tensors["a0_w"], tensors["a0_b"]
    a1_w, a1_b = tensors["a1_w"], tensors["a1_b"]
    ci_w, ci_b = tensors["cr.cand_in_proj.weight"], tensors["cr.cand_in_proj.bias"]
    if len(buckets) == 1 and buckets[0].single:
        slot = buckets[0].slots[0]
        lo, hi = buckets[0].slices[0]
        h = activate(precision.addmm(a0_b[slot, 0], actions[lo:hi], a0_w[slot]), slope)
        h = activate(precision.addmm(a1_b[slot, 0], h, a1_w[slot]), slope)
        cand_proj = precision.addmm(ci_b[slot], h, ci_w[slot].t())
    else:
        cand_proj = actions.new_empty((total_cands, D))
        in_dim = actions.shape[-1]
        for bk in buckets:
            if bk.single:
                slot = bk.slots[0]
                lo, hi = bk.slices[0]
                h = activate(precision.addmm(a0_b[slot, 0], actions[lo:hi], a0_w[slot]), slope)
                h = activate(precision.addmm(a1_b[slot, 0], h, a1_w[slot]), slope)
                cand_proj[lo:hi] = precision.addmm(ci_b[slot], h, ci_w[slot].t())
            else:
                assert bk.slot_tensor is not None and bk.src is not None and bk.dst is not None
                B = len(bk.slots)
                buf = actions.new_zeros((B * bk.width, in_dim))
                buf.index_copy_(0, bk.dst, actions.index_select(0, bk.src))
                h = activate(precision.baddbmm(a0_b[bk.slot_tensor], buf.view(B, bk.width, in_dim),
                                           a0_w[bk.slot_tensor]), slope)
                h = activate(precision.baddbmm(a1_b[bk.slot_tensor], h, a1_w[bk.slot_tensor]), slope)
                y = precision.baddbmm(ci_b[bk.slot_tensor, None, :], h,
                                  ci_w[bk.slot_tensor].transpose(-2, -1))
                cand_proj.index_copy_(0, bk.src, y.flatten(0, 1).index_select(0, bk.dst))

    board_0 = board_linear(state, "board_in_proj").view(S, M * B_slots, D)
    state_cand = board_linear(state, "state_to_cand").reshape(S * M, D)[row_pad][cand_row]
    cand_0 = cand_proj + state_cand
    if cand_addon is not None:
        cand_0 = cand_0 + cand_addon
    b, x = board_0, cand_0

    for t in range(R):
        rp = f"rounds.{t}."
        if exchange is not None:
            board_rows = b.view(S * M, B_slots, D).index_select(0, row_pad)
            b = _pad(exchange(t, board_rows), row_pad, S * M).view(S, M * B_slots, D)
        b_in, x_in = b, x

        # Step 1: candidates report to the 8 board slots (one unpadded call across all identities).
        b1 = board_norm(b_in, rp + "ln_b1")
        q_b_pad = board_norm(board_linear(b1, rp + "q_proj_b").view(S, M * B_slots * H, d),
                             rp + "q_norm_b")
        q_b = q_b_pad.view(S * M, B_slots, H, d)[row_pad]
        x1 = cand_norm(x_in, rp + "ln_x1")
        k_raw, v_raw = cand_linear(x1, rp + "kv_proj_x").chunk(2, -1)
        k_x = cand_norm(k_raw.view(total_cands, H, d), rp + "k_norm_x")
        v_x = v_raw.view(total_cands, H, d)
        agg_b_rows = report_attention(
            q_b, k_x, v_x, cand_row, rows, offsets=cand_offsets, use_triton=use_triton,
        ).reshape(rows, B_slots * D)
        agg_b = _pad(agg_b_rows, row_pad, S * M).view(S, M * B_slots, D)
        b_mid = b_in + board_linear(agg_b, rp + "out_proj_b")

        # Board self-attention and FFN (batched across all slots).
        bsa = board_norm(b_mid, rp + "ln_b_sa")
        q_sa, k_sa, v_sa = board_linear(bsa, rp + "qkv_proj_sa").view(
            S, M, B_slots, 3, H, d).unbind(3)
        q_sa = board_norm(q_sa, rp + "q_norm_sa").transpose(2, 3)
        k_sa = board_norm(k_sa, rp + "k_norm_sa").transpose(2, 3)
        v_sa = v_sa.transpose(2, 3)
        sa_scores = torch.matmul(q_sa.float(), k_sa.float().transpose(-2, -1)) * scale
        sa_attn = F.softmax(sa_scores, dim=-1)
        sa_out = torch.matmul(sa_attn, v_sa.float()).transpose(2, 3).reshape(
            S, M * B_slots, D).to(v_sa.dtype)
        b_mid = b_mid + board_linear(sa_out, rp + "out_proj_sa")
        b_h = activate(board_linear(board_norm(b_mid, rp + "ln_b2"), rp + "board_ffn.0"), slope)
        b_new = b_mid + board_linear(b_h, rp + "board_ffn.2")
        b_next = b + tensors["cr.g_b"].select(1, t).view(S, 1, D) * (b_new - b_in)

        # Step 2: board feedback to candidates (one unpadded call across all identities).
        x2 = cand_norm(x_in, rp + "ln_x2")
        q_x = cand_norm(cand_linear(x2, rp + "q_proj_x").view(total_cands, H, d), rp + "q_norm_x")
        b3 = board_norm(b_next, rp + "ln_b3")
        k_b_pad, v_b_pad = board_linear(b3, rp + "kv_proj_b").view(
            S, M * B_slots, 2, H, d).unbind(2)
        k_b = board_norm(k_b_pad, rp + "k_norm_b").view(S * M, B_slots, H, d)[row_pad]
        v_b = v_b_pad.view(S * M, B_slots, H, d)[row_pad]
        agg_x = feedback_attention(
            q_x, k_b, v_b, cand_row, offsets=cand_offsets, use_triton=use_triton,
        ).reshape(total_cands, D)
        x_mid = x_in + cand_linear(agg_x, rp + "out_proj_x")
        x3 = cand_norm(x_mid, rp + "ln_x3")
        x_new = x_mid + cand_mlp2(x3, rp + "cand_ffn.0", rp + "cand_ffn.2")
        x_next = x + tensors["cr.g_x"][cand_slots, t] * (x_new - x_in)
        b, x = b_next, x_next

    x_out = cand_norm(x, "coda_norm")
    return cand_mlp2(x_out, "score_head.0", "score_head.2").squeeze(-1)
