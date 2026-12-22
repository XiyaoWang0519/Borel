"""Masked row writes for replaying a bounded public-history append."""

import torch
import triton
import triton.language as tl


@triton.jit
def _store(X, Row, Y, Limit, FIRST: tl.constexpr, SX: tl.constexpr, SY: tl.constexpr,
           N: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    element = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    i = element // D
    d = element % D
    row = tl.load(Row + i, mask=i < N, other=-1)
    live = (row >= FIRST) & (row < Limit)
    value = tl.load(X + i * SX + d, mask=live, other=0)
    tl.store(Y + row * SY + d, value, mask=live)


def store_rows(rows: torch.Tensor, src: torch.Tensor, dest: torch.Tensor, first: int) -> None:
    """The unchecked suffix has row -1. No lane writes to a dummy or reserved row."""
    x = src.view(len(rows), -1)
    y = dest.view(len(dest), -1)
    assert x.size(1) == y.size(1) and x.dtype == y.dtype
    assert x.stride(1) == y.stride(1) == 1 and rows.is_contiguous()
    block = 256
    _store[(triton.cdiv(x.numel(), block),)](
        x, rows, y, len(y), first, x.stride(0), y.stride(0), len(rows), x.size(1), block)
