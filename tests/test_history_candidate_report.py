"""Ordered long reports. Include empty decisions and stale graph padding."""
from __future__ import annotations

from itertools import accumulate

import pytest
import torch

from train.history_candidate_router import report_attention


def test_report_anchor_coverage():
    # Check every possible start within an aligned group. The prefix and
    # suffix can both be empty, and no two real tiles can share a slot.
    for offset in range(64):
        for size in (0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 2420, 5000):
            counts = [offset, 0, size, 0, 127, 34, 0]
            offsets = list(accumulate(counts, initial=0))
            owners = [i for i, count in enumerate(counts) for _ in range(count)]
            capacity = len(counts) + len(owners) // 64
            slots = set()
            actual = []
            for pid in range(capacity):
                i, part = pid, 0
                if pid >= len(counts):
                    anchor = (pid - len(counts) + 1) * 64 - 1
                    i = owners[anchor]
                    part = (anchor - offsets[i]) // 64 + 1
                    if part * 64 >= counts[i]:
                        continue
                actual.append((i, part))
                slot = i + offsets[i] // 64 + part
                assert 0 <= slot < capacity and slot not in slots
                slots.add(slot)
            assert sorted(actual) == [(i, part) for i, count in enumerate(counts)
                                      for part in range(max(1, (count + 63) // 64))]


@pytest.fixture
def device(no_tf32):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from train.history_candidate_gate import require_gate_stack
    device = torch.device("cuda")
    try:
        require_gate_stack(device, "candidate_split_report")
    except ValueError as exc:
        pytest.skip(str(exc))
    return device


def _same(actual, expected):
    for a, b in zip(actual, expected, strict=True):
        assert torch.isfinite(a).all()
        assert torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


@pytest.mark.parametrize("partials", [False, True])
@pytest.mark.parametrize("stride", [384, 768])
def test_split_report_exact_gradients(device, monkeypatch, partials, stride):
    from train import history_candidate_report as impl
    from train.history_candidate_router_kernel import _launch_report_fwd

    lengths = [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 0, 127, 128, 129, 2420, 5000, 0]
    n, c = len(lengths), sum(lengths)
    offsets = torch.tensor([0, *lengths], device=device).cumsum(0)
    rows = torch.arange(n).repeat_interleave(torch.tensor(lengths)).int().to(device)
    q = torch.randn(n, 8, 8, 48, device=device, requires_grad=True)
    k = torch.randn(c, 8, 48, device=device, requires_grad=True)
    v = torch.randn(c, stride, device=device)[:, -384:].view(c, 8, 48).requires_grad_()
    delta = torch.randn_like(q)
    with torch.no_grad():
        q[::4] = 0.
        k[::17] *= 12
    used = []
    original = impl.split_report

    def checked(*args):
        used.append(original(*args))
        return used[-1]

    monkeypatch.setattr(impl, "split_report", checked)

    def run(split):
        y = report_attention(q, k, v, rows, n, offsets=offsets, use_triton=True,
                             partials=partials, split=split)
        return y, *torch.autograd.grad(y, (q, k, v), delta)

    _same(run(True), run(False))
    _same(_launch_report_fwd(q, k, v, offsets, True, rows),
          _launch_report_fwd(q, k, v, offsets, True))
    assert used == [True, True]
    strided_rows = torch.stack([rows, rows], dim=1)[:, 1]
    _same(_launch_report_fwd(q, k, v, offsets, True, strided_rows),
          _launch_report_fwd(q, k, v, offsets, True))
    assert used[-1] is False


def test_split_report_graph_ignores_unused_rows(device):
    layouts = [[5, 120, 0, 0, 2063], [0, 0, 0, 0, 0], [1, 0, 3, 0, 60],
               [33, 0, 65, 1, 2], [0, 0, 129, 512, 0], [0, 1501, 700, 6, 0]]
    n, capacity = len(layouts[0]), 2304
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(stream):
        q = torch.empty(n, 8, 8, 48, device=device)
        k = torch.empty(capacity, 8, 48, device=device)
        v = torch.empty_like(k)
        rows = torch.empty(capacity, device=device, dtype=torch.long)
        offsets = torch.empty(n + 1, device=device, dtype=torch.long)

        def fill(counts):
            offsets.copy_(torch.tensor(list(accumulate(counts, initial=0))))
            q.normal_()
            rows.fill_(n + 1)
            rows[:sum(counts)].copy_(torch.arange(n).repeat_interleave(torch.tensor(counts)))
            for value in (k, v):
                value.fill_(float("nan"))
                value[:sum(counts)].normal_()

        def run(split):
            return report_attention(q, k, v, rows, n, offsets=offsets, use_triton=True, split=split)

        fill(layouts[0])
        for _ in range(3):
            run(True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = run(True)
        for counts in layouts[1:]:
            fill(counts)
            graph.replay()
            _same((out,), (run(False),))
    torch.cuda.current_stream().wait_stream(stream)
