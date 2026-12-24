"""Optional process and per-phase profiles for history training."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING, Iterator

import torch

if TYPE_CHECKING:
    from train.history_ppo import HistoryTrainer


CPROFILE_ENV = "GUANZERO_CPROFILE_DIR"
TORCH_PROFILE_ENV = "GUANZERO_TORCH_PROFILE_DIR"
TORCH_PROFILE_UPDATES_ENV = "GUANZERO_TORCH_PROFILE_UPDATES"
CPROFILE_BUILTINS_ENV = "GUANZERO_CPROFILE_BUILTINS"


@contextmanager
def profile_phase(phase: str, *, update: int, first_update: int, rank: int,
                  device: torch.device) -> Iterator[None]:
    """Diagnostic, off by default: with ``GUANZERO_TORCH_PROFILE_DIR`` set, the
    updates of this process listed in ``GUANZERO_TORCH_PROFILE_UPDATES`` (comma
    separated, 0 = the first update after start or resume) run ``phase`` under
    ``torch.profiler`` and write per-operator and per-kernel totals to
    ``<dir>/rank-<r>-update-<n>-<phase>.json``. Nothing trained or sampled
    changes; that update's timings include the profiler's overhead."""
    directory = os.environ.get(TORCH_PROFILE_ENV)
    index = update - first_update
    wanted = {int(item) for item in
              os.environ.get(TORCH_PROFILE_UPDATES_ENV, "").split(",") if item.strip()}
    if not directory or index not in wanted:
        yield
        return
    from torch.profiler import ProfilerActivity, profile
    cuda = device.type == "cuda"
    path = Path(directory) / (f"rank-{rank}-update-{index}-{phase}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(phase=phase, update=update, process_update=index,
                  cuda=cuda, torch=torch.__version__)

    def failed(stage: str, error: Exception) -> None:
        # A diagnostic must not end the run: record why there is no profile.
        path.write_text(json.dumps(dict(record, events=[], error=(
            f"{stage}: {type(error).__name__}: {error}")[:500]), indent=1) + "\n")

    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
    try:
        if cuda:
            torch.cuda.synchronize()
        profiler = profile(activities=activities)
        profiler.__enter__()
    except Exception as error:
        failed("start", error)
        yield
        return
    begin = time.perf_counter()
    try:
        yield
    finally:
        try:
            if cuda:
                torch.cuda.synchronize()
            seconds = time.perf_counter() - begin
            profiler.__exit__(None, None, None)
            pick = lambda event, *names: next((getattr(event, name) for name in names
                                               if hasattr(event, name)), 0)
            events = [dict(name=event.key, count=event.count,
                           device=str(getattr(event, "device_type", "")).rsplit(".", 1)[-1],
                           self_cpu_us=event.self_cpu_time_total,
                           cpu_us=event.cpu_time_total,
                           self_device_us=pick(event, "self_device_time_total",
                                               "self_cuda_time_total"),
                           device_us=pick(event, "device_time_total", "cuda_time_total"))
                      for event in profiler.key_averages()]
            events.sort(key=lambda row: -(row["self_device_us"] or row["self_cpu_us"]))
            path.write_text(json.dumps(dict(
                record, wall_seconds=seconds,
                self_device_seconds=sum(row["self_device_us"] for row in events) / 1e6,
                self_cpu_seconds=sum(row["self_cpu_us"] for row in events) / 1e6,
                events=events), indent=1) + "\n")
        except Exception as error:
            failed("finish", error)


def run_profiled(trainer: "HistoryTrainer", rank: int = 0) -> None:
    """``trainer.run()``; with ``GUANZERO_CPROFILE_DIR`` set, under cProfile.

    Diagnostic only and off by default: the profile of this process's main
    thread is written to ``<dir>/rank-<rank>.prof`` (``pstats`` format) when
    ``run`` returns, including after a SIGTERM/SIGINT stop request, or raises.
    It changes nothing that is trained or sampled, but the profiler's per-call
    overhead makes the run's timings unusable for throughput comparisons.

    C functions are not entries by default: their time counts in the calling
    Python function's own time. Under Python 3.12 recording them
    (``GUANZERO_CPROFILE_BUILTINS=1``) drops every enclosing frame of some
    torch C calls (``torch.save``'s zip writer, calls inside collection) from
    the call tree, so ``run``/``update``/``collect`` would be missing.
    """
    directory = os.environ.get(CPROFILE_ENV)
    if not directory:
        trainer.run()
        return
    import cProfile
    path = Path(directory) / f"rank-{rank}.prof"
    path.parent.mkdir(parents=True, exist_ok=True)
    profiler = cProfile.Profile(builtins=os.environ.get(CPROFILE_BUILTINS_ENV) == "1")
    profiler.enable()
    try:
        trainer.run()
    finally:
        profiler.disable()
        profiler.dump_stats(str(path))
