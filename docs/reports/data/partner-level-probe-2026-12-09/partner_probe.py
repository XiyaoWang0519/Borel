"""Does the learner play differently with a novice partner? One-off probe (2026-12-09).

Layout of every match: seat 0 = the learner's current weights (the subject, sampling as in
training), seats 1 and 3 = the newest frozen snapshot (strong, greedy), seat 2 = the partner:
the newest snapshot ("strong") or one of the archive's early snapshots ("novice"), by env parity.

Measured on the subject's stored decisions:

- ``behaviour``: in real play, the probability of passing when the partner holds the trick and
  the subject has a legal beat, by partner type and round (descriptive; the states differ);
- ``swap``: the same decision rescored with the finished rounds' summaries taken from another
  match whose partner was strong or novice (same seats, same round numbers). The current round's
  events and the hand stay as they were, so the difference is what the summaries carry;
- ``decode``: a linear read-out of the partner's type from the private decoder's state, by how
  many plays the partner has made in the match so far (held-out matches).

Run from a checkout whose engine matches the checkpoint, on CPU:

    PYTHONPATH=python:oracle:. python partner_probe.py --checkpoint full.pt --output out.json
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Iterator

import numpy as np
import torch

import gd
from train.history_config import HistoryPPOConfig
from train.history_ppo import HistoryTrainer
import train.history_round_summary as round_summary

OBS_PLAYED = 216            # 4 x 108: LHO, partner, RHO, self
OBS_CARDS_LEFT = 648        # 3 x 28: LHO, partner, RHO
OBS_TRICK_TOP = 805         # 154, the top play as an action
OBS_TRICK_HOLDER = 959      # 4 one-hot relative seat, 0 = none
ACT_TYPE = 108              # 13 one-hot
ACT_KEY = 121               # 15 one-hot
CPU_OVERRIDES: dict[str, Any] = dict(
    profile_collection=False, profile_learn=False, microbatch_matches=0, tf32=False,
    candidate_router_triton=False, rollout_triton_paged_attention=False,
    rollout_prefill_learner_cache=False, rollout_trim_cuda_cache=False)


def build(checkpoint: str, scratch: str, num_envs: int, threads: int) -> HistoryTrainer:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    stored = HistoryPPOConfig.from_payload(payload["config"])
    del payload
    overrides = dict(CPU_OVERRIDES, num_envs=num_envs, num_threads=threads, torch_threads=threads)
    # The checkpoint's sampler state is a CUDA generator's; a resume on CPU is refused. The probe
    # saves nothing and needs no reproducible continuation, so hand the trainer a CPU state.
    load = torch.load

    def load_for_cpu(*args, **kwargs):
        loaded = load(*args, **kwargs)
        if isinstance(loaded, dict) and isinstance(loaded.get("rng"), dict):
            loaded["rng"]["sampler_device"] = "cpu"
            loaded["rng"]["sampler"] = torch.Generator().manual_seed(stored.seed).get_state()
        return loaded

    torch.load = load_for_cpu
    try:
        return HistoryTrainer(HistoryPPOConfig(updates=stored.updates), scratch, device="cpu",
                              resume=checkpoint, resume_overrides=overrides,
                              allow_source_change=True)
    finally:
        torch.load = load


# ---- seats ------------------------------------------------------------------------------

class Layout:
    """Subject at seat 0, the newest snapshot at seats 1 and 3, the partner by env parity."""

    def __init__(self, population, novice_max_update: int, seed: int) -> None:
        self.strong = max(population.models)
        updates = {i: int(population.metadata[i]["update"]) for i in population.archive}
        self.novices = sorted(i for i, u in updates.items() if u <= novice_max_update)
        if not self.novices:
            raise RuntimeError("the archive holds no snapshot at or below --novice-max-update")
        self.updates = {i: int(population.metadata[i]["update"]) for i in population.models}
        self.rng = np.random.default_rng(seed)
        self.partner: dict[tuple[int, int], int] = {}

    def __call__(self, env: int, match: int) -> list[int]:
        key = (int(env), int(match))
        if key not in self.partner:
            novice = (key[0] + key[1]) % 2 == 0
            self.partner[key] = int(self.rng.choice(self.novices)) if novice else self.strong
        return [0, self.strong, self.partner[key], self.strong]


# ---- summaries from a donor match -------------------------------------------------------

class SummarySwap:
    """Replace each match's finished-round summaries by a donor match's at the same round."""

    def __init__(self, actor) -> None:
        self.actor = actor
        self.plan = None
        self.donor: np.ndarray | None = None     # [matches] chunk match index of the donor, -1 none
        self.covered: dict[int, set[int]] = {}   # match -> rounds whose summary came from the donor
        self._plan_rounds = round_summary.plan_rounds

    def _record_plan(self, *args, **kwargs):
        self.plan = self._plan_rounds(*args, **kwargs)
        return self.plan

    @contextmanager
    def active(self, donor: np.ndarray | None) -> Iterator[None]:
        summarizer = self.actor.round_summarizer
        original = summarizer.forward
        self.donor, self.covered = donor, {}

        def forward(encoded, lengths, pos_seat, round_ids):
            z = original(encoded, lengths, pos_seat, round_ids)
            if self.donor is None:
                return z
            plan = self.plan
            match = np.asarray(plan.entry_match)[np.asarray(plan.past)]
            rounds = np.asarray(plan.entry_round)[np.asarray(plan.past)]
            if len(match) != len(z):
                raise RuntimeError("summary rows do not line up with the round plan")
            where = {(int(m), int(r)): i for i, (m, r) in enumerate(zip(match, rounds))}
            source = np.arange(len(z))
            for i, (m, r) in enumerate(zip(match, rounds)):
                d = int(self.donor[int(m)])
                j = where.get((d, int(r))) if d >= 0 else None
                if j is not None:
                    source[i] = j
                    self.covered.setdefault(int(m), set()).add(int(r))
            return z[torch.as_tensor(source, device=z.device)]

        round_summary.plan_rounds = self._record_plan
        summarizer.forward = forward
        try:
            yield
        finally:
            del summarizer.forward
            round_summary.plan_rounds = self._plan_rounds


class DecoderState:
    """The private decoder's output of the last forward (one row per decision)."""

    def __init__(self, decoder) -> None:
        self.value: torch.Tensor | None = None
        self._handle = decoder.register_forward_hook(self._hook)

    def _hook(self, module, args, output):
        self.value = output.detach()

    def close(self) -> None:
        self._handle.remove()


# ---- scoring ----------------------------------------------------------------------------

def pass_index(cand: np.ndarray, offsets: np.ndarray, pass_type: int) -> np.ndarray:
    """Flat index of each decision's pass candidate, -1 when it has none."""
    out = np.full(len(offsets) - 1, -1, np.int64)
    is_pass = cand[:, ACT_TYPE + pass_type] > 0
    for i in range(len(out)):
        hit = np.flatnonzero(is_pass[offsets[i]:offsets[i + 1]])
        if len(hit):
            out[i] = offsets[i] + hit[0]
    return out


def score(trainer: HistoryTrainer, layout: Layout, *, chunk_pairs: int, seed: int,
          pass_type: int) -> dict[str, np.ndarray]:
    actor, buffer = trainer.actor, trainer.buffer
    data = buffer.compact()
    rows = np.asarray(buffer.samples, np.int64)
    rows = rows[(data["seat"][rows] == 0) & (data["phase"][rows] == int(gd.Phase.Play))]
    keys = sorted({(int(e), int(m)) for e, m in zip(data["env"][rows], data["match"][rows])})
    novice = {k: layout.partner[k] != layout.strong for k in keys}
    rng = np.random.default_rng(seed)
    groups = {flag: [k for k in keys if novice[k] == flag] for flag in (True, False)}
    for group in groups.values():
        rng.shuffle(group)
    pairs = min(len(groups[True]), len(groups[False]))
    swap, state = SummarySwap(actor), DecoderState(actor.private_decoder)
    out: dict[str, list[np.ndarray]] = {}

    def add(name: str, value) -> None:
        out.setdefault(name, []).append(np.asarray(value))

    row_key = np.stack([data["env"][rows], data["match"][rows]], 1)
    with torch.no_grad():
        for start in range(0, pairs, chunk_pairs):
            chunk_keys = (groups[True][start:start + chunk_pairs]
                          + groups[False][start:start + chunk_pairs])
            if len(chunk_keys) < 4:
                continue
            wanted = {k: None for k in chunk_keys}
            part = rows[[(int(e), int(m)) in wanted for e, m in row_key]]
            inputs, _ = buffer.decision_inputs(part, trainer.store, trainer.device)
            match_index = inputs.match_index.cpu().numpy()
            env_of = {int(mi): (int(e), int(m)) for mi, e, m in
                      zip(match_index, data["env"][part], data["match"][part])}
            count = max(env_of) + 1
            kinds = np.asarray([novice[env_of[i]] if i in env_of else False for i in range(count)])
            present = np.asarray([i in env_of for i in range(count)])

            def donors(want_novice: bool) -> np.ndarray:
                pool = np.flatnonzero(present & (kinds == want_novice))
                donor = np.full(count, -1, np.int64)
                for i in np.flatnonzero(present):
                    choices = pool[pool != i]
                    donor[i] = choices[(np.searchsorted(pool, i) + 1) % len(choices)] \
                        if len(choices) else -1
                return donor

            offsets = inputs.offsets.cpu().numpy()
            cand = inputs.cand.cpu().numpy()
            passes = pass_index(cand, offsets, pass_type)
            round_index = inputs.round_index.cpu().numpy()
            for name, donor in (("true", None), ("strong", donors(False)), ("novice", donors(True))):
                with swap.active(donor):
                    log_probs = actor.candidate_log_probs(inputs).float().cpu().numpy()
                add(f"logp_{name}", log_probs)
                if donor is None:
                    add("decoder", state.value.float().cpu().numpy())
                else:
                    full = np.asarray([all(r in swap.covered.get(int(mi), ())
                                           for r in range(max(0, int(ri) - actor.config.max_rounds),
                                                          int(ri)))
                                       for mi, ri in zip(match_index, round_index)])
                    add(f"covered_{name}", full)
            obs = data["obs"][part]
            add("counts", np.diff(offsets))
            add("pass", np.where(passes >= 0, passes - offsets[:-1], -1))
            add("round", round_index)
            add("novice", kinds[match_index])
            add("partner_update", [layout.updates[layout.partner[env_of[int(mi)]]]
                                   for mi in match_index])
            add("env", data["env"][part])
            add("match", data["match"][part])
            add("holder", obs[:, OBS_TRICK_HOLDER:OBS_TRICK_HOLDER + 4].argmax(1))
            add("top_type", obs[:, OBS_TRICK_TOP + ACT_TYPE:OBS_TRICK_TOP + ACT_TYPE + 13].argmax(1))
            add("top_key", obs[:, OBS_TRICK_TOP + ACT_KEY:OBS_TRICK_TOP + ACT_KEY + 15].argmax(1))
            add("partner_left", obs[:, OBS_CARDS_LEFT + 28:OBS_CARDS_LEFT + 56].argmax(1))
            add("partner_played", obs[:, OBS_PLAYED + 108:OBS_PLAYED + 216].sum(1))
            add("prefix", inputs.prefix.cpu().numpy())
            add("reward", [buffer.trajectories[int(t)].reward for t in data["traj"][part]])
            add("own_level", obs[:, 748 + 13:748 + 26].argmax(1))
            add("other_level", obs[:, 748 + 26:748 + 39].argmax(1))
    state.close()
    return {name: np.concatenate(parts) for name, parts in out.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True, help="npz with the per-decision arrays")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--chunk-pairs", type=int, default=8)
    parser.add_argument("--novice-max-update", type=int, default=2700)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="partner-probe-") as scratch:
        trainer = build(args.checkpoint, scratch, args.num_envs, args.threads)
        population = trainer.population
        layout = Layout(population, args.novice_max_update, args.seed)
        print("archive updates", sorted(population.metadata[i]["update"] for i in population.archive))
        print("strong snapshot update", layout.updates[layout.strong],
              "novices", [layout.updates[i] for i in layout.novices], flush=True)
        collector = trainer.collector
        collector.seat_policy = layout
        collector.assignments.clear()
        trainer.config.steps_per_update = args.steps
        trainer.collect()
        trainer.learn_summary()
        collected = time.perf_counter()
        print(f"collected in {collected - started:.0f} s", flush=True)
        pass_type = int(gd.ComboType.Pass) if hasattr(gd, "ComboType") else 0
        arrays = score(trainer, layout, chunk_pairs=args.chunk_pairs, seed=args.seed,
                       pass_type=pass_type)
        np.savez_compressed(args.output, **arrays)
        print(json.dumps(dict(decisions=int(len(arrays["counts"])),
                              seconds=dict(collect=collected - started,
                                           score=time.perf_counter() - collected))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
