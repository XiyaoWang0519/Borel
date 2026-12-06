"""Do the round summaries carry information? A probe for route A actors (``round_summary_tokens > 0``).

Resumes a ``history_ppo`` checkpoint into a scratch directory (nothing is saved), or builds a
small fresh route A actor with ``--fresh`` (a smoke test of the procedure; a random actor says
nothing about a trained one). One collection is played, then every stored learner decision of
round 1 or later is scored with the finished rounds' summaries

- ``true``: as the actor computes them;
- ``zero``: replaced by zeros;
- ``swap``: replaced by the summaries of another match at the same round number (a cyclic
  shift among the summarized rounds that share a round number, so a decision of round ``r``
  reads real summaries of rounds ``r-n .. r-1`` that belong to someone else's history);

and compared with ``true``:

- first-choice flips (argmax over the candidate set) and the total variation distance
  ``0.5 * sum |p - q|`` per decision (mean, 95th percentile, max), overall and by the number of
  summarized rounds the decision reads. Decisions with one candidate are excluded;
- ``attention``: where the private decoder's attention goes, per layer, as the share of its
  probability mass on BOS, on the summaries of finished rounds (and by their age, 1 = the
  previous round) and on the current round's raw events, next to the share of keys of each kind
  (uniform attention would give mass = key share). Averaged over heads, query slots and
  decisions. ``reconstruction_max_abs_diff`` compares the probe's explicit decoder with the
  real one on the same inputs.

A summary that matters for play moves the policy when swapped for a stranger's. Reading the
numbers needs a reference: the flip rate and TV of ``zero`` and ``swap`` are only meaningful
for a trained actor (a fresh one barely reads them). Run on the machine that holds the
checkpoint, about a minute::

    PYTHONPATH=python:oracle:. python -m bench.round_summary_probe --checkpoint latest.pt \\
        --device cuda --num-envs 64 --steps 400 --output round-summary-probe.json

    PYTHONPATH=python:oracle:. python -m bench.round_summary_probe --fresh --device cpu  # smoke

The collection uses the checkpoint's population and options except ``--num-envs``/``--steps``.
Pass ``--allow-source-change`` / ``--allow-engine-change`` as for a resume when this tree
differs from the checkpoint's. Measures the policy's dependence on the summaries, not strength.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Iterator

import numpy as np
import torch

from train.history_config import HistoryPPOConfig
from train.history_decoder import (MAX_SUMMARY_ROUND, _compute_rel_buckets, _gather_attn_bias)
from train.history_ppo import HistoryTrainer

MODES = ("zero", "swap")


def fresh_config(width: int, layers: int, heads: int, tokens: int, max_rounds: int,
                 num_envs: int, steps: int, seed: int) -> HistoryPPOConfig:
    """A small route A recipe (no checkpoint needed)."""
    return HistoryPPOConfig(
        width=width, layers=layers, heads=heads, num_envs=num_envs, steps_per_update=steps,
        seed=seed, minibatch_matches=8, max_rounds=max_rounds, private_decoder_layers=2,
        round_summary_tokens=tokens, action_width=16, fusion_width=16, critic_width=16,
        critic_layers=1, rollout_kv_cache=True)


# ---- interventions on the summaries ---------------------------------------------------

class _Counter:
    def __init__(self) -> None:
        self.total = 0
        self.swapped = 0


@contextmanager
def intervene(actor, mode: str, counter: _Counter | None = None) -> Iterator[None]:
    """Replace the round summaries the actor computes (``zero`` or ``swap``; ``true`` = none)."""
    if mode == "true":
        yield
        return
    summarizer = actor.round_summarizer
    original = summarizer.forward

    def forward(encoded, lengths, pos_seat, round_ids):
        z = original(encoded, lengths, pos_seat, round_ids)
        if counter is not None:
            counter.total += len(z)
        if mode == "zero":
            return torch.zeros_like(z)
        out = z.clone()
        for r in torch.unique(round_ids).tolist():
            index = torch.nonzero(round_ids == r, as_tuple=True)[0]
            if len(index) > 1:
                out[index] = z[index.roll(1)]
                if counter is not None:
                    counter.swapped += len(index)
        return out

    summarizer.forward = forward
    try:
        yield
    finally:
        del summarizer.forward


# ---- policy comparison ------------------------------------------------------------------

def _compare(base: np.ndarray, other: np.ndarray, offsets: np.ndarray,
             groups: np.ndarray) -> dict[str, Any]:
    """Flip rate and TV of ``other`` against ``base`` (flat log-probabilities per candidate)."""
    counts = np.diff(offsets)
    flips, tv = [], []
    keep = []
    for i in np.flatnonzero(counts > 1):
        a, b = base[offsets[i]:offsets[i + 1]], other[offsets[i]:offsets[i + 1]]
        flips.append(int(np.argmax(a) != np.argmax(b)))
        tv.append(0.5 * float(np.abs(np.exp(a.astype(np.float64)) - np.exp(b.astype(np.float64))).sum()))
        keep.append(i)
    flips, tv, keep = np.asarray(flips), np.asarray(tv), np.asarray(keep, np.int64)

    def summary(mask: np.ndarray) -> dict[str, Any]:
        n = int(mask.sum())
        if not n:
            return dict(decisions=0)
        return dict(decisions=n, flips=int(flips[mask].sum()), flip_rate=float(flips[mask].mean()),
                    tv_mean=float(tv[mask].mean()), tv_p95=float(np.quantile(tv[mask], 0.95)),
                    tv_max=float(tv[mask].max()))

    out = dict(all=summary(np.ones(len(keep), bool)), single_candidate=int((counts <= 1).sum()))
    if len(keep):
        by = groups[keep]
        out["by_summarized_rounds"] = {str(int(g)): summary(by == g) for g in np.unique(by)}
    return out


# ---- the private decoder's attention --------------------------------------------------

class _DecoderCapture:
    """The inputs of every ``private_decoder`` call of a forward (``with_kwargs`` pre-hook)."""

    def __init__(self, decoder) -> None:
        self.calls: list[tuple[tuple, dict]] = []
        self._handle = decoder.register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, module, args, kwargs):
        self.calls.append((tuple(a.detach() if isinstance(a, torch.Tensor) else a for a in args),
                           {k: v for k, v in kwargs.items()}))

    def close(self) -> None:
        self._handle.remove()


@torch.no_grad()
def decoder_attention(decoder, call: tuple[tuple, dict], block: int = 128
                      ) -> tuple[dict[str, np.ndarray], torch.Tensor]:
    """Explicit per-decision decoder: attention mass per layer and the final states.

    Mass categories per decision (mean over heads and query slots), layer by layer:
    ``bos``, ``summary`` (finished rounds, with ``age_1 .. age_max``) and ``current``; the share
    of allowed keys of each kind is returned with ``keys_`` prefixes. ``[layers, decisions]``
    arrays; decisions are processed ``block`` at a time.
    """
    args = call[0][:9]
    n = len(args[0])
    parts = [_attention_block(decoder, args, slice(i, min(i + block, n)))
             for i in range(0, n, block)]
    mass = {name: np.concatenate([part[0][name] for part in parts], axis=1)
            for name in parts[0][0]}
    return mass, torch.cat([part[1] for part in parts])


def _attention_block(decoder, args: tuple, rows: slice) -> tuple[dict[str, np.ndarray], torch.Tensor]:
    (query, attention_norm, encoded, pos_seat, pos_round, match_index, prefix, seat,
     round_index) = args
    query, match_index, prefix, seat, round_index = (
        t[rows] for t in (query, match_index, prefix, seat, round_index))
    n = len(query)
    raw = round_index.long()
    base = attention_norm(query + decoder.reader_bias) + decoder.query_round(
        raw.clamp(0, decoder.max_rounds - 1))
    my_round = raw.clamp(0, MAX_SUMMARY_ROUND)
    z0 = base[:, None, :] + (decoder.slot_embeddings[None] if decoder.slot_embeddings is not None
                             else 0)
    z = z0
    context = match_index.long()
    enc, ps, pr = encoded[context], pos_seat[context].long(), pos_round[context].long()
    seq = enc.shape[1]
    allowed, seat_b, round_b, step_b = _compute_rel_buckets(
        ps, pr, prefix.long()[:, None], seat.long()[:, None], my_round[:, None],
        decoder.max_rounds, decoder.summary_bucket)
    k_slots = decoder.query_slots
    exp = lambda t: t[:, None, :].expand(n, k_slots, seq)
    positions = torch.arange(seq, device=enc.device)[None]
    valid_event = (positions > 0) & allowed & (ps > 0)
    kinds = {"bos": allowed & (positions == 0),
             "summary": valid_event & (pr <= my_round[:, None]),
             "current": valid_event & (pr > my_round[:, None])}
    age = (my_round[:, None] - (pr - 1)).clamp(min=0)
    mass: dict[str, list[np.ndarray]] = defaultdict(list)
    for layer in decoder.layers:
        k, v = layer.project_kv(enc)
        q, rs, rr, rt = layer.project_queries(z, lambda lin, x: lin(x))
        bias = _gather_attn_bias(rs.permute(0, 2, 1, 3), rr.permute(0, 2, 1, 3),
                                 rt.permute(0, 2, 1, 3), exp(allowed), exp(seat_b), exp(round_b),
                                 exp(step_b))
        scores = q.transpose(1, 2) @ k.transpose(-1, -2) * decoder.depth ** -0.5 + bias
        probs = torch.softmax(scores.double(), dim=-1)                       # [n, H, K, S]
        share = probs.mean(dim=(1, 2))                                       # [n, S]
        layer_mass = {name: (share * mask).sum(-1) for name, mask in kinds.items()}
        for a in range(1, decoder.max_rounds + 1):
            layer_mass[f"age_{a}"] = (share * (kinds["summary"] & (age == a))).sum(-1)
        for name, value in layer_mass.items():
            mass[name].append(value.cpu().numpy())
        total = allowed.sum(-1).clamp(min=1).double()
        for name, mask in kinds.items():
            mass[f"keys_{name}"].append((mask.sum(-1).double() / total).cpu().numpy())
        out = torch.einsum("nhks,nhsd->nhkd", probs.to(v.dtype), v)
        attended = out.transpose(1, 2).reshape(n, k_slots, decoder.width)
        z = layer.finish_layer(z, attended, lambda lin, x: lin(x))
    state = z[:, 0] if decoder.slot_proj is None else base + decoder.slot_proj(
        (z - z0).reshape(n, -1))
    return {name: np.stack(parts) for name, parts in mass.items()}, state


# ---- run --------------------------------------------------------------------------------

def run(trainer: HistoryTrainer, *, chunk_matches: int, max_rows: int, rng_seed: int
        ) -> dict[str, Any]:
    actor = trainer.actor
    if actor.round_summarizer is None:
        raise ValueError("the probe needs a round-summary actor (round_summary_tokens > 0)")
    buffer = trainer.buffer
    data = buffer.compact()
    rows = np.asarray(buffer.samples, np.int64)
    rows = rows[data["round"][rows] >= 1]
    if rows.size == 0:
        raise RuntimeError("no decision of round 1 or later was collected; raise --steps")
    if rows.size > max_rows:
        rows = np.sort(np.random.default_rng(rng_seed).choice(rows, max_rows, replace=False))
    max_rounds = actor.config.max_rounds
    log_probs: dict[str, list[np.ndarray]] = {mode: [] for mode in ("true", *MODES)}
    counts, groups = [], []
    swap = _Counter()
    attention: dict[str, list[np.ndarray]] = defaultdict(list)
    reconstruction = 0.0
    with torch.no_grad():
        for chunk in buffer.match_chunks(rows, chunk_matches):
            inputs, _ = buffer.decision_inputs(chunk, trainer.store, trainer.device)
            for mode in ("true", *MODES):
                if mode == "true":
                    capture = _DecoderCapture(actor.private_decoder)
                with intervene(actor, mode, swap if mode == "swap" else None):
                    log_probs[mode].append(actor.candidate_log_probs(inputs).float().cpu().numpy())
                if mode == "true":
                    capture.close()
            counts.append(np.diff(inputs.offsets.cpu().numpy()))
            groups.append(inputs.round_index.cpu().numpy().clip(0, max_rounds))
            for call in capture.calls:
                mass, state = decoder_attention(actor.private_decoder, call)
                for name, value in mass.items():
                    attention[name].append(value)
                real = actor.private_decoder(*call[0], **call[1])
                reconstruction = max(reconstruction, float((real - state).abs().max()))
    counts_all = np.concatenate(counts)
    offsets = np.concatenate([[0], np.cumsum(counts_all)])
    group = np.concatenate(groups)
    flat = {mode: np.concatenate(parts) for mode, parts in log_probs.items()}
    policy = {mode: _compare(flat["true"], flat[mode], offsets, group) for mode in MODES}
    layers: list[dict[str, float]] = []
    if attention:
        merged = {name: np.concatenate(parts, axis=1) for name, parts in attention.items()}
        for layer in range(next(iter(merged.values())).shape[0]):
            record = {name: float(value[layer].mean()) for name, value in merged.items()}
            layers.append(record)
    return dict(
        decisions=int(len(counts_all)), summary_entries=swap.total,
        summary_entries_swapped=swap.swapped,
        policy=policy,
        attention=dict(layers=layers, reconstruction_max_abs_diff=reconstruction,
                       note="mass = share of attention probability, keys_* = share of allowed "
                            "keys; uniform attention would give mass = keys"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint")
    source.add_argument("--fresh", action="store_true",
                        help="a small random route A actor (smoke test of the procedure)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="", help="JSON result (default: stdout only)")
    parser.add_argument("--scratch", default="", help="scratch trainer directory "
                        "(default: a temporary directory; never the lineage's own)")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=400, help="vector steps of the one collection")
    parser.add_argument("--max-rows", type=int, default=2048, help="decisions scored at most")
    parser.add_argument("--chunk-matches", type=int, default=16,
                        help="whole matches per scoring chunk (swaps need several matches)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=32, help="--fresh only")
    parser.add_argument("--layers", type=int, default=1, help="--fresh only")
    parser.add_argument("--heads", type=int, default=4, help="--fresh only")
    parser.add_argument("--summary-tokens", type=int, default=4, help="--fresh only")
    parser.add_argument("--max-rounds", type=int, default=4, help="--fresh only")
    parser.add_argument("--allow-source-change", action="store_true")
    parser.add_argument("--allow-engine-change", action="store_true")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="round-summary-probe-") as tmp:
        scratch = args.scratch or tmp
        if args.fresh:
            config = fresh_config(args.width, args.layers, args.heads, args.summary_tokens,
                                  args.max_rounds, args.num_envs, args.steps, args.seed)
            trainer = HistoryTrainer(config, scratch, device=args.device)
            origin = "fresh"
        else:
            payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
            stored = HistoryPPOConfig.from_payload(payload["config"])
            overrides: dict[str, Any] = dict(num_envs=args.num_envs, profile_collection=False,
                                             profile_learn=False)
            if stored.microbatch_matches:
                overrides["microbatch_matches"] = 0
            del payload
            trainer = HistoryTrainer(HistoryPPOConfig(updates=stored.updates), scratch,
                                     device=args.device, resume=args.checkpoint,
                                     resume_overrides=overrides,
                                     allow_source_change=args.allow_source_change,
                                     allow_engine_change=args.allow_engine_change)
            origin = str(args.checkpoint)
        trainer.config.steps_per_update = args.steps    # scratch trainer only; nothing is saved
        trainer.collect()
        trainer.learn_summary()
        collected = time.perf_counter()
        result = run(trainer, chunk_matches=args.chunk_matches, max_rows=args.max_rows,
                     rng_seed=args.seed)
        cfg = trainer.actor.config
        result.update(
            source=origin, device=str(trainer.device), num_envs=args.num_envs, steps=args.steps,
            round_summary_tokens=cfg.round_summary_tokens,
            round_summary_layers=cfg.round_summary_layers, max_rounds=cfg.max_rounds,
            seconds=dict(collect=collected - started, probe=time.perf_counter() - collected),
            torch=torch.__version__)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        Path(args.output).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
