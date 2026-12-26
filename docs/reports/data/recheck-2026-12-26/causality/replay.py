"""Offline gradient check for report 127 using the October 17 source tree.

From the current tree, with PY set to the project interpreter and WORK the
absolute path to a trusted archive containing velocity-milestones:

    P="$PWD/docs/reports/data/recheck-2026-12-26/causality/replay.py"
    D=$(mktemp -d)
    git archive 85b7a94992c3fdde115a2a0f58eb75d08af3359e | tar -x -C "$D"
    cd "$D"
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$PY"
    cmake --build build --target _gd_core -j1
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    PYTHONPATH=python:oracle:. "$PY" -B "$P" "$WORK"
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import gd
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from bench.history_training_signal import policy_surrogate, visible_rounds
from train.history_model import load_history_checkpoint, segment_log_softmax
from train.history_ppo import HistoryPPOConfig
from train.history_rollout import HistoryCollector, MatchEventStore, SequenceRolloutBuffer

FILES = ["m6-u66092.pt", "m7-u73780.pt", "m8-u81344.pt", "u86800.pt"]
DEAL_SEED, DRAW_SEED = 20261226127, 20261226128
TABLES, STEPS = 8, 320


def collect(actor, critic, cfg) -> tuple:
    env = gd.VecEnv(num_envs=TABLES, num_threads=1, seed=DEAL_SEED,
                    log_public_actions=True, log_env_limit=TABLES)
    store, buf = MatchEventStore(), SequenceRolloutBuffer()
    collector = HistoryCollector(env, actor.eval(), store, buf,
                                 torch.Generator().manual_seed(DRAW_SEED), kv_cache=True)
    stats = collector.collect(STEPS, version=86800)
    data = buf.compact()
    # The saved critic supplies offline targets only. No hidden fields reach the actor.
    with torch.no_grad():
        values = critic(torch.as_tensor(data["obs"]), torch.as_tensor(data["hidden"])).numpy()
    buf.finalize(values, cfg.gamma, cfg.gae_lambda)
    rows = buf.completed_rows()
    selected = []
    for table in range(TABLES):
        eligible = rows[(data["env"][rows] == table) & (data["match"][rows] == 0)
                        & (data["seat"][rows] == 0) & (data["round"][rows] >= 1)
                        & (data["cand_count"][rows] > 1)]
        assert len(eligible) >= 2
        selected.extend((eligible[data["prefix"][eligible].argmin()],
                         eligible[data["prefix"][eligible].argmax()]))
    batch = buf.training_batch(np.array(selected), store, "cpu", length_groups=cfg.learner_length_groups,
                               width=cfg.width, fields=("advantage", "logp", "behaviour_logp"))
    x = batch.inputs
    pairs = []
    for a in range(0, len(selected), 2):
        m = int(x.match_index[a])
        lo, hi = map(int, x.prefix[a:a+2])
        assert m == int(x.match_index[a+1]) and 0 < lo < hi == int(x.streams.lengths[m])
        assert int(visible_rounds(x)[a]) > 0
        assert torch.all(x.streams.tokens[m, :hi].any(-1))
        pairs.append(dict(table=a // 2, early_prefix=lo, late_prefix=hi, real_suffix=hi-lo))
    return batch, dict(rounds=stats.rounds, collected_rows=len(buf), completed_rows=len(rows),
                       pairs=pairs, tokens_sha256=hashlib.sha256(x.streams.tokens.numpy()).hexdigest())


def check(actor, batch, cfg, recorded: bool) -> dict:
    actor.train()
    actor.causal_sdpa = actor.batched_match_attention = True
    before = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    x, fields = batch.inputs, batch.fields
    encoded, projected = [], []
    # Reconstruct the late query's read weights from the exact Q and K outputs.
    queries, kv = [], []
    handles = [module.register_forward_hook(
        lambda mod, args, out, dest=dest: dest.append(out))
        for module, dest in ((actor.public, projected), (actor.q_proj, queries), (actor.kv_proj, kv))]
    state = actor.decision_states(None, x, encoded)
    for handle in handles:
        handle.remove()
    logits, _ = actor.candidate_outputs(state, x.cand, x.offsets, predict=True, rows=x.rows)
    logp = segment_log_softmax(logits, x.rows, x.decisions)[batch.chosen]
    old = fields["logp"] if recorded else logp.detach()
    behaviour = fields["behaviour_logp"] if recorded else logp.detach()
    loss = policy_surrogate(logp, old, behaviour, fields["advantage"], cfg, None)
    assert ((logp-old).exp().sub(1).abs() < cfg.clip).all()
    assert len(encoded) == len(projected) == len(x.match_groups)
    # Perturb only the suffix of each stream for a paired forward check.
    # Keep the full batch shapes and metadata. No game is advanced with this input.
    scrambled = x.streams.tokens.clone()
    for a in range(0, x.decisions, 2):
        m = x.match_index[a]
        lo, hi = map(int, x.prefix[a:a+2])
        scrambled[m, lo:hi] = scrambled[m, lo:hi].flip(0)
    altered = replace(x, streams=replace(x.streams, tokens=scrambled))
    with torch.no_grad():
        state2 = actor.decision_states(None, altered)
        logits2, _ = actor.candidate_outputs(state2, x.cand, x.offsets, predict=True, rows=x.rows)
    diff = (logits.detach() - logits2).abs()
    results = []
    for a in range(0, x.decisions, 2):
        m = x.match_index[a]
        j, pos = next((j, int(torch.where(g.matches == m)[0].item()))
                      for j, (_, g) in enumerate(encoded) if m in g.matches)
        lo, hi = map(int, x.prefix[a:a+2])
        old_mask = x.streams.rounds[m, :lo] < visible_rounds(x)[a]
        assert old_mask.any()
        taps = (projected[j], encoded[j][0])
        # Each derivative has exactly one source row. Both use the same graph.
        early, late = (torch.autograd.grad(loss[i], taps, retain_graph=True) for i in (a, a+1))
        start, mid, end = map(int, x.offsets[a:a+3])
        # Also test the late decision's top-two score margin.
        top = logits[mid:end].topk(2).values
        margin = torch.autograd.grad(top[0] - top[1], taps, retain_graph=True)
        # One BOS slot at index 0. The late row sees positions 0 through hi.
        group = encoded[j][1]
        qidx = int(torch.where(group.rows == a+1)[0].item())
        heads = actor.config.heads
        q = queries[j][qidx].detach().reshape(heads, -1)
        k = kv[j][pos, :hi+1].chunk(2, dim=-1)[0].detach().reshape(hi+1, heads, -1)
        scores = (q * k).sum(-1) / q.shape[-1] ** 0.5
        gap = (scores.max(0).values - scores[lo+1:].max(0).values).min()
        row = dict(late_min_head_gap_to_suffix=float(gap),
                   late_heads_reading_suffix=int(scores.softmax(0)[lo+1:].any(0).sum()),
                   early_max_score_change=float(diff[start:mid].max()),
                   late_max_score_change=float(diff[mid:end].max()),
                   late_logp=float(logp[a+1].detach()),
                   late_margin=float((top[0] - top[1]).detach()))
        for bos, key in enumerate(("projection", "encoded")):
            eg = early[bos][pos, bos:bos+hi].double()
            lg = late[bos][pos, bos:bos+hi].double()
            mg = margin[bos][pos, bos+lo:bos+hi].double()
            assert len(eg) == len(lg) == hi
            vals = [float(t.norm()) for t in
                    (eg[:lo], eg[:lo][old_mask], eg[lo:hi], lg[lo:hi], mg)]
            assert all(np.isfinite(vals))
            row[key] = vals
        results.append(row)
    assert all(torch.equal(v, before[k]) for k, v in actor.state_dict().items())
    assert all(p.grad is None for p in actor.parameters())
    return dict(recorded_logp=recorded, unchanged_weights=True, accumulated_gradients=False,
                by_table=results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    path = parser.parse_args().work / "velocity-milestones"
    sources = ("bench/history_training_signal.py", "train/history_rollout.py", "train/history_model.py")
    digest = hashlib.sha256(b"".join(Path(f).read_bytes() for f in sources)).hexdigest()
    if digest != "b7230fc5f8ba77f095eee0469cad2b225964aa9e0b4bdf1c7640f6c1b66fed6b":
        raise ValueError("run inside the specified October source archive")
    torch.set_num_threads(1)
    actor, critic, saved = load_history_checkpoint(path / FILES[-1])
    cfg = HistoryPPOConfig.from_payload(saved["config"])
    assert saved["progress"]["updates"] == 86800 and cfg.learner_length_groups == 2
    batch, counts = collect(actor, critic, cfg)
    results = {}
    for name in FILES:
        actor, _, payload = load_history_checkpoint(path / name)
        with sdpa_kernel(SDPBackend.MATH):
            run = check(actor, batch, cfg, recorded=name == FILES[-1])
        run.update(file_sha256=hashlib.sha256((path / name).read_bytes()).hexdigest(),
                   original_sha256=payload["research_archive"]["original_sha256"])
        results[str(payload["progress"]["updates"])] = run
    report = dict(source="85b7a94992c3fdde115a2a0f58eb75d08af3359e", torch=torch.__version__,
                  numpy=np.__version__, device="CPU math SDPA", deal_seed=DEAL_SEED,
                  sampling_seed=DRAW_SEED, steps=STEPS, tables=TABLES,
                  scope="New frozen u86800 self-play, no historical batch. First and last multi-choice "
                        "decisions after round one, seat 0 in each first match. Other versions reuse "
                        "the same batch and advantages with probabilities reanchored to each model.",
                  fields=["early_visible_norm", "early_prior_rounds_norm", "early_suffix_norm",
                          "late_same_suffix_norm", "late_margin_same_suffix_norm"],
                  perturbation="Reverse real suffix tokens. Keep round and phase metadata fixed.",
                  attention="Reconstructed FP32 softmax of captured late Q and K. Heads with any "
                            "nonzero suffix weight and minimum per-head logit gap from peak to "
                            "best suffix token, including BOS among visible keys.",
                  sample=counts, models=results)
    print(json.dumps(report, indent=2, allow_nan=False))
    for model in results.values():
        for row in model["by_table"]:
            if row["early_max_score_change"] != 0:
                raise ValueError("early candidate scores depend on a future token")
            for kind in ("projection", "encoded"):
                visible, previous, suffix, late, margin = row[kind]
                if not any(r[kind][3] for r in model["by_table"]):
                    raise ValueError("no late positive control for this model")
                if suffix or not (visible and previous):
                    raise ValueError("future gradient or missing past control")


if __name__ == "__main__":
    main()
