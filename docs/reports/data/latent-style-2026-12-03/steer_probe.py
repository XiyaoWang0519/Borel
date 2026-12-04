"""Does a random direction in the model's own internal space make a coherent, still-strong style?

    python steer_probe.py states STATES.npz CHECKPOINT            # sample decision states (self-play)
    python steer_probe.py run OUT.jsonl CHECKPOINT ARMS.json --deals N [--states STATES.npz]

An arm is {name, kind, seed, alpha}. The steered player is the same frozen
checkpoint with one fixed change for the whole run:
  state_iso  decision state + alpha * |state| * v,  v a random unit vector
  state_cov  the same, v drawn with the covariance of real decision states
             (a direction along which real positions differ), then normalised
  readout    last scoring layer weight + alpha * |w| * v  (a random linear taste
             over the scorer's own last hidden features)
  base       no change
Rounds are duplicate rounds against DanLM v1 on the standard deal set (seed
2026111001), recorded with .work/habit-reading-2026-12-03/record.py. At every
decision of ours the record's "m" view is the UNSTEERED model's opinion, so
m.top[0] is what the base model would have played there. No training.
"""
from __future__ import annotations

import argparse, copy, json, multiprocessing, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "habit-reading-2026-12-03"))
import record as rec  # noqa: E402

_W: dict = {}


def steer(policy, arm: dict, cov_root):
    """A shallow copy of ``policy`` whose actor carries the arm's fixed change; .view is the base."""
    import torch

    if arm["kind"] == "base":
        policy.view = policy
        return policy
    actor = copy.deepcopy(policy.actor)
    g = torch.Generator().manual_seed(int(arm["seed"]))
    alpha = float(arm["alpha"])
    if arm["kind"] in ("state_iso", "state_cov"):
        width = actor.config.state_width
        z = torch.randn(width, generator=g)
        v = z if arm["kind"] == "state_iso" else torch.as_tensor(cov_root, dtype=torch.float32) @ z
        v = v / v.norm()
        original = actor.decision_states

        def decision_states(encoded, inputs, collect=None):
            st = original(encoded, inputs, collect)
            return st + alpha * st.norm(dim=-1, keepdim=True) * v

        actor.decision_states = decision_states
    elif arm["kind"] == "readout":
        w = actor.fusion[-1].weight
        v = torch.randn(w.shape, generator=g)
        with torch.no_grad():
            w.add_(alpha * w.norm() * v / v.norm())
    else:
        raise ValueError(arm["kind"])
    steered = copy.copy(policy)
    steered.actor = actor
    steered.view = policy
    return steered


class SteeredRecorder(rec.Recorder):
    """Plays the steered policy; the per-decision model view stays the base model's."""

    def model_view(self, actions, played):
        playing = self.our_policy
        self.our_policy = playing.view
        try:
            return super().model_view(actions, played)
        finally:
            self.our_policy = playing


def _init(checkpoint: str, states: str | None) -> None:
    rec._init(checkpoint)
    _W.update(rec._W)
    _W["cov_root"] = None
    if states:
        _W["cov_root"] = np.load(states)["root"]
    _W["arms"] = {}


def _run(items: list[dict]) -> list[dict]:
    out = []
    for item in items:
        arm = item["arm"]
        if arm["name"] not in _W["arms"]:
            _W["arms"][arm["name"]] = steer(_W["policy"], arm, _W["cov_root"])
        policy = _W["arms"][arm["name"]]
        rnd = SteeredRecorder(rec.deal_from_json(item["deal"]), tuple(item["seats"]), policy,
                              _W["danlm"], random.Random(item["seed"]), diff=False,
                              round_id=item["id"])
        rnd.critic = _W["critic"]
        record = rnd.play()
        record.update(id=item["id"], deal=item["index"], seating=item["seating"], arm=arm["name"])
        out.append(record)
    return out


def sample_states(out: str, checkpoint: str, matches: int = 6) -> None:
    """Decision states of the base model in its own self-play; saves a covariance square root."""
    import torch
    from eval.arena import play_matches
    from eval.policies import load_policy

    torch.set_num_threads(4)
    policy = load_policy(checkpoint)
    seen = []
    original = policy.actor.decision_states

    def decision_states(encoded, inputs, collect=None):
        st = original(encoded, inputs, collect)
        seen.append(st.detach().clone())
        return st

    policy.actor.decision_states = decision_states
    play_matches(policy, policy, range(matches), 2026120320)
    x = torch.cat(seen).double()
    x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:20000]]
    mean = x.mean(0)
    cov = torch.cov((x - mean).T)
    evals, evecs = torch.linalg.eigh(cov)
    root = (evecs * evals.clamp(min=0).sqrt()) @ evecs.T
    top = (evals.flip(0) / evals.sum()).cumsum(0)
    np.savez(out, root=root.float().numpy(), mean=mean.float().numpy(),
             norm=float(x.norm(dim=1).mean()), n=len(x))
    print(f"{len(x)} states, width {x.shape[1]}, mean norm {x.norm(dim=1).mean():.2f}, "
          f"centred norm {(x - mean).norm(dim=1).mean():.2f}; variance in top 8/32/128 directions: "
          f"{top[7]:.2f}/{top[31]:.2f}/{top[127]:.2f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("states", "run"))
    ap.add_argument("out"); ap.add_argument("checkpoint"); ap.add_argument("arms", nargs="?")
    ap.add_argument("--deals", type=int, default=200)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--states")
    a = ap.parse_args()
    if a.mode == "states":
        sample_states(a.out, a.checkpoint)
        return 0
    arms = json.load(open(a.arms))
    seed = 2026111001
    items = []
    for arm in arms:
        for i, deal in enumerate(rec.generate_deals(a.deals, seed, 0.5)):
            payload = rec.deal_to_json(deal)
            for seating, seats in (("a", ["ours", "danlm", "ours", "danlm"]),
                                   ("b", ["danlm", "ours", "danlm", "ours"])):
                items.append(dict(id=f"{arm['name']}/deal-{i}/{seating}", index=i, seating=seating,
                                  deal=payload, seed=seed + i, seats=seats, arm=arm))
    batches = [items[k:k + 4] for k in range(0, len(items), 4)]
    start = time.monotonic()
    net: dict = {}
    with open(a.out, "w") as sink, ProcessPoolExecutor(
            a.workers, mp_context=multiprocessing.get_context("fork"),
            initializer=_init, initargs=(a.checkpoint, a.states)) as pool:
        for done, part in enumerate(pool.map(_run, batches), 1):
            for r in part:
                if r["status"] == "ok":
                    t = net.setdefault(r["arm"], [0, 0])
                    t[0] += r["rewards"][0 if r["seats"][0] == "ours" else 1]
                    t[1] += 1
                sink.write(json.dumps(r, separators=(",", ":")) + "\n")
            if done % 100 == 0:
                print(f"{done}/{len(batches)} batches, {time.monotonic() - start:.0f}s", flush=True)
    for name, (s, n) in net.items():
        print(f"{name:24s} {s / n:+.3f} levels/round over {n}")
    print(f"{time.monotonic() - start:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
