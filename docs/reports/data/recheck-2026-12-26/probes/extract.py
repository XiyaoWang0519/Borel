"""Rebuild missing readout inputs from trusted local archives. Keep the cache private.

Run from the project root with the project Python and PYTHONPATH=python:oracle:.
Pass --root pointing to .work and --cache pointing outside the source tree.
By default take one match in ten per group for the expensive model forwards.
The archived final top-two contrast and its labels always cover all old points.
"""
import argparse
import gzip
import hashlib
import io
import json
import pickle
import tarfile
from pathlib import Path

import gd
import numpy as np
import torch

from eval.history_policy import HistoryPolicy
from eval.rerun import RerunPoint, SeatRerunner, stream_from_record

MODELS = {
    "68722": "close1217/u068722.slim.pt",
    "36456": "theorem-step-2026-12-13/models/u036456.slim.pt",
    "5828": "h2h-tiers-2026-12-08/hf/scale-c-2026-12-07/slim/u005828.slim.pt",
}
OLD_SHA = "5ee66fe85929d24493cd8b259669dc44c715e57f3bc81859b75627fdaf3df709"


def checked(path: Path, digest: str) -> tarfile.TarFile:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Wrong archive {path.name}")
    return tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz")


def load(root: Path, meta: dict) -> tuple[dict, list, np.ndarray]:
    folder = root / "neurons1218"
    with checked(folder / "outputs/trials.tgz", meta["evidence_sha256"]["trials.tgz"]) as files:
        held = np.load(io.BytesIO(files.extractfile("held.npz").read()))
        data = {k: held[k] for k in ("g", "match", "hand", "beat", "first", "follow", "diff", "key", "tag")}
    pts = []
    rng = np.random.default_rng(182514)
    with checked(folder / "analysis.tgz", OLD_SHA) as old, checked(
        folder / "outputs/seeds.tgz", meta["evidence_sha256"]["seeds.tgz"]
    ) as new:
        for group in range(11):
            raw = (old.extractfile(f"verified{group}.pkl") if group < 8 else
                   new.extractfile(f"fresh{(5828,36456,68722)[group-8]}.pkl"))
            for item in pickle.load(raw)["points"]:
                p = RerunPoint.from_record(item)
                i = len(pts)
                assert data["g"][i] == group and p.key == data["key"][i]
                assert data["match"][i] == 1000 * group + p.match
                nonpass = [k for k, a in enumerate(p.candidates) if a[0] != "Pass"]
                k = int(rng.choice(nonpass))
                if len(nonpass) == len(p.candidates):
                    rng.choice([j for j in nonpass if j != k])  # preserve original RNG stream
                prob = p.probs.copy()
                prob[p.top] = -1
                pts.append((p, [k, p.top, int(prob.argmax())]))
        pairs = np.load(io.BytesIO(old.extractfile("pair.npy").read()))
    assert len(pts) == 12434 and len(pairs) == 7271
    return data, pts, pairs


def inputs(eng: gd.Engine, p: RerunPoint, pick: list) -> tuple:
    s = p.match_state()
    acts = eng.legal_actions(s)
    assert [a.as_tuple() for a in acts] == p.candidates
    enc = np.array([eng.encode_action(a, s, p.seat) for a in acts], dtype=np.float32)
    return s, enc


@torch.inference_mode()
def forward(model: torch.nn.Module, engine: gd.Engine, ps: list) -> dict:
    policy = HistoryPolicy(model, device="cpu")
    batch = [inputs(engine, p, k) for p, k in ps]
    offsets = np.cumsum([0] + [len(x) for _, x in batch])
    obs = np.stack([s.observation(p.seat) for (s, _), (p, _) in zip(batch, ps)])
    inp = policy.batch_inputs([stream_from_record(p.stream) for p, _ in ps], np.arange(len(ps)),
                              np.array([p.seat for p, _ in ps]), obs,
                              np.concatenate([x for _, x in batch]), offsets,
                              round_index=np.array([p.round_index for p, _ in ps]))
    idx = torch.tensor(np.array([k for _, k in ps]) + offsets[:-1, None])
    router = model.candidate_router
    save = {}
    hooks = []

    def capture(layer, name, select):
        def hook(module, args, out):
            save[name] = select(args, out)
        hooks.append(layer.register_forward_hook(hook))

    capture(router.coda_norm, "x", lambda a, out: out[idx])
    capture(model.rank_encoder, "private", lambda a, out: out[0] if isinstance(out, tuple) else out)
    capture(model.output_norm, "read", lambda a, out: out)
    capture(router.rounds[0], "cand0", lambda a, out: a[1][idx[:, 0]])
    for j, layer in enumerate(router.rounds):
        capture(layer, f"cand{j+1}", lambda a, out: out[1][idx[:, 0]])
    ranks, history = model.rank_out(), []
    st = model.decision_states(None, inp, collect=history, rank_out=ranks)
    logits = model.candidate_logits(st, inp.cand, inp.offsets, rows=inp.rows, obs=inp.obs,
                                   rank_tokens=model.rank_tokens(ranks))
    for hook in hooks:
        hook.remove()
    x = save["x"][:, 0]
    ii = np.cumsum([p.round_index + 1 for p, _ in ps]) - 1
    jj = [int((p.stream["rounds"] == p.round_index).sum()) for p, _ in ps]
    save.update(public=history[0][0][ii, jj], state=st, scores=logits[idx],
                hiddenlast=router.score_head[:2](x), belief=model.belief_logits(st).softmax(-1),
                lead=model.lead_head(x).softmax(-1), resp=model.response_head(x).softmax(-1))
    result = {k: v.numpy() for k, v in save.items()}
    probs, other, changed = [], [], []
    for (_, pick), lo, hi in zip(ps, offsets, offsets[1:]):
        ll = logits[lo:hi].double().numpy()
        prob = np.exp(ll - ll.max())
        probs.append(prob[pick] / prob.sum())
        changed.append(ll.argmax() != pick[1])
        ll[pick[0]] = -np.inf
        other.append(ll.max())
    result.update(prob=np.array(probs), other=np.array(other), changed=np.array(changed))
    return result


def extract(args: argparse.Namespace, meta: dict, z: dict, pts: list, pairs: np.ndarray) -> None:
    keep = np.flatnonzero(z["match"] % 1000 % args.stride == 0)
    for age in args.ages:
        path = args.root / MODELS[age]
        runner = SeatRerunner.from_checkpoints({age: str(path)})
        identity = runner.identities[age]
        assert all(identity[k] == meta["identities"][age][k] for k in ("model_digest", "policy_id"))
        chunks = []
        for j in range(0, len(keep), 32):
            if j % 160 == 0:
                print(age, j, len(keep), flush=True)
            chunks.append(forward(runner.actors[age], runner.engine, [pts[i] for i in keep[j:j+32]]))
        result = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        assert all(np.isfinite(v).all() for v in result.values())
        old = keep < len(pairs)
        if age == "68722":
            err = np.abs(result["x"][old, 2] - result["x"][old, 1] - pairs[keep[old]])
            print("pair MAE", err.mean(), flush=True)
            assert err.mean() < 1e-4
        np.savez(args.cache / f"{age}.npz", keep=keep, **result,
                 model_digest=identity["model_digest"], checkpoint_sha256=hashlib.file_digest(path.open("rb"), "sha256").hexdigest())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".work"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--ages", nargs="*", choices=MODELS, default=["68722", "36456"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.cache.mkdir(exist_ok=True, parents=True)
    meta = json.loads(gzip.decompress((Path(__file__).resolve().parents[2] / "theorem-neurons-2026-12-18.json.gz").read_bytes()))
    z, pts, pairs = load(args.root, meta)
    extract(args, meta, z, pts, pairs)


if __name__ == "__main__":
    main()
