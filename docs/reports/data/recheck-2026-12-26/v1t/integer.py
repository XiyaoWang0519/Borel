"""Diagnose V1T integer accumulation, without changing any on-disk model.

Run from the repository root with PYTHONPATH=python:oracle:. and V1T_ONNX
set. Requires the engine, NumPy, onnx (tested with 1.24.0) and onnxruntime
(1.30.0). Use one BLAS thread. Compare raw argmax after matching legal
actions by encoding, independently of the player's tie-breaking rule.
"""
import json

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort

from eval.v1t import encoder
from eval.v1t.player import V1TPlayer, default_model_path
from tests.helpers import dense, recorded_rounds, replay


def session(source, observe=False):
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = opts.intra_op_num_threads = 1
    if observe:
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(source, opts, providers=["CPUExecutionProvider"])


def inputs():
    for rnd in recorded_rounds("v1t_reference.json.gz"):
        player = V1TPlayer(lambda rows: np.zeros(len(rows), np.float32))
        for ours, ref in replay(rnd, player):
            scores = {dense(a, encoder.DIM_PLAY).tobytes(): q
                      for a, q in zip(ref["actions"], ref["q"], strict=True)}
            legal = ours.rows[:, encoder.DIM_STATE:]
            yield ours.rows, np.array([scores[row.tobytes()] for row in legal])


def check(engine, weights, default=None):
    n = wrong = changed = agree = 0
    max_error = 0
    counts = np.zeros((len(weights), 5), dtype=np.int64)
    for x, q in inputs():
        obs = engine.run(None, {"input": x})
        n += 1
        if default is not None:
            agree += int(np.array_equal(obs[0], default.run(None, {"input": x})[0]))
        diff = np.abs(obs[0] - q)
        wrong += int((diff > 1e-4 + 1e-4 * np.abs(q)).sum())
        changed += int(np.argmax(obs[0]) != np.argmax(q))
        max_error = max(max_error, float(diff.max()))
        for i, w in enumerate(weights):
            a, _, z, y = obs[1 + 4*i:5 + 4*i]
            exact = (a.astype(np.float32) - float(z)) @ w
            mismatch = exact - y
            idx = np.where(mismatch != 0)
            count = len(idx[0])
            counts[i, 0] += y.size
            counts[i, 1] += count
            counts[i, 2] += int(count > 0)
            counts[i, 3] = max(counts[i, 3], int(np.max(np.abs(mismatch))))
            if count:
                products = a[idx[0]].astype(np.int32) * w.T[idx[1]].astype(np.int32)
                pairs = products[:, ::2] + products[:, 1::2]
                err = (pairs - pairs.clip(-32768, 32767)).sum(1)
                counts[i, 4] += int(np.sum(err == mismatch[idx]))
    return dict(decisions=n, identical_default_Q=agree if default is not None else None,
                above_tolerance=wrong, raw_argmax_changes=changed, max_abs_error=max_error,
                columns=["total", "wrong", "decisions_with_wrong", "max_integer_error",
                         "explained_by_pair_saturation"], layers=counts.tolist())


def main() -> None:
    path = default_model_path()
    model = onnx.load(path)
    params = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    weights = [params[f"q_net.{i*2}.weight_quantized"].astype(np.float32) for i in range(6)]
    # Each float32 GEMM partial sum fits exactly, even with arbitrary summation order.
    assert all(np.max(np.sum(np.abs(w), axis=0) * 255) < 2**24 for w in weights)
    assert all(params[f"q_net.{i*2}.weight_zero_point"] == 0 for i in range(6))
    for node in model.graph.node:
        if node.op_type in ("DynamicQuantizeLinear", "MatMulInteger"):
            for name in node.output:
                model.graph.output.append(onnx.ValueInfoProto(name=name))
    native = session(model.SerializeToString(), observe=True)
    # Shift both the weight and its zero point. Their difference stays unchanged.
    for tensor in model.graph.initializer:
        a = numpy_helper.to_array(tensor)
        if a.dtype == np.int8:
            shifted = (a.astype(np.int32) + 128).astype(np.uint8)
            tensor.CopyFrom(numpy_helper.from_array(shifted, tensor.name))
    unsigned = session(model.SerializeToString(), observe=True)
    result = dict(version=ort.__version__, native=check(native, weights, session(str(path))),
                  unsigned=check(unsigned, weights))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
