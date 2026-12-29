"""Compare complete hidden allocations on fixed hand sizes using only NumPy."""

from __future__ import annotations

import itertools
import math
import numpy as np

LOG_FACTORIAL = np.array([math.lgamma(i + 1) for i in range(82)])


def softmax(logits: np.ndarray) -> np.ndarray:
    scores = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return scores / scores.sum(axis=-1, keepdims=True)


def adjust(logits: np.ndarray, unseen: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Set empty seats to zero and match expected counts by column rescaling.

    This alters the one-copy scores. It leaves the conditional law of whole
    deals unchanged: every feasible deal uses each seat factor equally often.
    """
    present = sizes > 0
    logits = np.where(present[:, None, :], logits, -np.inf).astype(np.float64)
    # The Hessian is a graph Laplacian. Fix its null direction and put
    # identity entries at absent seats so the same solve covers two players.
    active = present.astype(np.float64)
    gauge = active[:, :, None] * active[:, None, :] / 3 + (~present)[:, :, None] * np.eye(3)
    for _ in range(64):
        scores = softmax(logits)
        weighted = scores * unseen[:, :, None]
        total = weighted.sum(1)
        residual = sizes - total
        if np.abs(residual).max() < 1e-10:
            return scores
        hessian = np.eye(3) * total[:, :, None] - scores.transpose(0, 2, 1) @ weighted
        step = np.linalg.solve(hessian + gauge, residual[..., None])[..., 0]
        # Limit the largest change in log weight when the model is near certain.
        step /= np.maximum(1.0, np.max(np.abs(step), axis=1, keepdims=True) / 1.5)
        logits += step[:, None, :]
    raise ArithmeticError("failed to match public hand sizes")


def coefficient(prob: np.ndarray, unseen: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Probability independent copies land on exactly these public sizes.

    For one copy with probabilities u,v,w multiply by (u*x + v*y + w).
    The requested coefficient of the product fixes both x and y exponents.
    The third count is implicit. Rows may have different numbers of copies.
    """
    n = len(unseen)
    count = unseen.sum(1, dtype=np.int64)
    assert prob.shape == (n, 54, 3) and np.array_equal(count, sizes.sum(1))
    # Use the two smallest counts as explicit axes and pad with factors of 1.
    order = sizes.argsort(axis=1)
    sizes = np.take_along_axis(sizes, order, axis=1)
    prob = np.take_along_axis(prob, order[:, None, :], axis=2)
    dense = np.zeros((count.max(), 3, n))
    dense[:, 2, :] = 1
    for i, t in enumerate(count):
        dense[:t, :, i] = np.repeat(prob[i], unseen[i], axis=0)
    table = np.zeros((int(sizes[:, 0].max()) + 1, int(sizes[:, 1].max()) + 1, n))
    table[0, 0] = 1
    for a, b, c in dense:
        step = table * c
        step[1:] += table[:-1] * a
        step[:, 1:] += table[:, :-1] * b
        table = step
    result = table[sizes[:, 0], sizes[:, 1], np.arange(n)]
    assert (result > 0).all() and (result <= 1 + 1e-12).all()
    return result


def weighted_log(prob: np.ndarray, truth: np.ndarray) -> np.ndarray:
    assert not np.any((prob <= 0) & (truth > 0))
    return (truth * np.log(np.where(prob > 0, prob, 1))).sum((1, 2))


def joint(prob: np.ndarray, unseen: np.ndarray, sizes: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Log probability ratio to uniform for observed assignments, in nats per deal."""
    assert np.array_equal(truth.sum(1), sizes)
    assert np.array_equal(truth.sum(2), unseen)
    log_z = np.log(coefficient(prob, unseen, sizes))
    log_count = LOG_FACTORIAL[sizes.sum(1)] - LOG_FACTORIAL[sizes].sum(1)
    return weighted_log(prob, truth) - log_z + log_count


def shuffle(unseen: np.ndarray, sizes: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Negative control. Condition only on facts visible to the mover."""
    out = np.zeros((len(ids), 54, 3), dtype=np.uint8)
    for j, i in enumerate(ids):
        seats = np.repeat(np.arange(3), sizes[j])
        np.random.default_rng(3294100000 + int(i)).shuffle(seats)
        faces = np.repeat(np.arange(54), unseen[j])
        np.add.at(out[j], (faces, seats), 1)
    return out


def test_small() -> dict:
    """Exhaust small assignment spaces, including equal copies and empty seats."""
    rng = np.random.default_rng(3294010000)
    unseen = np.zeros((7, 54), np.uint8)
    unseen[:, :5] = [
        [2, 1, 1, 1, 2],
        [0, 1, 0, 1, 0],
        [0, 2, 1, 0, 1],
        [1, 0, 2, 1, 1],
        [2, 2, 2, 0, 0],
        [1, 1, 0, 1, 2],
        [1, 1, 1, 1, 0],
    ]
    sizes = np.array(
        [[3, 1, 3], [0, 1, 1], [1, 3, 0], [2, 2, 1], [1, 2, 3], [0, 0, 5], [1, 1, 2]], np.uint8
    )
    logits = rng.normal(size=(len(sizes), 54, 3))
    truth = shuffle(unseen, sizes, np.arange(len(sizes)))
    raw = softmax(logits)
    balanced = adjust(logits, unseen, sizes)
    ref = joint(raw, unseen, sizes, truth)
    np.testing.assert_allclose(joint(balanced, unseen, sizes, truth), ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(joint(raw * 0 + 1 / 3, unseen, sizes, truth), 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        joint(softmax(logits + rng.normal(size=(len(unseen), 1, 3))), unseen, sizes, truth),
        ref,
        rtol=0,
        atol=1e-12,
    )
    checks = 0
    error = 0.0
    for i in range(len(sizes)):
        faces = np.repeat(np.arange(54), unseen[i])
        possible = []
        expected = []
        for seats in itertools.product(range(3), repeat=len(faces)):
            if np.array_equal(np.bincount(seats, minlength=3), sizes[i]):
                weight = float(np.prod(raw[i, faces, seats]))
                possible.append(weight)
                x = np.zeros((54, 3), np.uint8)
                np.add.at(x, (faces, np.array(seats)), 1)
                if np.array_equal(x, truth[i]):
                    expected.append(weight)
        ratio = sum(expected) / sum(possible) / (len(expected) / len(possible))
        error = max(error, abs(ref[i] - math.log(ratio)))
        checks += len(possible)
    assert error < 1e-12
    return dict(examples=len(sizes), assignments=checks, largest_error=error)


if __name__ == "__main__":
    print(test_small())
