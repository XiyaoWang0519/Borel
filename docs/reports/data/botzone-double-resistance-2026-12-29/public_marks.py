"""Facts implied by the declared double resistance, without an opponent hand."""

from __future__ import annotations

import numpy as np

# gd observation layout. Red joker bits in relative order: next, partner, previous.
HOLD = slice(1687 + 53, 1849, 54)
UNSEEN = slice(108 + 53, 216, 54)
LEFT = slice(648, 732)
ROLE = slice(1433, 1438)


def mask(observation):
    public = np.array(observation, dtype=np.float32, copy=True)
    public[..., HOLD] = 0
    return public


def deduce(public):
    """Only for a known double resistance. Returns one bit per other seat."""
    assert public.shape[-1] == 1849 and not public[..., HOLD].any()
    role = np.argmax(public[..., ROLE], axis=-1)
    assert np.all(role < 4) and np.all(public[..., ROLE].sum(-1) == 1)
    unseen = public[..., UNSEEN].sum(-1)
    left = public[..., LEFT].reshape(public.shape[:-1] + (3, 28)).argmax(-1)
    payer = role >= 2
    return np.stack(
        (~payer & (unseen > left[..., 2]), payer & (unseen > 0), ~payer & (unseen > left[..., 0])),
        axis=-1,
    )


def check():
    """Compare the closed form with all nonempty sets of feasible assignments."""
    cases, count = [], 0
    for role in range(4):
        for unseen in range(3):
            for left in range(28):
                for right in range(28):
                    for partner in (0, 1, 2, 27):
                        assignments = (
                            [(0, unseen, 0)]
                            if role >= 2
                            else [(j, 0, unseen - j) for j in range(unseen + 1)]
                        )
                        feasible = [
                            a for a in assignments if a[0] <= left and a[1] <= partner and a[2] <= right
                        ]
                        if feasible:
                            cases.append(
                                (role, unseen, (left, partner, right), np.min(feasible, axis=0) > 0)
                            )
    rng = np.random.default_rng(29)
    for start in range(0, len(cases), 512):
        rows = cases[start : start + 512]
        public = rng.integers(2, size=(len(rows), 1849), dtype=np.int8)
        public[:, ROLE] = 0
        public[:, LEFT] = 0
        for r, (role, n, sizes, _) in zip(public, rows, strict=True):
            r[ROLE][role] = 1
            r[UNSEEN] = [n > 0, n > 1]
            r[LEFT].reshape(3, 28)[range(3), sizes] = 1
        expected = [x[3] for x in rows]
        assert np.array_equal(deduce(mask(public)), expected)
        public[:, HOLD] = 1 - public[:, HOLD]
        assert np.array_equal(deduce(mask(public)), expected)
        count += len(rows)
    print("feasible counts and both bit patterns", count)


if __name__ == "__main__":
    check()
