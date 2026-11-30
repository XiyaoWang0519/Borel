"""Archived schema-1 round logs keep loading."""

import numpy as np


def test_schema_one_rounds_still_load(tmp_path):
    """Archived schema-1 datasets keep loading after the schema 2 change."""
    from train.buffer import Decision
    from train.logs import TOKEN_DIM, save_round

    tokens = np.zeros((2, TOKEN_DIM), dtype=np.uint8)
    tokens[np.arange(2), np.arange(2)] = 1
    decisions = [Decision(np.zeros(1849, np.uint8), np.zeros(154, np.uint8),
                          np.zeros((3, 54), np.uint8), seat=i, phase=3, prefix=i)
                 for i in range(2)]
    path = tmp_path / "legacy.npz"
    save_round(path, decisions, list(tokens), group="legacy")
    with np.load(path, allow_pickle=False) as record:
        assert int(record["schema_version"]) == 1
        assert "styles" not in record.files
