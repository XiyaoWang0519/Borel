"""Run from the repository root with PYTHONPATH=python:oracle:. and the built gd extension."""
import json

import gd

from infra.history_artifacts import engine_digest
from train.history_ppo import environment_seed

TABLES = 128
RANKS = 8


def legacy(seed: int, update: int, rank: int) -> int:
    # db24f42, HistoryTrainer (rank zero) and HistoryDDPTrainer (other ranks).
    return seed + 1000 * update + 10_000_000 * rank


def starts(seed: int) -> list[int]:
    env = gd.VecEnv(num_envs=TABLES, num_threads=1, seed=seed)
    env.reset()
    assert env.pending().rows == TABLES
    return [env.row_state(i).hash() for i in range(TABLES)]


def probe(seed: int, first: int) -> dict:
    def session(formula, update):
        return [starts(formula(seed, update, rank)) for rank in range(RANKS)]

    def matches(earlier, later):
        return sum(a == b for r in range(1, RANKS)
                   for a, b in zip(earlier[r], later[r - 1], strict=True))

    old = session(legacy, first)
    new = session(environment_seed, first)
    result = dict(seed=seed, first_update=first, same_first_session=old == new)
    for gap in (10_000, 10_001):
        old_later = session(legacy, first + gap)
        new_later = session(environment_seed, first + gap)
        result[f"gap_{gap}"] = dict(
            legacy=matches(old, old_later), legacy_to_fixed=matches(old, new_later),
            fixed=matches(new, new_later),
            replay_identical=new_later == session(environment_seed, first + gap))
    return result


if __name__ == "__main__":
    print(json.dumps(dict(
        legacy_revision="db24f42", engine_source_digest=engine_digest(),
        unit="Equal initial VecEnv state hashes at the same table, earlier rank r vs later rank r-1.",
        ranks=RANKS, tables_per_rank=TABLES, comparisons_per_gap=(RANKS - 1) * TABLES,
        scope="Exact counts for synthetic starts. Later play and training outcomes were outside the test.",
        effect="Update zero is unchanged. Resuming at a positive update changes deals even on rank zero.",
        probes=[probe(2026122101, 0), probe(2026122193, 3720)],
    ), indent=2))
