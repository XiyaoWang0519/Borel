import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from buffer import SequenceRolloutBuffer

kwargs = dict(
    keep=np.ones(2, bool),
    env_id=np.arange(2),
    match_id=np.array([0, 0]),
    round_index=np.zeros(2, int),
    seat=np.array([0, 2]),
    phase=np.full(2, 3),
    obs=np.zeros((2, 3), np.uint8),
    hidden=np.zeros((2, 162), np.uint8),
    cand=np.zeros((4, 4), np.uint8),
    offsets=np.array([0, 2, 4]),
    chosen=np.array([1, 0]),
    logp=np.zeros(2, "f"),
    prefix=np.zeros(2, int),
    version=1,
    rule_choice=np.array([1, 1]),
    cand_probs=np.full(4, 0.5, "f"),
)
for adjust in [
    dict(rule_choice=[0, 2]),
    dict(cand_probs=[0, 1, float("nan"), 0]),
    dict(match_id=[0, 3]),
    dict(cand=np.empty((3, 4), np.uint8)),
]:
    buf = SequenceRolloutBuffer(obs_dim=3, act_dim=4)
    buf.add_step(**kwargs)
    try:
        buf.add_step(**(kwargs | adjust))
    except Exception as e:
        print(type(e).__name__, str(e))
    else:
        raise AssertionError
    buf.add_step(**kwargs)
    for env in range(2):
        buf.finish_round(env, 0, 0, [1, -1, 1, -1])
    print(len(buf), buf.completed_rows().tolist(), flush=True)
