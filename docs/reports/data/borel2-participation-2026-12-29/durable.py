"""Check resumed telemetry against the real writer's saved progress without touching its weights."""
import json
import sys
import warnings
import torch
from train.history_resume import _check_snapshot_coverage

# Only load a trusted local training checkpoint after checking its digest.
state = torch.load(sys.argv[1], mmap=True, weights_only=False, map_location='cpu')
old = state["progress"]
steps = [c['at_update'] for c in state.get('source_changes', [])]
progress = old.copy()
with warnings.catch_warnings():
    warnings.simplefilter('error')
    _check_snapshot_coverage(progress, state["source_changes"])
assert progress == old
m = dict(updates=16824, global_snapshot_counts_since_update=12506, global_snapshot_decisions=104395927, global_snapshot_seat_matches=452307)
assert m.items() <= old.items()
out = dict(changes=steps, source=state["run_identity"]["source"]["source_sha256"], **m)
print(json.dumps(out,indent=2))
