"""One tiny CPU update under each of the two formal release sources and today's source."""
from pathlib import Path
import json
import sys
import torch

from tests.support.models import small_config
from train.history_ppo import HistoryTrainer

out = Path(sys.argv[1])
resume = Path(sys.argv[2]) if len(sys.argv) > 2 else None
torch.set_num_threads(1)
config = small_config(updates=5, num_envs=2, steps_per_update=160, snapshot_probability=1, torch_threads=1)
runner = HistoryTrainer(config, out, resume=resume, allow_source_change=True)
if resume is None:
    runner.population.snapshot(0)
old = runner.population.metrics()["snapshot_decisions"]
line = runner.update()
runner.save()
data = dict(
    source=runner.run_identity["source"]["source_sha256"], update=line["update"],
    local=line["population"]["snapshot_decisions"],
    step=line["population"]["snapshot_decisions"] - old,
    written_global=line.get("global_snapshot_decisions"),
    progress={key: value for key, value in runner.progress.items() if "global_snapshot" in key},
    samples=line["update_samples"], minibatches=line["minibatches"],
    seats=line["population"]["snapshot_seat_matches"],
    changes=[item["at_update"] for item in runner.source_changes],
)
print(json.dumps(data))
(out / "result.json").write_text(json.dumps(data, indent=2))
