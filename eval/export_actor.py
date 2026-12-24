"""Export a trusted history checkpoint for inference with all its prediction heads.

    python -m eval.export_actor CHECKPOINT.pt OUT.actor.pt
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

import torch

from eval.history_policy import ACTOR_FORMAT, load_history_policy, load_history_policy_payload
from train.ckpt import load_checkpoint
from train.history_policy_config import config_record


def export_actor(source: Path, output: Path) -> dict:
    """Read once, verify the serialized actor, then publish without replacing any file."""
    if not output.name.endswith(".actor.pt"):
        raise ValueError("use an .actor.pt output name")
    if output.exists():
        raise FileExistsError(output)
    payload = load_checkpoint(source, "cpu")
    policy = load_history_policy_payload(source, payload)
    artifact = {k: payload[k] for k in ("stage", "lineage", "seed", "init", "teacher",
                                         "token_schema", "run_identity") if k in payload}
    artifact.update(artifact=ACTOR_FORMAT, policy_id=policy.policy_id,
                    model_config=config_record(policy.actor.config), model=policy.actor.state_dict(),
                    config={"tribute_policy": policy.tribute_policy,
                            "wild_usage": payload["config"].get("wild_usage", "all")},
                    progress={k: payload["progress"][k] for k in ("updates", "decisions")
                              if k in payload["progress"]})
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "export.actor.pt"
        torch.save(artifact, staged)
        if load_history_policy(staged).policy_id != policy.policy_id:
            raise ValueError("exported actor differs from the source")
        os.link(staged, output)
    return dict(file=str(output), bytes=output.stat().st_size, checkpoint_id=policy.checkpoint_id,
                policy_id=policy.policy_id, tribute_policy=policy.tribute_policy)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(export_actor(args.checkpoint, args.output), indent=2))


if __name__ == "__main__":
    main()
