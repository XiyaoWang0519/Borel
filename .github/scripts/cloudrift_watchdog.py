#!/usr/bin/env python3
"""Turn off a rented CloudRift training machine once its training has stopped.

Run by .github/workflows/cloudrift-watchdog.yml on a schedule. The machine
keeps billing after the trainer exits, so something outside it has to end the
rental. Decision, in order:

1. The instance is not active any more: nothing to do.
2. The run's status.json on the HF dataset repo (written every 10 minutes by the
   heartbeat on the machine) says "exited": the trainer is gone and the final
   upload is over. Terminate.
3. The hard stop time has passed. Terminate.
4. The heartbeat is older than STALE_SECS and the W&B run has not logged for
   as long either: the machine is unreachable or everything on it is dead.
   Terminate. If W&B is still receiving updates, only the heartbeat is broken:
   leave the machine alone and fail this job so the owner is told.

DRY_RUN=1 prints the decision without terminating. Standard library only,
plus huggingface_hub and wandb for the two reads. Nothing here prints a
credential, the repository name or the account name.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

API = "https://api.cloudrift.ai"
BILLING = ("Active", "Initializing")


def say(message: str) -> None:
    print(message, flush=True)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as stream:
            stream.write(message + "\n\n")


def cloudrift(path: str, data: dict) -> dict:
    body = json.dumps({"version": "~upcoming", "data": data}).encode()
    request = urllib.request.Request(API + path, data=body, method="POST", headers={
        "Content-Type": "application/json", "X-API-Key": os.environ["CLOUDRIFT_API_KEY"]})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            text = response.read().decode()
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"CloudRift {path}: HTTP {error.code}") from None
    return json.loads(text) if text.strip() else {}


def instance_status(instance_id: str) -> str | None:
    found = cloudrift("/api/v1/instances/list", {"selector": {"ById": [instance_id]}})
    rows = found.get("data", {}).get("instances", [])
    return rows[0]["status"] if rows else None


def read_heartbeat() -> dict | None:
    from huggingface_hub import hf_hub_download
    try:
        path = hf_hub_download(os.environ["HF_REPO"], os.environ["HF_PREFIX"] + "status.json",
                               repo_type="dataset", token=os.environ.get("HF_TOKEN") or None,
                               force_download=True)
    except Exception as error:
        say(f"heartbeat: could not read status.json ({type(error).__name__})")
        return None
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def wandb_last_log_age() -> float | None:
    """Seconds since the W&B run last logged a training update; None when unknown."""
    try:
        import wandb
        api = wandb.Api(timeout=60)
        run = api.run(f"{api.default_entity}/{os.environ.get('WANDB_PROJECT', 'guanzero')}/"
                      f"{os.environ['WANDB_RUN_ID']}")
        stamp = run.summary.get("_timestamp")
        return None if stamp is None else time.time() - float(stamp)
    except Exception as error:
        say(f"W&B: could not read the run ({type(error).__name__})")
        return None


def terminate(instance_id: str, reason: str) -> int:
    if os.environ.get("DRY_RUN") == "1":
        say(f"DRY RUN: would terminate the machine ({reason}).")
        return 0
    say(f"Terminating the machine: {reason}.")
    cloudrift("/api/v1/instances/terminate", {"selector": {"ById": [instance_id]}})
    for _ in range(12):
        time.sleep(10)
        status = instance_status(instance_id)
        if status not in BILLING:
            say(f"Machine status is now {status}: billing has stopped.")
            return 0
    say("The machine still shows as active two minutes after the terminate call. Check by hand.")
    return 1


def main() -> int:
    if not os.environ.get("CLOUDRIFT_API_KEY", "").strip():
        # Exit 0: a failed run every 15 minutes would only bury the owner in mail.
        say("The CLOUDRIFT_API_KEY secret is not set: the watchdog cannot see or stop the machine.")
        return 0
    instance_id = os.environ["CLOUDRIFT_INSTANCE_ID"].strip()
    stale_secs = int(os.environ.get("STALE_SECS", "7200"))
    status = instance_status(instance_id)
    if status not in BILLING:
        say(f"Machine status: {status}. Nothing to do.")
        return 0

    beat = read_heartbeat()
    age = None if beat is None else time.time() - float(beat.get("time", 0))
    if beat is not None:
        say(f"Heartbeat: state={beat.get('state')} update={beat.get('update')} "
            f"decisions={beat.get('decisions')} age={age / 60:.0f} min "
            f"exit={json.dumps(beat.get('exit'))} halt={beat.get('halt')}")
    if beat is not None and beat.get("state") == "exited" and age < stale_secs:
        return terminate(instance_id, f"training has exited ({json.dumps(beat.get('exit'))}, "
                                      f"last update {beat.get('update')})")

    hard_stop = os.environ.get("HARD_STOP_UTC", "").strip()
    if hard_stop:
        limit = datetime.strptime(hard_stop, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) >= limit:
            return terminate(instance_id, f"hard stop time {hard_stop} has passed")

    if age is None or age >= stale_secs:
        logged = wandb_last_log_age()
        if logged is None:
            say("Heartbeat is missing or stale and W&B could not be read. Not terminating; check by hand.")
            return 1
        say(f"W&B last logged an update {logged / 60:.0f} min ago.")
        if logged >= stale_secs:
            return terminate(instance_id, "no heartbeat and no W&B update for "
                                          f"{min(age or logged, logged) / 60:.0f} min or more")
        say("Heartbeat is missing or stale but W&B is still receiving updates: the machine is "
            "training, the heartbeat is broken. Not terminating; fix the heartbeat.")
        return 1

    say("Training is running. Nothing to do.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
