"""Run the historical DanLM workflow's actual Python steps against an offline Hub."""
import json
import os
import sys
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/danlm-eval-bplus-auto.yml"
HISTORY = "run/eval_danlm_history.json"
LATEST = "run/latest.json"


class RemoteEntryNotFoundError(Exception):
    pass


def _step(job):
    block = WORKFLOW.read_text().split(f"\n  {job}:\n", 1)[1].split("<<'PYEOF'\n", 1)[1]
    source = dedent(block.split("\n          PYEOF", 1)[0])
    exec(compile(source, f"{WORKFLOW}:{job}", "exec"), {})


@pytest.fixture
def hub(tmp_path, monkeypatch):
    result = tmp_path / "result.json"
    result.write_text(json.dumps(dict(
        levels_per_round=0.1, levels_per_round_ci95=[0, 0.2], round_win_rate=0.55,
        scored_deals=5, round_legs=10, elapsed_seconds=1, shards=[{}, {}], checkpoint_sha256="abc",
    )))
    monkeypatch.setattr(sys, "argv", ["-", str(result)])
    monkeypatch.setattr(os, "environ", dict(
        HF_TOKEN="dummy", HF_REPO="dataset", HF_PREFIX="run/", DEALS="5", MACHINES="2",
        FORCE="false", PICK_UPDATES="", UPDATES="42", DECISIONS=str(42 * 65536),
        GITHUB_STEP_SUMMARY=str(tmp_path / "summary.md"),
    ))
    files = {}

    def download(repo, filename, *, repo_type, revision=None):
        assert repo == "dataset" and repo_type == "dataset"
        if filename not in files:
            raise RemoteEntryNotFoundError(filename)
        data = files[filename]
        if isinstance(data, Exception):
            raise data
        path = tmp_path / "download.json"
        path.write_text(data)
        return str(path)

    api = Mock()
    api.hf_hub_download.side_effect = download
    api.repo_info.return_value.sha = "a" * 40
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=lambda token: api, CommitOperationAdd=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", SimpleNamespace(
        RemoteEntryNotFoundError=RemoteEntryNotFoundError))
    return files, api


def test_explicit_update_bypasses_latest_and_milestones(hub, capsys):
    _, api = hub
    os.environ["PICK_UPDATES"] = "42"
    _step("plan")
    api.hf_hub_download.assert_not_called()
    output = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines())
    assert output["should_run"] == "true" and output["updates"] == "42"
    assert output["model_file"] == "run/slim/u000042.slim.pt" and not output["model_sha256"]
    assert int(output["decisions"]) == 42 * 65536
    assert json.loads(output["shards"]) == [
        {"index": 0, "offset": 0, "deals": 3}, {"index": 1, "offset": 3, "deals": 2}]


@pytest.mark.parametrize("missing", ["HF_TOKEN", "HF_REPO"])
def test_missing_configuration_fails_manual_dispatch(hub, missing):
    os.environ["PICK_UPDATES"] = "42"
    os.environ[missing] = ""
    with pytest.raises(SystemExit) as error:
        _step("plan")
    assert error.value.code


def test_latest_is_required_only_for_implicit_selection(hub):
    with pytest.raises(RemoteEntryNotFoundError):
        _step("plan")


def test_force_keeps_latest_identity_and_bypasses_thresholds(hub, capsys):
    files, api = hub
    os.environ["FORCE"] = "true"
    files[LATEST] = json.dumps(dict(updates=4, decisions=100, file="run/latest.pt", sha256="abc"))
    _step("plan")
    api.hf_hub_download.assert_called_once_with("dataset", LATEST, repo_type="dataset")
    output = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines())
    assert output["should_run"] == "true" and output["updates"] == "4"
    assert output["model_file"] == "run/latest.pt" and output["model_sha256"] == "abc"


@pytest.mark.parametrize("update, prior, run", [
    (1399, None, False), (1400, None, True), (1400, HISTORY, False),
    (1539, "run-milestones/eval_danlm_history.json", False), (1540, HISTORY, True),
])
def test_latest_obeys_both_history_folders(hub, capsys, update, prior, run):
    files, _ = hub
    files[LATEST] = json.dumps(dict(updates=update, decisions=100, file="run/latest.pt"))
    if prior:
        files[prior] = '[{"updates":1400}]'
    if run:
        _step("plan")
    else:
        with pytest.raises(SystemExit) as error:
            _step("plan")
        assert error.value.code == 0
    assert f"should_run={str(run).lower()}\n" in capsys.readouterr().out


@pytest.mark.parametrize("job", ["plan", "merge"])
@pytest.mark.parametrize("bad", [TimeoutError(), PermissionError(), FileNotFoundError(),
                                 "[", "{}", "[{}]", '[{"updates":42.5}]'])
def test_unreadable_history_aborts_without_publishing(hub, job, bad):
    files, api = hub
    files[LATEST] = json.dumps(dict(updates=1540, decisions=100, file="run/latest.pt"))
    files[HISTORY] = bad
    with pytest.raises(type(bad) if isinstance(bad, Exception) else ValueError):
        _step(job)
    api.upload_file.assert_not_called()
    api.create_commit.assert_not_called()


@pytest.mark.parametrize("first", [True, False])
def test_publish_result_and_history_together_at_read_revision(hub, first):
    files, api = hub
    if not first:
        files[HISTORY] = '[{"updates":99,"keep":1},{"updates":42,"old":true},{"updates":1}]'
    _step("merge")
    revision = api.repo_info.return_value.sha
    api.hf_hub_download.assert_called_once_with("dataset", HISTORY, repo_type="dataset", revision=revision)
    api.create_commit.assert_called_once()
    commit = api.create_commit.call_args.kwargs
    assert commit["parent_commit"] == revision
    writes = {op.path_in_repo: op.path_or_fileobj for op in commit["operations"]}
    assert set(writes) == {HISTORY, "run/eval/result.json"}
    history = json.loads(writes[HISTORY])
    assert [row["updates"] for row in history] == ([42] if first else [1, 42, 99])
    if not first:
        assert history[-1] == {"updates": 99, "keep": 1}
    row = next(row for row in history if row["updates"] == 42)
    assert row["file"] == "run/eval/result.json" and "old" not in row


def test_missing_revision_prevents_unconditional_write(hub):
    _, api = hub
    api.repo_info.return_value.sha = None
    with pytest.raises(SystemExit) as error:
        _step("merge")
    assert error.value.code
    api.create_commit.assert_not_called()
    api.upload_file.assert_not_called()


def test_concurrent_history_change_aborts_publication(hub):
    _, api = hub
    api.create_commit.side_effect = RuntimeError("parent commit changed")
    with pytest.raises(RuntimeError, match="parent commit changed"):
        _step("merge")
    api.create_commit.assert_called_once()
    api.upload_file.assert_not_called()
