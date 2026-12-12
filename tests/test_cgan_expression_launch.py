import json
import subprocess

import pytest
import torch

from scripts.train import cgan_expression_scale as train


@pytest.mark.parametrize("code", [0, 1])
def test_training_requires_successful_smoke_and_preserves_exit_code(tmp_path, monkeypatch, code):
    config = train.load_runtime_config(train.CONFIG, "cgan")
    monkeypatch.setattr(train, "CONFIG", train.CONFIG.resolve())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "git_commit", lambda _: "frozen")
    monkeypatch.setattr(subprocess, "check_output", lambda _: b"")
    calls = []

    def run(command, *, check):
        calls.append(command)
        if len(calls) == 1:
            assert check
            assert command[command.index("--limit") + 1] == "240"
            assert command[-1] == str(train.SMOKE)
            train.SMOKE.mkdir(parents=True)
            for key in ("best", "last"):
                torch.save({"epoch": 1, "global_step": 2}, train.SMOKE / f"{key}.pt")
            return subprocess.CompletedProcess(command, 0)
        assert not check and "--limit" not in command and "--resume" not in command
        assert "--epochs" not in command and "--checkpoint-dir" not in command
        return subprocess.CompletedProcess(command, code)

    monkeypatch.setattr(subprocess, "run", run)
    if code == 0:
        train.launch(config, {"train": 25441})
    else:
        with pytest.raises(subprocess.CalledProcessError):
            train.launch(config, {"train": 25441})
    start = json.loads((train.REPORT / "training_start.json").read_text())
    assert start["training_commit"] == "frozen" and start["config"] == config
    assert start["from_scratch"] and start["config_sha256"] == train.sha256(train.CONFIG)
    ended = json.loads((train.REPORT / "process_exit.json").read_text())
    assert ended["exit_code"] == code
    assert ended["status"] == ("completed" if code == 0 else "failed")
    with pytest.raises(FileExistsError):
        train.launch(config, {})
    assert len(calls) == 2


def test_failed_smoke_cannot_begin_formal_run(tmp_path, monkeypatch):
    config = train.load_runtime_config(train.CONFIG, "cgan")
    monkeypatch.setattr(train, "CONFIG", train.CONFIG.resolve())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "git_commit", lambda _: "frozen")
    monkeypatch.setattr(subprocess, "check_output", lambda _: b"")

    def fail(command, *, check):
        assert check and "--limit" in command
        raise subprocess.CalledProcessError(4, command)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        train.launch(config, {})
    assert not train.REPORT.exists()
