from contextlib import nullcontext

import pytest

from scripts.portrait_val.dpp import draw16_infer as command
from scripts.portrait_val.protocol import read


def test_raw_reproduction_limits_driver_and_keeps_legacy_final(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(command.os, "umask", lambda mask: None)
    monkeypatch.setattr(command, "check", lambda *args: None)
    hooks, calls = [], []
    monkeypatch.setattr(command.sys, "addaudithook", hooks.append)
    monkeypatch.setattr(command.infer, "roster", lambda: ["a.jpg", "b.jpg", "c.jpg"])
    monkeypatch.setattr(command, "MediaPipeFaceLandmarker", lambda path: nullcontext())
    monkeypatch.setattr(command.graph_latency, "accelerate", lambda pipe: None)
    monkeypatch.setattr(command.draw16, "Draw16", lambda model, learned: (model, learned))
    monkeypatch.setattr(command, "digest", lambda p: "digest")

    def render(pipe, arm, file, i, detector, pool, target):
        calls.append((pipe, arm, file.name, i, target.name))
        return dict(v=i)

    monkeypatch.setattr(command.infer, "render", render)
    for bad in ([], [-1], [2604], [1, 1], [True]):
        with pytest.raises(ValueError, match="zero-based"):
            command.run("demo", bad)
    command.run("demo", [2, 0])
    root = command.c.BASE / "dpp_infer_demo"
    plan = read(root / "plan.json")
    assert plan["arm"] == "Draw16" and plan["v"] == [2, 0]
    assert {"draw16.py", "infer.py", "draw16_infer.py"} <= set(plan["code"])
    assert read(root / "complete.json")["results"] == [dict(v=2), dict(v=0)]
    assert calls == [
        (("dpp_main", True), "ScoutOld", "c.jpg", 2, "V0002.png"),
        (("dpp_main", True), "ScoutOld", "a.jpg", 0, "V0000.png"),
    ]
    with pytest.raises(PermissionError):
        hooks[0]("open", (str(root.parent / "prior" / "winner.png"),))
    with pytest.raises(FileExistsError):
        command.run("demo", [1])
