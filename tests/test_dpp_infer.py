from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from scripts.portrait_val.dpp import infer


def test_executable_arms_and_zero_based_order():
    assert len(infer.MODES) == len(set(infer.MODES)) == 15
    for name in infer.MODES:
        expected = "dpp_fixed" if name.startswith("Fixed") else "dpp_main"
        assert infer.requests(name, [2603, 0]) == expected
    for name in ("Same", "FixedSame", "Dplus", "FixedScout", "FixedRefined"):
        with pytest.raises(ValueError, match="policy"):
            infer.requests(name, [0])
    for idx in ([], [-1], [1, 1], [2604], [True], [1.0]):
        with pytest.raises(ValueError, match="zero-based"):
            infer.requests("ScoutOld", idx)


def test_only_verified_val_paths(monkeypatch, tmp_path):
    calls = []

    def rows(path, split):
        calls.append(split)
        return [SimpleNamespace(path="candidate.jpg")]

    monkeypatch.setattr(infer, "check", lambda *a: None)
    monkeypatch.setattr(infer, "GEOM", tmp_path)
    monkeypatch.setattr(infer, "read_manifest", rows)
    (tmp_path / "candidate.npz").touch()
    with pytest.raises(ValueError, match="roster"):
        infer.roster()
    assert calls == ["val"]


def test_archive_guard_allows_only_current_run(tmp_path):
    parent = tmp_path / "outputs"
    job = parent / "new"
    other = parent / "old"
    job.mkdir(parents=True)
    other.mkdir()
    guard = infer.block_archives(job)
    guard("open", (str(job / "plan.json"),))
    guard("open", (str(tmp_path / "weights.pt"),))
    guard("open", (1,))
    guard("close", (str(other),))
    (job / "link").symlink_to(other / "old.json")
    for p in (other / "input.png", job / "link", job / "../old/output.csv"):
        for v in (str(p), bytes(p)):
            with pytest.raises(PermissionError, match="other experiments"):
                guard("open", (v,))


@pytest.mark.parametrize("arm", [
    "ScoutOld", "Union", "Cascade", "Fast", "Scout", "ScoutEye", "Refined", "FixedLegacy",
])
def test_only_save_checked_winner(monkeypatch, tmp_path, arm):
    target = tmp_path / "V0000.png"
    source = np.zeros((256, 256, 3), np.uint8)
    a = source.copy()
    a[3, 3] = 1
    mask = a[:, :, 0]
    t = {"scores": {"risk": 0.1}}
    meta = dict(choices={arm.removeprefix("Fixed"): 1}, proposals=[t, t])
    part = ([source, a], None, None, mask, meta)
    src = {"src": source}
    stats = {"attempted": 4, "expanded": False, "adapted": 2}

    def fixed(pipe, path, i, mode, *args):
        assert mode == arm.removeprefix("Fixed")
        return src, part, stats

    def staged(pipe, path, file, mode, *args):
        assert mode == arm
        return src, part, stats

    def route(pipe, path, i, mode, *args):
        assert mode == arm
        return src, [part], 1, stats

    monkeypatch.setattr(infer.rank, "independent_cost", lambda r: {"risk": 0.1})
    monkeypatch.setattr(infer.rank, "extend", lambda r: True)
    monkeypatch.setattr(infer.file_control, "trial", fixed)
    monkeypatch.setattr(infer.file_latency, "render", staged)
    monkeypatch.setattr(infer.cascade_time, "trial", route)
    request = (None, arm, "source", 0, None, None, target)
    Image.fromarray(a).save(target)
    result = infer.render(*request)
    assert result["sha256"] == infer.digest(target)
    assert result["review"] and "proxy" not in result
    Image.fromarray(source).save(target)
    with pytest.raises(AssertionError):
        infer.render(*request)
    t["scores"]["risk"] = 0
    with pytest.raises(ValueError, match="independent"):
        infer.render(*request)


def test_cannot_overwrite_or_fill_incomplete_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(infer.os, "umask", lambda mask: None)
    for parent in (infer.c.BASE, infer.c.IMAGES):
        (parent / "dpp_infer_demo").mkdir(parents=True)
        with pytest.raises(FileExistsError):
            infer.run(SimpleNamespace(name="demo", arm="Union", v=[21]))
