from pathlib import Path

import pytest

from facial_recog.trainers import cgan
from scripts.train.check_cgan_worktree import MODULES, check_worktree

ROOT = Path(__file__).resolve().parents[1]


def test_cgan_worktree_reports_actual_imports(monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    check_worktree()
    output = capsys.readouterr().out
    for name in MODULES:
        assert f"{name} {ROOT}/" in output


def test_cgan_worktree_rejects_wrong_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="root of the intended cGAN worktree"):
        check_worktree()


def test_cgan_worktree_rejects_mixed_trainer(monkeypatch, tmp_path):
    monkeypatch.chdir(ROOT)
    other = tmp_path / "src/facial_recog/trainers/cgan.py"
    other.parent.mkdir(parents=True)
    other.touch()
    monkeypatch.setattr(cgan, "__file__", str(other))
    with pytest.raises(SystemExit, match="Wrong worktree for facial_recog.trainers.cgan"):
        check_worktree()
