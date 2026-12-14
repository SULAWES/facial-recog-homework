"""Check the actual M2 cGAN imports in the same environment that will start training.

From the worktree root run: python -m scripts.train.check_cgan_worktree
This check never changes sys.path, starts training or loads model weights.
"""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path

MODULES = (
    "facial_recog",
    "facial_recog.core.config",
    "facial_recog.datasets.anonymizer",
    "facial_recog.models.anonymizer.cgan",
    "facial_recog.models.anonymizer.guidance",
    "facial_recog.trainers.cgan",
    "facial_recog.cli.train_cgan",
    "scripts.train.cgan_expression_scale",
)


def check_worktree() -> None:
    root = Path.cwd().resolve(strict=True)
    print("python", sys.executable, "cwd", root)
    if Path(__file__).resolve(strict=True) != root / "scripts/train/check_cgan_worktree.py":
        raise SystemExit("Run the check from the root of the intended cGAN worktree")

    for name in MODULES:
        source = getattr(import_module(name), "__file__", None)
        if not source:
            raise SystemExit(f"No source file for {name}")
        actual = Path(source).resolve(strict=True)
        print(name, actual)
        base = root if name.startswith("scripts.") else root / "src"
        expected = base.joinpath(*name.split("."))
        # Keep the expected path lexical so a link into another worktree cannot pass.
        if actual not in (expected.with_suffix(".py"), expected / "__init__.py"):
            raise SystemExit(f"Wrong worktree for {name}: {actual} (expected under {base})")


if __name__ == "__main__":
    check_worktree()
