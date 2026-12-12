"""Fail closed on accidental imports or reads of the formal evaluation stack."""

import os
import sys
from pathlib import Path

BLOCKED = (
    "facial_recog.evaluation",
    "facial_recog.cli",
    "facial_recog.models.face_id",
    "facial_recog.models.fer",
    "scripts.eval",
    "scripts.portrait_val.evaluate",
)


def guard(event, args):
    if event == "import" and args[0].startswith(BLOCKED):
        raise PermissionError(f"Evaluation import during generation: {args[0]}")
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = str(Path(os.fsdecode(args[0])).resolve())
        if any(
            part in path
            for part in (
                "/checkpoints/face_id/",
                "/checkpoints/fer/",
                "/m3_external_assets/",
                "/m3_external_v2/",
                "/predictions/",
                "/configs/eval/",
                "/paired/",
                "/geoanon_v1/full/",
                "/portrait_val/evaluation/",
            )
        ):
            raise PermissionError(f"Evaluation data during generation: {path}")


def isolate():
    if any(name.startswith(BLOCKED) for name in sys.modules):
        raise PermissionError("Formal evaluation stack already loaded")
    sys.addaudithook(guard)
