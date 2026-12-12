"""Restrict independent selection to pre-evaluation evidence."""

import os
import sys
from pathlib import Path

from .isolation import isolate


def isolate_selection():
    isolate()
    blocked = (
        "scripts.portrait_val.score",
        "scripts.portrait_val.diagnostics",
        "scripts.portrait_val.geoanon_ceiling",
        "scripts.geoanon.evaluate",
    )
    if any(name.startswith(blocked) for name in sys.modules):
        raise PermissionError("Evaluation module already loaded")
    outputs = Path("outputs").resolve()
    val = outputs / "reports/val"
    pool = val / "portrait_val384/selection.json"
    own = val / "portrait_val384_adaptive"
    pngs = outputs / "val/anonymized/portrait_val384/candidates"
    allowed = {
        pool,
        *(val / f"geoanon_v1/selections/selection{n}.json" for n in (10, 50)),
    }

    def protect(event, args):
        if event == "import" and args[0].startswith(blocked):
            raise PermissionError("Evaluation module during selection")
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        f = Path(os.fsdecode(args[0])).resolve()
        if not f.is_relative_to(outputs):
            return
        if f in allowed or (f.is_relative_to(pngs) and f.suffix == ".png"):
            return
        if f.parent in (own, own / "smoke"):
            return
        raise PermissionError(f"Unapproved output during independent selection: {f}")

    sys.addaudithook(protect)
