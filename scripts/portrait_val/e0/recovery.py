"""Audit the first, interrupted process. Never recompute a swap or overwrite its files."""

import ast
import inspect
import subprocess
from pathlib import Path

import numpy as np

from ..protocol import check, digest, read, write
from . import archive as a
from . import files, model

FIRST = "fixed52"
PLAN = "de73033ee8d11a2297bbf842b2c6773e414a5d33787891d58c6bd2d7c1f45cb1"
REV = "9cf8c95d1011d23ef6c6895d4c308a7ad50ec103"
CARRIED = a.RANDOM[:25]


def _prefix(code):
    fn = next(
        n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name == "infer"
    )
    return [ast.dump(n) for n in fn.body[:3]]  # docstring, feed and run


def provenance(plan):
    # Check the specific old source file, not the current working tree.
    path = str(Path("scripts/portrait_val/e0/model.py"))
    old = subprocess.check_output(["git", "show", f"{REV}:{path}"])
    if a.fingerprint(old) != plan["code"][path] or _prefix(old) != _prefix(
        inspect.getsource(model)
    ):
        raise ValueError("Wrapper changed before or at the ONNX call")
    base, out = files.folders(FIRST)
    attempts = {int(d.parent.name) for d in out.glob("*/attempt.json")}
    forwards = {int(d.parent.name) for d in out.glob("*/forward.npz")}
    records = files.fingerprints(base / "records")
    if attempts != set(CARRIED) or forwards != attempts or len(records) != 24:
        raise ValueError("Different interruption point")
    return dict(
        revision=REV,
        plan=PLAN,
        run=FIRST,
        records=records,
        prefix=a.fingerprint(str(_prefix(old)).encode()),
    )


def adopt(name, code):
    if name != "paired52":
        raise ValueError("Only one continuation is permitted")
    old, prior = files.folders(FIRST)
    root, out = files.folders(name)
    check(old / "plan.json", PLAN)
    plan = read(old / "plan.json")
    plan["initial"] = provenance(plan)
    if root.exists() or out.exists():
        raise FileExistsError(name)
    plan.update(code=code, run=name)
    (root / "records").mkdir(parents=True)
    out.mkdir(parents=True)
    for (row, _), p in zip(a.locked(), plan["items"], strict=True):
        i = p["index"]
        if p["row"] != row or i != row["index"]:
            raise ValueError("Original pair changed")
        d = out / f"{i:03}"
        d.mkdir()
        src = prior / d.name
        for k, sha in p["inputs"].items():
            with (d / k).open("xb") as f:
                f.write(a.checked(src / k, sha))
        if i in CARRIED:
            journal = dict(plan=PLAN, index=i, partner=row["partner"], group=row["group"])
            if read(src / "attempt.json") != journal:
                raise ValueError("Incorrect prior attempt")
            p["carried"] = files.fingerprints(src)
            if set(p["carried"]) != {"attempt.json", "forward.npz", "source.png", "target.png"}:
                raise ValueError("Unexpected partial files")
            if i != CARRIED[-1]:
                log = read(old / "records" / (d.name + ".json"))
                if (
                    log["ok"]
                    or not log["reason"].startswith("AssertionError")
                    or log["files"] != p["carried"]
                ):
                    raise ValueError("Unexpected earlier log")
            # Keep damaged readbacks quarantined at the old location. Transfer
            # only the three original network outputs, with no transformation.
            with (d / "forward.npz").open("xb") as f, np.load(src / "forward.npz") as raw:
                np.savez(f, **{k: raw[k] for k in ("output", "mask", "unmixed")})
            with (d / "attempt.json").open("xb") as f:
                f.write((src / "attempt.json").read_bytes())
            p["inputs"].update(files.fingerprints(d))
    write(root / "plan.json", plan)
    files.preparation(name)
    print("continuation", digest(root / "plan.json"), len(CARRIED), "stored, 27 pending")


def verify_chain(plan):
    old, prior = files.folders(FIRST)
    check(old / "plan.json", PLAN)
    if plan["initial"] != provenance(read(old / "plan.json")):
        raise ValueError("Initial evidence changed")
    for p in plan["items"]:
        i = p["index"]
        if (i in CARRIED) != ("carried" in p):
            raise ValueError("Previous attempt not accounted for")
        if i in CARRIED and p["carried"] != files.fingerprints(prior / f"{i:03}"):
            raise ValueError("Original forward record changed")


class Capture:
    """Exercise the unchanged wrapper up to the session boundary. No inference."""

    def run(self, names, feed):
        if names != ["output", "mask", model.FACE, "source", "target"] or set(feed) != {
            "source",
            "target",
        }:
            raise ValueError("Unexpected feeds")
        return None, None, None, feed["source"], feed["target"]


def audit(p, values, embedding, crop):
    if "carried" not in p:
        return dict(method="live", **model.check_forward(values, embedding, crop))
    d = files.source_path(FIRST, p["index"])
    check(d / "forward.npz", p["carried"]["forward.npz"])
    with np.load(d / "forward.npz", allow_pickle=False) as old:
        for key in ("unmixed", "mask", "output"):
            np.testing.assert_array_equal(old[key], values[key])
        old_s, old_t = old["source"], old["target"]
    feed = model.infer(Capture(), embedding, crop)
    s, t = feed["source"], feed["target"]
    if old_s.shape != s.shape or old_t.shape != t.shape:
        raise ValueError("Wrong readback dimensions")
    # Only these 504 identity components are independently witnessed live.
    np.testing.assert_array_equal(old_s[:, 8:], s[:, 8:])
    # Compare the archived foreground, mask and network output to the exact
    # planned target and verify the wrapper. Do not label these as full live taps.
    checked = model.check_forward({**values, "source": s, "target": t}, embedding, crop)
    outside = int((values["mask"] < 0.01).sum())
    if checked["native_max_error"] > 0.00025 or outside < 1000:
        raise ValueError("Missing numeric evidence for the original target")
    return dict(
        method="wrapper_replay",
        live_identity_suffix=504,
        live_identity_matches=int((old_s == s).sum()),
        live_target_matches=int((old_t == t).sum()),
        outside_native=outside,
        wrapper_source_max_error=checked.pop("source_max_error"),
        wrapper_target_max_error=checked.pop("target_max_error"),
        **checked,
    )


def valid(p, audit):
    if "carried" in p:
        return (
            audit["method"] == "wrapper_replay"
            and audit["live_identity_suffix"] == 504
            and audit["wrapper_source_max_error"] == audit["wrapper_target_max_error"] == 0
            and audit["native_max_error"] <= 0.00025
            and audit["outside_native"] >= 1000
        )
    return audit["method"] == "live" and audit["source_max_error"] == audit["target_max_error"] == 0
