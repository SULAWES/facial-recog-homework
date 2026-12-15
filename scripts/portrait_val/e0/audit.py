"""Post-seal evidence. Re-encode partners only. No swap, selection, model scoring or edits."""

import argparse
import sys
from pathlib import Path

from ..anon import contract as c

if __name__ == "__main__":
    c.protect()

import cv2
import numpy as np
from PIL import Image

from facial_recog.preprocessing.face_geometry import EYE_CONTOURS, MediaPipeFaceLandmarker

from .. import direct384
from ..protocol import FIXED, check, digest, read, write
from ..selector import detect
from ..subset384 import DETECTOR
from . import archive as a
from . import files, model, recovery


def runtime():
    """Test the ownership issue on a model with zero operators and no user input."""
    sys.path.append(str(model.RUNTIME))
    import onnx
    import onnxruntime as ort

    cfg = model.settings()
    if ort.__version__ != cfg["runtime"]:
        raise ValueError("Wrong runtime")
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = cfg["threads"]
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    def make(data):
        sess = ort.InferenceSession(data, opts, providers=[cfg["provider"]])
        sess.disable_fallback()
        return sess

    h = onnx.helper
    io = [
        h.make_tensor_value_info(k, onnx.TensorProto.FLOAT, s)
        for k, s in (("source", [1, 512]), ("target", [1, 3, 256, 256]))
    ]
    probe = h.make_model(
        h.make_graph([], "no_ops", io, io), opset_imports=[h.make_opsetid("", 15)], ir_version=8
    )
    alias = make(probe.SerializeToString())
    x = np.zeros((1, 512), np.float32)
    y = np.zeros((1, 3, 256, 256), np.float32)
    u, v = alias.run(None, {"source": x, "target": y})
    copies = u.copy(), v.copy()
    x.fill(1)
    y.fill(2)
    evidence = dict(
        operators=len(probe.graph.node),
        alias=[bool(np.shares_memory(x, u)), bool(np.shares_memory(y, v))],
        same_memory_writes=[bool((u == 1).all()), bool((v == 2).all())],
        copy_unchanged=all(not t.any() for t in copies),
    )
    identity = cfg["identity"]
    return make(a.checked(a.MODELS / identity["file"], identity["sha256"])), evidence


def arrays(path):
    with Image.open(path) as img:
        return np.array(img)


def partners(plan, session):
    ids = {}
    with MediaPipeFaceLandmarker(DETECTOR) as detector:
        for p in plan["items"]:
            r = p["row"]
            k = r["partner"]
            if k in ids:
                continue
            rec = plan["partners"][str(k)]
            if not rec["ok"]:
                continue
            rgb = arrays(r["partner_png"])
            five = detect(detector, rgb).five_points
            np.testing.assert_array_equal(five, rec["five"])
            chip = cv2.warpAffine(
                rgb,
                np.array(rec["affine"]),
                (112, 112),
                flags=cv2.INTER_AREA,
                borderMode=cv2.BORDER_REPLICATE,
            )
            d = Path(rec["directory"])
            np.testing.assert_array_equal(chip, arrays(d / "crop.png"))
            x = np.ascontiguousarray((chip.transpose(2, 0, 1)[None] / 127.5 - 1).astype("float32"))
            emb = session.run(None, {"input": x})[0]
            np.testing.assert_array_equal(emb, np.load(d / "embedding.npy", allow_pickle=False))
            ids[k] = (emb / np.linalg.norm(emb))[0]
            if a.fingerprint(ids[k].tobytes()) != rec["source"]:
                raise ValueError("Different independently encoded partner")
    return ids


def eye_coverage(points, alpha, mix):
    rows = []
    for up, down in zip(EYE_CONTOURS[::2], EYE_CONTOURS[1::2], strict=True):
        contour = np.rint(points[list(up + down[::-1]), :2]).astype(np.int32)
        band = np.zeros_like(alpha)
        cv2.fillPoly(band, [contour], 255)
        region = band > 0
        full = region & (alpha == 255)
        rows.append(
            dict(
                pixels=int(region.sum()),
                opaque=int(full.sum()),
                opaque_no_detail=int((full & (mix == 0)).sum()),
                mean_mix=float(mix[full].mean() / 255) if full.any() else None,
            )
        )
    return rows


def unique_target(values, targets, where):
    """Compare the entire stored output to the exact native blend for each of the 52 targets."""
    mask = values["mask"]
    raw = values["unmixed"].astype(np.float32)
    background = values["output"] - mask * raw
    delta = np.abs(background - targets * (1 - mask))
    error = delta.mean((1, 2, 3), dtype=np.float64)
    if error.argmin() != where or np.sum(error == error.min()) != 1:
        raise ValueError("Target is not unique")
    return dict(
        target_mae=float(error[where]),
        other_min_mae=float(np.sort(error)[1]),
        target_max_error=float(delta[where].max()),
    )


def audit(name):
    root, out = files.folders(name)
    frozen = digest(root / "frozen.json")
    plan, items, refs = files.verified(name)
    check(DETECTOR, FIXED[Path(DETECTOR)])
    session, probe = runtime()
    codes = partners(plan, session)
    print("Exact proxy encodings", len(codes), probe, flush=True)
    targets = []
    ids = []
    for t in items:
        d = out / f"{t['index']:03}"
        if (d / "target.png").is_file():
            targets.append(
                (arrays(d / "target.png").transpose(2, 0, 1) / 127.5 - 1).astype(np.float32)
            )
            ids.append(t["index"])
    targets = np.asarray(targets)
    result = []
    for t, (row, _), p in zip(items, refs, plan["items"], strict=True):
        if not t["ok"]:
            result.append(dict(index=t["index"], failure=t["reason"]))
            continue
        i, j = row["index"], row["partner"]
        d = out / f"{i:03}"
        old = "carried" in p
        original = files.source_path(recovery.FIRST, i) if old else d
        with np.load(original / "forward.npz", allow_pickle=False) as f:
            suffix = slice(8 if old else 0, None)
            # Never republish the borrowed memory from the first run.
            v = f["source"][0, suffix].copy()
            np.testing.assert_array_equal(v, codes[j][suffix])
            runner_up = min(
                float(np.linalg.norm(v - u[suffix])) for k, u in codes.items() if k != j
            )
            if runner_up <= 0:
                raise ValueError("Ambiguous partner")
            numeric = unique_target(f, targets, ids.index(i))
        src, points, _ = direct384.canvas(row)
        alpha = arrays(d / "alpha.png")
        mix = arrays(d / "mix.png")
        actual = arrays(d / "final.png")
        np.testing.assert_array_equal(actual[alpha == 0], src[alpha == 0])
        crossed = (alpha != 0) & (arrays(d / "valid.png") == 0)
        result.append(
            dict(
                index=i,
                partner=j,
                observed_components=len(v),
                other_min_l2=runner_up,
                eyes=eye_coverage(points, alpha, mix),
                clipped=int(crossed.sum()),
                clipped_opaque=int((crossed & (alpha == 255)).sum()),
                dark_lenses=t["stats"]["dark_lenses"],
                **numeric,
            )
        )
    check(root / "frozen.json", frozen)
    dest = root / "input_audit.json"
    write(
        dest,
        dict(frozen=frozen, code=digest(__file__), probe=probe, partners=len(codes), rows=result),
    )
    good = [r for r in read(dest)["rows"] if "failure" not in r]
    print("Unique partner / target among all rows", len(good))
    print(
        "Max target error / min alternate MAE / min alternate identity L2",
        max(r["target_max_error"] for r in good),
        min(r["other_min_mae"] for r in good),
        min(r["other_min_l2"] for r in good),
    )
    print(
        "Eye details absent inside fully opaque pixels",
        [
            (r["index"], r["eyes"])
            for r in good
            if any(e["opaque"] and e["opaque"] == e["opaque_no_detail"] for e in r["eyes"])
        ],
    )
    print("Audit", digest(dest))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=c.name)
    cv2.setNumThreads(1)
    audit(cli.parse_args().run)
