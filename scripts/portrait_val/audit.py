"""Read-only consistency checks plus summary and unlabeled sheets for human review."""

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from facial_recog.preprocessing.face_geometry import load_geometry, source_image_to_canvas

from .adapter import motion_mask
from .evaluate import CAND, EVAL, ceilings, pilot, sealed
from .geoanon_ceiling import MODELS, TAU
from .protocol import ARMS, GEOM, PINS, REPORT, SEED, check, digest, load_png, read, write


def replay(rows, refs, bound):
    threshold = np.quantile(refs, 0.99, axis=0)
    mask = motion_mask().numpy().flatten()
    for row in rows:
        target = np.array(row["target"])
        for r in row["candidates"]:
            j = r["slot"]
            parent = row["candidates"][j % 4]
            if "png" in r:
                if not r["corrected"]:
                    np.testing.assert_array_equal(np.array(r["expression"])[mask], target[mask])
                else:
                    np.testing.assert_array_equal(r["mapping"], parent["mapping"])
                    step = 0.5 * mask * (target - parent["observed"])
                    updated = parent["expression"] + np.clip(step, -bound, bound)
                    np.testing.assert_allclose(updated, r["expression"], atol=1e-7)
            if r["valid"]:
                cos = np.array(r["cosine"])
                if r["passed"] != bool((cos < threshold).all()) or (
                    r["risk"] != float((refs <= cos).mean(0).max())
                ):
                    raise ValueError("Independent screen changed")


def blind(rows, directory):
    rng = np.random.default_rng([SEED, 3])
    key = []
    tile = 190
    for pos, row in enumerate(rows):
        if pos % 10 == 0:
            page = Image.new("RGB", (4 * tile, 10 * tile + 20), "white")
            pen = ImageDraw.Draw(page)
            for j, name in enumerate(("Source", "X", "Y", "Z")):
                pen.text((j * tile + 5, 3), name, fill="black")
        path = Path(row["input"])
        geom = load_geometry(GEOM / path.with_suffix(".npz"))
        source = source_image_to_canvas(Image.open(Path(PINS["root"]) / path).convert("RGB"), geom)
        imgs = [source]
        order = rng.permutation(ARMS[1:]).tolist()
        key.append(dict(input=str(path), order=order))
        for name in order:
            r = row["candidates"][row["choices"][name]["slot"]]
            imgs.append(load_png(CAND / r["png"], r["sha256"]))
        for j, x in enumerate(imgs):
            page.paste(
                Image.fromarray(x).resize((tile, tile), Image.Resampling.LANCZOS),
                (j * tile, 20 + (pos % 10) * tile),
            )
        if pos % 10 == 9:
            page.save(directory / f"blind_{pos // 10 + 1}.png")
    write(directory / "review_key.json", key)


def main():
    data, _, _ = sealed()
    rows = data["items"]
    meta = read(EVAL / "completion.json")
    check(REPORT / "selection.json", meta["selection"])
    for path, sha in meta["sha256"].items():
        check(EVAL / path, sha)
    cache = Path("data/processed/portrait_val")
    check(cache / "calibration.npz", read(cache / "cache.json")["sha256"])
    with np.load(cache / "calibration.npz") as f:
        replay(rows, f["references"], f["bound"].flatten())
    result = read(EVAL / "results.json")
    order = [r["input"] for r in rows]
    if (
        hashlib.sha256("\n".join(order).encode()).hexdigest() != meta["order_sha256"]
        or result["order"] != order
        or meta["threshold"] != TAU
    ):
        raise ValueError("Order or threshold changed")
    with np.load(EVAL / "predictions.npz") as p, np.load(EVAL / "val_candidates.npz") as archive:
        np.testing.assert_array_equal(p["paths"], order)
        truth = p["original_classes"]
        packet = pilot(rows, p)
        for k, v in packet.items():
            np.testing.assert_array_equal(v, archive[k])
        if ceilings(packet, truth) != read(EVAL / "ceilings.json"):
            raise ValueError("Ceilings changed")
        for name, arm in result["arms"].items():
            m = read(EVAL / name / "manifest.json")
            slots = [8 if name == "self" else row["choices"][name]["slot"] for row in rows]
            for row, entry, slot in zip(rows, m["items"], slots, strict=True):
                r = row["self"] if slot == 8 else row["candidates"][slot]
                if entry != dict(input=row["input"], slot=slot, sha256=r["sha256"]):
                    raise ValueError("Manifest slot mismatch")
                check(EVAL / name / Path(row["input"]).with_suffix(".png"), entry["sha256"])
            take = np.arange(len(rows)), slots
            for k, v in [("tar", p["cosine"][take] >= TAU), ("top1", p["top1_hit"][take])]:
                np.testing.assert_allclose(v.mean(), arm["metrics"][k]["mean"])
            agree = p["pred_cls"][take] == truth
            for k, model in enumerate(MODELS):
                np.testing.assert_allclose(agree[:, k].mean(), arm["m3"][model]["ecr"])
            det = arm["redetection"]
            ids = det["indices"]
            if (
                len(ids) != det["detected"]
                or ids != sorted(set(ids))
                or len(ids) + len(det["failures"]) != len(rows)
                or {r["input"] for r in det["failures"]} != set(order) - {order[i] for i in ids}
            ):
                raise ValueError("Redetection accounting differs")
            passed = np.count_nonzero(np.array(det["cosine"]) >= TAU)
            np.testing.assert_allclose(passed / len(rows), det["verified_over_all"])
        valid = packet["valid"]
        agreed = (packet["pred_cls"] == truth[:, None, :])[:, :, 0]
        safe = (packet["cosine"] < TAU) & ~packet["top1_hit"]
        complete = valid & safe & agreed
        both = valid[:, :4] & valid[:, 4:]
        change = agreed[:, 4:].astype(int) - agreed[:, :4].astype(int)
        counts = dict(
            total=int(valid.size),
            valid=int(valid.sum()),
            passed=int(packet["passed"].sum()),
            safe_scratch_any=int(complete.any(1).sum()),
            safe_scratch_passed=int((complete & packet["passed"]).any(1).sum()),
            corrected_wins=int((both & (change > 0)).sum()),
            corrected_losses=int((both & (change < 0)).sum()),
            paired=int(both.sum()),
            eight_slots=dict(Counter(r["choices"]["eight"]["slot"] for r in rows)),
            failures=dict(
                Counter(c["failure"] for r in rows for c in r["candidates"] if not c["valid"])
            ),
        )
    directory = REPORT / "review"
    directory.mkdir(exist_ok=False)
    blind(rows, directory)
    write(directory / "audit.json", dict(**counts, completion=digest(EVAL / "completion.json")))
    print(counts)


if __name__ == "__main__":
    main()
