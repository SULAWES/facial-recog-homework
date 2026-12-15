"""Independent offline check of this release using only NumPy, Pillow and the local albums."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import archive as a
from . import blind, viewer

FROZEN = "f272fab7acb36733b39ac42321f35173b640e41511feecb3b421b6576c8b1a93"
SCORED = "76a713eab6f81f2499b76ede0ff60c8c599e0fbe5f9ef4752d9e5df1708d3c20"
INSPECT = "1b3eaed76896aa093c93a84c56e55e485c94a3cc423a318505d569e0fbd9b510"
INPUTS = "205b105838883c004223dd2b384bdf5773e7e2c992dc4c28374953784fd0900c"
PAGE = "682dcd35886e994f0c73b52276110af86aec9126df4f947602413d4c9762845b"
ARMS = ("original", "Dplus", "E0")


def decoded(path):
    with Image.open(path) as im:
        if im.size != (256, 256) or im.format != "PNG" or im.mode not in ("RGB", "L"):
            raise ValueError("Invalid released PNG")
        return np.array(im)


def prove_pixels(d, ref, t, hashes):
    for k, sha in zip(("source", "Dplus", "final"), hashes, strict=True):
        a.checked(d / (k + ".png"), sha)
    imgs = {
        k: decoded(d / (k + ".png"))
        for k in (
            "source",
            "Dplus",
            "partner",
            "final",
            "alpha",
            "mix",
            "raw",
            "network",
            "target",
            "native_mask",
            "projected_mask",
            "direct_detail",
            "valid",
        )
    }
    h = {k: a.fingerprint(rgb.tobytes()) for k, rgb in imgs.items()}
    if (
        any(h[k] != v for k, v in ref["rgb"].items())
        or int(t["partner"]) != ref["partner"]
        or int(t["calls"]) != 1
        or t["status"] != "ok"
        or h["source"] == h["final"]
        or h["Dplus"] == h["final"]
    ):
        raise ValueError("Source, partner or historical pixels changed")
    mask = imgs["alpha"]
    for k in ("Dplus", "final"):
        np.testing.assert_array_equal(imgs["source"][mask == 0], imgs[k][mask == 0])
    if np.any(imgs["mix"][imgs["valid"] == 0]):
        raise ValueError("The crop boundary was treated as donor detail")
    # Allow for the three separate quantizations of the PNGs.
    m = imgs["native_mask"].astype(float)[:, :, None] / 255
    residual = m * imgs["raw"] + (1 - m) * imgs["target"] - imgs["network"]
    footprint = mask.astype(float) * imgs["projected_mask"] * imgs["mix"] / 255**2
    if np.abs(residual).max() > 1.6 or np.abs(footprint - imgs["direct_detail"]).max() > 1.01:
        raise ValueError("Mask does not explain native composite or detail map")
    return h, int((mask == 0).sum())


def verify_album(raw, images):
    """Match by pixels, with no secret seed or decoder. Return no per-trial side information."""
    expected = {t["source"]: i for i, t in images.items()}
    seen = set()
    sides = dict(random32=0, diagnostic20=0)
    for panel in blind.unpack(raw):
        with Image.open(io.BytesIO(panel)) as strip:
            if strip.mode != "RGB" or strip.size != (768, 256):
                raise ValueError("Invalid review strip")
            left, center, right = [
                a.fingerprint(strip.crop((x, 0, x + 256, 256)).tobytes()) for x in (0, 256, 512)
            ]
        i = expected[center]
        if i in seen or {left, right} != {images[i]["Dplus"], images[i]["final"]}:
            raise ValueError("Duplicate or mispaired panel")
        seen.add(i)
        sides[a.group(i)] += int(left == images[i]["final"])
    if sides != {"random32": 16, "diagnostic20": 10} or len(seen) != 52:
        raise ValueError("Unbalanced review")
    return sides


def independent(z):
    def normalized(x):
        x = x.astype("float64")
        return x / np.sqrt((x * x).sum(-1, keepdims=True))

    gallery = normalized(z["gallery"])
    probes = normalized(z["features"])
    origins = normalized(z["original_features"])
    # Verify Top-1 by squared Euclidean distance on the hypersphere instead of dot products.
    winners = np.stack([np.square(row[:, None] - gallery).sum(-1).argmin(-1) for row in probes])
    hits = winners == z["labels"][:, None]
    cosine = 1 - np.square(probes - origins[:, None]).sum(-1) * 0.5
    np.testing.assert_array_equal(z["top1_hit"], hits)
    np.testing.assert_allclose(z["cosine"], cosine, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(z["columns"], ARMS)
    if not z["valid"].all() or z["threshold"] != 0.3777791306581295:
        raise ValueError("Expected the complete pinned release")
    accepts = cosine >= 0.3777791306581295
    agrees = z["scratch"].argmax(-1) == z["original_classes"][:, 0, None]
    return dict(
        top1=hits,
        tar=accepts,
        ecr=agrees,
        joint=agrees & ~hits & ~accepts,
        either=hits | accepts,
        miss=~z["detected"],
    )


def check_intervals(events, labels, group):
    ids, ix = np.unique(labels, return_inverse=True)
    draws = np.random.default_rng(42).integers(len(ids), size=(5000, len(ids)))
    # Expand multiplicities by image, independently of the official cluster-aggregation code.
    mult = np.stack([np.bincount(d, minlength=len(ids))[ix] for d in draws])
    for k, v in events.items():
        rates = (mult @ v.astype(float)) / mult.sum(1, keepdims=True)
        dif = rates[:, 2] - rates[:, 1]
        for j, col in enumerate(ARMS):
            if int(v[:, j].sum()) != group["counts"][col][k]:
                raise ValueError("Unexpected metric count")
            record = group["metrics"][k][col]
            np.testing.assert_allclose(v[:, j].mean(), record["mean"], atol=1e-14)
            np.testing.assert_allclose(
                np.percentile(rates[:, j], [2.5, 97.5]), record["ci95"], atol=1e-14
            )
        result = group["metrics"][k]["E0_minus_Dplus"]
        delta = v[:, 2].mean() - v[:, 1].mean()
        np.testing.assert_allclose(delta, result["mean"], atol=1e-14)
        np.testing.assert_allclose(np.percentile(dif, [2.5, 97.5]), result["ci95"], atol=1e-14)


def table(path, rows):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    unique(path, s.getvalue().encode())


def unique(path, payload):
    if not path.exists():
        with path.open("xb") as f:
            f.write(payload)
    a.checked(path, a.fingerprint(payload))


def highlight(root, failures, dest):
    columns = ["source", "projected", "mix", "alpha", "final"]
    titles = ["Original", "Before paste", "Detail weight", "Outer alpha", "Final"]
    output = Image.new("RGB", (5 * 262 + 30, 2 * 294 + 42), "#171b20")
    draw = ImageDraw.Draw(output)
    for j, label in enumerate(titles):
        draw.text((18 + 262 * j, 12), label, fill="white", font=ImageFont.load_default(size=15))
    for pos, i in enumerate(failures):
        y = 42 + pos * 294
        draw.text(
            (18, y),
            f"#{i:03}    /    {a.group(i)}",
            fill="#ffbd8c",
            font=ImageFont.load_default(size=14),
        )
        for j, col in enumerate(columns):
            with Image.open(root / "inspection/png" / f"{i:03}" / (col + ".png")) as img:
                output.paste(img, (18 + j * 262, y + 20))
    buf = io.BytesIO()
    output.save(buf, format="PNG")
    unique(dest / "glasses.png", buf.getvalue())


def verify(root, historical):
    refs = a.tiles(historical / "gallery_manifest/completion.json", historical / "sample.html")
    a.checked(historical / "completion.json", a.EVALUATED)
    evidence = viewer.verify(root / "inspection", INSPECT)
    inputs = json.loads(a.checked(root / "input_audit.json", INPUTS))
    e = root / "evaluation"
    meta = json.loads(a.checked(e / "completion.json", SCORED))
    if {s["frozen"] for s in (evidence, meta, inputs)} != {FROZEN} or evidence[
        "evaluation"
    ] != SCORED:
        raise ValueError("Mixed releases")
    for fn, sha in meta["sha256"].items():
        a.checked(e / fn, sha)
    with np.load(e / "predictions.npz", allow_pickle=False) as f:
        z = dict(f)
    np.testing.assert_array_equal(z["index"], list(refs))
    measured = independent(z)
    result = json.loads((e / "results.json").read_bytes())
    readings = list(csv.DictReader((e / "per_image.csv").read_text().splitlines()))
    ledger = list(csv.DictReader((e / "ledger.csv").read_text().splitlines()))
    out = root / "checks"
    out.mkdir(exist_ok=True)
    notes = {}
    images = {}
    outside = 0
    failures = []
    for j, (i, t, r, inp) in enumerate(zip(refs, ledger, readings, inputs["rows"], strict=True)):
        if not (
            i == int(t["index"]) == int(r["index"]) == inp["index"]
            and r["group"] == a.group(i)
            and int(r["partner"]) == inp["partner"] == refs[i]["partner"]
        ):
            raise ValueError("Row permutation")
        d = root / "inspection/png" / f"{i:03}"
        images[i], n = prove_pixels(d, refs[i], t, z["png_sha256"][j])
        outside += n
        for k, flags in measured.items():
            for q, arm in enumerate(ARMS):
                if bool(int(r[arm + "_" + k])) != bool(flags[j, q]):
                    raise ValueError(f"Wrong {arm} {k} in per-image CSV")
        if all(v["opaque"] > 0 and v["opaque"] == v["opaque_no_detail"] for v in inp["eyes"]):
            failures.append(i)
        r["both_eyes_without_detail"] = int(i in failures)
    if failures != [30, 29]:
        raise ValueError("Different eye detail audit")
    highlight(root, failures, out)
    for key, s in [("random32", slice(0, 32)), ("diagnostic20", slice(32, 52))]:
        check_intervals(
            {k: v[s] for k, v in measured.items()}, z["labels"][s], result["groups"][key]
        )
        table(out / (key + ".csv"), readings[s])
        notes[key] = dict(n=len(readings[s]), counts=result["groups"][key]["counts"])
    raw = a.checked(root / "gallery/blind.html", PAGE)
    sides = verify_album(raw, images)
    record = dict(
        frozen=FROZEN,
        scored=SCORED,
        inspection=INSPECT,
        inputs=INPUTS,
        album=PAGE,
        source_rgb_verified=len(refs),
        outside_unchanged=outside,
        blind_E0_left=sides,
        grouped=notes,
        eyes_lost=failures,
        human="pending",
        n_replicates=5000,
        verification="Independent PNG, identity, expression, pairing and interval checks",
    )
    unique(out / "verified.json", (json.dumps(record, indent=2) + "\n").encode())
    print("Verified 52 pairs,", outside, "exterior pixels and 156 decisions per metric")
    print("Severe eye-detail failures (not excluded):", failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("historical", type=Path)
    args = parser.parse_args()
    verify(args.root, args.historical)
