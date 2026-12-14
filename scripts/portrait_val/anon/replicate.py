"""Post-seal replication of teacher disagreement and identity-level diagnostics.

The ViT pass has no access to official predictions. The final join is a
different, CPU-only process and cannot generate new images.
"""

import argparse
import hashlib
import sys
from itertools import combinations

from . import contract as c

if __name__ == "__main__" and sys.argv[1:2] == ["measure"]:
    c.protect()

import numpy as np
import torch

from .. import direct384 as direct
from ..motion_metrics import Paired, estimate
from ..protocol import check, digest, load_png, read, write
from . import auxiliary, four, fusion, teachers

NAMES = ["First0", "First", "Four", "Dplus"]


@torch.inference_mode()
def classify(model, row, files):
    x = direct.canvas(row)[0]
    frames = auxiliary.fixed_images([x] + [load_png(f["png"], f["sha256"]) for f in files])
    images = fusion.pixels(torch.from_numpy(np.stack(frames)).cuda())
    boxes = torch.tensor([row["box"]] * len(frames), device=images.device)
    scores = teachers.logits(model, images, boxes)
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite teacher output")
    return scores.argmax(1).cpu().numpy()[: 1 + len(files)]


def reference_check(model, prior, lock):
    root = c.local(c.BASE / prior)
    check(root / "frozen.json", lock)
    check(root / "selection.json", read(root / "frozen.json")["selection.json"])
    rows = read(root / "selection.json")["items"]
    aux = root / "aux_fixed"
    stamp = read(aux / "complete.json")
    check(root / "frozen.json", stamp["archive"])
    check(aux / "signals.npz", stamp["sha256"])
    with np.load(aux / "signals.npz") as data:
        reference = data["vit"]
    for i in (0, 134, 301, 383):
        row = rows[i]
        got = classify(model, row, [row[key] for key in stamp["columns"]])
        np.testing.assert_array_equal(got, reference[i])
    return digest(aux / "complete.json")


def measure(run, control, prior):
    base = c.local(c.BASE / run)
    entries = four.rows(run)
    four_paths = four.bind(control, run, entries)
    plan = read(base / "plan.json")
    for module in (auxiliary, fusion, teachers):
        name = module.__name__.split(".")[-1] + ".py"
        check(module.__file__, plan["recipe"]["code"][name])
    model = teachers.vit_teacher()
    order = [model.config.id2label[i].lower() for i in range(7)]
    stamp = reference_check(model, prior, plan["prior"])
    print("Historical five-image ViT panels verified", flush=True)
    values = []
    signatures = hashlib.sha256()
    for i, (row, prefix) in enumerate(zip(entries, four_paths, strict=True)):
        refs = [prefix if k == "Four" else row[k] for k in NAMES]
        values.append(classify(model, row, refs))
        signatures.update(row["source_geometry_digest"].encode("ascii"))
        if (i + 1) % 256 == 0:
            print("Measured", i + 1, flush=True)
    folder = c.local(base / "teacher")
    folder.mkdir(exist_ok=False)
    with (folder / "labels.npy").open("xb") as f:
        np.save(f, np.stack(values), allow_pickle=False)
    write(
        folder / "complete.json",
        dict(
            frozen=digest(base / "frozen.json"),
            four=digest(c.BASE / control / "frozen.json"),
            reference=stamp,
            ordered_signatures=signatures.hexdigest(),
            code=digest(__file__),
            columns=NAMES,
            classes=order,
            labels=digest(folder / "labels.npy"),
        ),
    )
    print("Teacher labels locked", len(entries), digest(folder / "complete.json"))


def transfer(original, predictions, teacher, boot, names):
    """Do improvements reverse when the training teacher disagrees on the input?"""
    from .diagnose import conditional

    if predictions.shape != (len(original), len(names)) or teacher.shape != (
        len(original),
        1 + len(names),
    ):
        raise ValueError("Missing teacher column")
    same = teacher[:, 0] == original
    main = predictions == original[:, None]
    toward_teacher = predictions == teacher[:, :1]
    vit = teacher[:, 1:] == teacher[:, :1]
    rates = {key: boot.ratio(vit[:, j]) for j, key in enumerate(names)}
    comparisons = {}
    for i, j in combinations(range(len(names)), 2):
        key = f"{names[j]}-{names[i]}"
        rates[key] = rates[names[j]] - rates[names[i]]
        comparisons[key] = dict(
            main=conditional(main[:, i], main[:, j], same, boot),
            toward_teacher=estimate(
                boot.ratio(toward_teacher[:, j], ~same) - boot.ratio(toward_teacher[:, i], ~same)
            ),
        )
    return dict(
        n=len(original),
        agree=int(same.sum()),
        agreement=estimate(boot.ratio(same)),
        vit={k: estimate(v) for k, v in rates.items()},
        groups=comparisons,
    )


def by_identity(labels, hits):
    """Anonymized distribution of per-person match rates, with equal person weights."""
    _, ix, n = np.unique(labels, return_inverse=True, return_counts=True)
    values = np.bincount(ix, weights=hits) / n
    return dict(
        identities=len(n),
        min_images=int(n.min()),
        max_images=int(n.max()),
        mean=float(values.mean()),
        median=float(np.median(values)),
        p90=float(np.percentile(values, 90)),
        maximum=float(values.max()),
        at_least_half=int(np.count_nonzero(values >= 0.5)),
        none=int(np.count_nonzero(values == 0)),
    )


def report(run, control, prior):
    from . import diagnose
    from .recount import verify

    base = c.local(c.BASE / run)
    ev = base / "evaluation"
    folder = base / "teacher"
    score = read(ev / "completion.json")
    vit = read(folder / "complete.json")
    check(c.BASE / prior / "evaluation/completion.json", score["prior"])
    check(c.BASE / prior / "aux_fixed/complete.json", vit["reference"])
    for stamp in (score, vit):
        check(base / "frozen.json", stamp["frozen"])
        check(c.BASE / control / "frozen.json", stamp["four"])
    check(__file__, vit["code"])
    check(folder / "labels.npy", vit["labels"])
    for file, sha in score["sha256"].items():
        check(ev / file, sha)
    labels = np.load(folder / "labels.npy", allow_pickle=False)
    result = read(ev / "results.json")
    if (
        result["n"] != 2220
        or result["classes"] != vit["classes"]
        or result["columns"] != NAMES
        or vit["columns"] != NAMES
    ):
        raise ValueError("Column, class or population drift")
    records = four.rows(run)
    with np.load(ev / "predictions.npz") as z:
        data = dict(z)
    np.testing.assert_array_equal(data["paths"], [r["input"] for r in records])
    np.testing.assert_array_equal(data["columns"], NAMES)
    np.testing.assert_array_equal(data["weights"], np.ones(len(records)))
    detections = [read(ev / k / "redetection.json") for k in NAMES]
    audit = verify(data, detections, result)
    boot = Paired(data["labels"], data["weights"])
    first = data["original_classes"][:, 0]
    y = data["pred_cls"][:, :, 0]
    fixed = data["cosine"] >= result["threshold"]
    within = np.array([r["choice"]["within_reference"] for r in records])
    diagnostic = dict(
        official=digest(ev / "completion.json"),
        auxiliary=digest(folder / "complete.json"),
        signatures=vit["ordered_signatures"],
        code=digest(__file__),
        audit=audit,
        transfer=transfer(first, y, labels, boot, NAMES),
        per_identity={k: by_identity(data["labels"], fixed[:, j]) for j, k in enumerate(NAMES)},
        reference_groups=diagnose.conditional(fixed[:, 1], fixed[:, -1], within, boot),
    )
    dest = c.local(base / "secondary")
    dest.mkdir(exist_ok=False)
    table = dest / "changes.csv"
    diagnose.row_table(table, data, result, list(combinations(NAMES, 2)))
    write(dest / "replication.json", dict(**diagnostic, changes=digest(table)))
    print("Checked all comparisons", audit, digest(dest / "replication.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("measure", "report"))
    ap.add_argument("run", type=c.name)
    ap.add_argument("--four", type=c.name, required=True)
    ap.add_argument("--prior", type=c.name, required=True)
    args = ap.parse_args()
    torch.set_num_threads(2)
    task = measure if args.stage == "measure" else report
    task(args.run, args.four, args.prior)
