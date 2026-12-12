"""Optional independent single-image review. No model predictions in the review UI."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.eval.m3_reliability import m3_audit as audit
from scripts.eval.m3_reliability.m3_audit import read, write
from scripts.eval.m3_reliability.m3_controls import images, snapshot


def assignment(labels, each=10):
    """Equal numbers by original scratch prediction. At least half a block between paired images."""
    rng = np.random.default_rng(42)
    indices = []
    for k in range(7):
        group = np.flatnonzero(labels == k)
        audit.require(len(group) >= each, "Insufficient support for the declared review sample")
        indices.extend(rng.choice(group, size=each, replace=False).tolist())
    rng.shuffle(indices)
    first = [(int(i), int(rng.integers(2))) for i in indices]
    second = [(i, 1 - side) for i, side in first]
    h = len(first) // 2
    for block in (0, h):
        part = second[block : block + h] if block == 0 else second[block:]
        rng.shuffle(part)
        second[block : block + len(part)] = part
    return first + second


def picture(rgb, box):
    x1, y1, x2, y2 = box
    crop = Image.fromarray(rgb[y1:y2, x1:x2]).resize((224, 224), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    crop.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build(root, out):
    audit.require(not out.exists(), "Output directory already exists")
    items, orig, cand, swap, hashes = snapshot(root)
    raw = orig.argmax(-1)
    anon = cand[np.arange(len(items)), swap["A"]].argmax(-1)
    cases = assignment(raw[:, 0])
    data, key = [], []
    for i, side in cases:
        pair = images(items[i])
        data.append(picture(pair[side], pair[2]))
        key.append(dict(pair=i, side=side, pred=(raw if side == 0 else anon)[i].tolist()))
    packet = json.dumps(data, separators=(",", ":"))
    tag = hashlib.sha256(packet.encode()).hexdigest()[:20]
    template = Path(__file__).with_name("single_view.html.in").read_text(encoding="utf-8")
    html = template.replace("__ID__", tag).replace("__IMAGES__", packet)
    out.mkdir(parents=True, exist_ok=False)
    (out / "review.html").write_text(html, encoding="utf-8")
    write(
        out / "private_key.json",
        dict(
            survey=tag,
            rows=key,
            seed=42,
            sources=hashes,
            classes=audit.CLASSES,
            models=audit.MODELS,
        ),
    )
    print("Local review prepared. Keep the key separate. No human ratings have been collected.")


def summarize(key, answers):
    """Require 3 independent ratings. No majority for abstentions, ties or 3 distinct answers."""
    audit.require(len(answers) == 3, "Three independent ratings required")
    audit.require(
        len({a["rater"].strip().casefold() for a in answers}) == 3
        and all(isinstance(a["rater"], str) and a["rater"].strip() for a in answers),
        "Use distinct pseudonymous rater codes",
    )
    rows = key["rows"]
    audit.require(
        tuple(key["models"]) == audit.MODELS and tuple(key["classes"]) == audit.CLASSES,
        "Incompatible key",
    )
    for a in answers:
        audit.require(
            a["survey"] == key["survey"]
            and len(a["answers"]) == len(rows)
            and all(type(x) is int and x in range(8) for x in a["answers"]),
            "Incompatible or incomplete responses",
        )
    v = np.asarray([a["answers"] for a in answers])
    freq = np.stack([(v == i).sum(0) for i in range(7)], axis=1)
    maj = np.where(freq.max(1) >= 2, freq.argmax(1), -1)
    sides = np.array([r["side"] for r in rows])
    pred = np.array([r["pred"] for r in rows])
    idx = [
        np.array(sorted(np.flatnonzero(sides == s), key=lambda i: rows[i]["pair"])) for s in (0, 1)
    ]
    a, b = idx
    audit.require(
        len(rows) == 140
        and len(a) == len(b) == 70
        and len({rows[i]["pair"] for i in a}) == 70
        and [rows[i]["pair"] for i in a] == [rows[i]["pair"] for i in b],
        "Wrong side pairing",
    )
    result = dict(
        survey=key["survey"],
        design="10 per original Scratch class, diagnostic only",
        raters=3,
        majority="at least two of three choose the same class 0..6",
        sides={},
    )
    for side, name in zip(idx, ("original", "A"), strict=True):
        usable = side[maj[side] >= 0]
        result["sides"][name] = dict(
            n=len(side),
            consensus_n=len(usable),
            abstention_votes=int((v[:, side] == 7).sum()),
            unanimous_n=int((freq[side].max(1) == 3).sum()),
            model_agreement={
                m: audit.mean(maj[usable] == pred[usable, j]) for j, m in enumerate(audit.MODELS)
            },
        )
    ok = (maj[a] >= 0) & (maj[b] >= 0)
    hsame, msame = maj[a] == maj[b], pred[a, 0] == pred[b, 0]
    result["pairs"] = {}
    for name, subset in audit.group_labels(pred[a, 0]):
        keep = ok & subset
        result["pairs"][name] = dict(
            n=int(subset.sum()),
            no_pair_consensus=int((subset & ~ok).sum()),
            human_same_M3_same=int((keep & hsame & msame).sum()),
            human_same_M3_changed=int((keep & hsame & ~msame).sum()),
            human_changed_M3_same=int((keep & ~hsame & msame).sum()),
            human_changed_M3_changed=int((keep & ~hsame & ~msame).sum()),
            original_M3_agrees_n=int(((maj[a] == pred[a, 0]) & subset).sum()),
            original_consensus_n=int(((maj[a] >= 0) & subset).sum()),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--reports", type=Path, default=Path("outputs/reports/val"))
    prep.add_argument("--out", type=Path, required=True)
    tally = sub.add_parser("tally")
    tally.add_argument("--key", type=Path, required=True)
    tally.add_argument("--responses", type=Path, nargs=3, required=True)
    tally.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.operation == "prepare":
        build(args.reports, args.out)
    else:
        output = summarize(read(args.key), [read(f) for f in args.responses])
        write(args.output, output)
        print(args.output)
