"""Independent source-only diagnostic pass over the two historical cohorts."""

import argparse

from ..anon import contract as c

if __name__ == "__main__":
    c.protect()

import cv2
import numpy as np
import torch

from .. import direct384 as direct
from ..anon import four, fusion, partners, teachers
from ..protocol import check, digest, read, write
from . import signals, targets

ARCHIVES = {
    "dp_clean": "374a769c189e557663185bc95b43ab1256b266176efd72717d0e952f2083a1d9",
    "val_clean": "42d296c8bde54fa783db1147e17800ec81e4f82bbe9e17e5f0e6eff308a2ebce",
}


def rows():
    full, subset, _ = direct.inputs()
    index = set(subset)
    more = [i for i in range(len(full)) if i not in index]
    result = []
    for (run, seal), ids in zip(ARCHIVES.items(), (subset, more), strict=True):
        check(c.BASE / run / "frozen.json", seal)
        entries = four.rows(run)
        for i, row in zip(ids, entries, strict=True):
            if (i, full[i].path) != (row["full_index"], row["input"]):
                raise ValueError("Val pairing drift")
            if partners.choose(row["proposals"], i) != row["choice"]:
                raise ValueError("D+ trace changed")
        result.extend(entries)
    return full, result


@torch.inference_mode()
def run(name):
    full, items = rows()
    root = c.local(c.BASE / name)
    root.mkdir(exist_ok=False)
    vit = teachers.vit_teacher()
    vote = targets.vote_model()
    names = targets.class_order()
    if [vit.config.id2label[i].lower() for i in range(7)] != names:
        raise ValueError("Teacher label order drift")
    # Preserve the historical BF16 panel shape rather than comparing a new
    # argmax grouping with an old one. Every tile contains the same source.
    logits, probs = [], []
    for i in range(0, len(full), 64):
        rows_i = items[i : i + 64]
        src = np.stack([direct.canvas(r)[0] for r in rows_i])
        boxes = np.array([r["box"] for r in rows_i])
        probs.append(targets.posterior(vote, src, boxes))
        rgb = fusion.pixels(torch.from_numpy(src).cuda())
        b = torch.from_numpy(boxes).cuda()
        for image, box in zip(rgb, b, strict=True):
            z = teachers.logits(vit, image.repeat(5, 1, 1, 1), box.repeat(5, 1))
            logits.append(z[0])
        if i % 512 == 0:
            print("Val sources", i)
    vote_prob = torch.cat(probs)
    out = targets.compare(torch.stack(logits), vote_prob, names)
    raw = {k: v.cpu().numpy() for k, v in out.items()}
    prior = c.BASE / "val_clean/teacher"
    check(prior / "labels.npy", read(prior / "complete.json")["labels"])
    np.testing.assert_array_equal(np.load(prior / "labels.npy")[:, 0], raw["vit7"][384:].argmax(1))
    ids = np.asarray([t["full_index"] for t in items])
    with (root / "sources.npz").open("xb") as f:
        np.savez_compressed(f, **raw, full_index=ids, vote9=vote_prob.cpu().numpy())
    write(root / "complete.json", dict(
        code=digest(__file__), signals=digest(signals.__file__), targets=digest(targets.__file__),
        archive=ARCHIVES, votes=targets.VOTE_SHA, sha256=digest(root / "sources.npz"),
    ))
    print("Source agreement", (raw["vit7"].argmax(1) == raw["plus7"].argmax(1)).mean())
    print("g", np.quantile(raw["g"], [0.1, 0.5, 0.75, 0.9, 0.99]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(parser.parse_args().name)
