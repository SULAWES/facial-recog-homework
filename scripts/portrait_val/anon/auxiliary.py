"""After sealing, measure the supervision gap on final PNGs. No formal inference."""

import argparse
import sys
from itertools import combinations

from . import contract as c

if __name__ == "__main__" and sys.argv[1:2] in (["smoke"], ["measure"]):
    c.protect()

import cv2
import numpy as np
import torch
from scipy.special import rel_entr
from scipy.stats import spearmanr

from facial_recog.datasets.transforms import align_five_points

from .. import direct384 as direct
from ..gallery_guided384 import B_SEAL
from ..motion_metrics import Paired, estimate
from ..protocol import LOCK, check, digest, load_png, read, write
from . import fusion, render, teachers

BUFFALO = "/root/autodl-tmp/geoanon/selector/buffalo_s.onnx"
WIDTH = 5  # source, A, B, B1 and B2 in the original reference run


def fixed_images(images):
    """Keep the BF16 teacher kernel shape fixed even for fewer comparison arms."""
    if not 2 <= len(images) <= WIDTH:
        raise ValueError("Unexpected auxiliary panel width")
    return images + [images[-1]] * (WIDTH - len(images))


def auxiliary_path(here, arms, smoke=False):
    # The original five-column run already has the correct shape. Preserve prior attempts.
    base = "aux_smoke" if smoke else "aux"
    return c.local(here / (base if "B1" in arms else base + "_fixed"))


class Buffalo:
    """Read-only CPU copy of the independent historical proxy-screening model."""

    def __init__(self):
        check(BUFFALO, read(LOCK)["files"][BUFFALO])
        sys.path.append(
            "/root/autodl-tmp/geoanon/diagnostic_assets/crop_env/lib/python3.12/site-packages"
        )
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(BUFFALO, opts, providers=["CPUExecutionProvider"])
        self.key = self.session.get_inputs()[0].name

    def __call__(self, image, five):
        chip = align_five_points(image, five, 112)
        x = (chip.transpose(2, 0, 1)[None].astype(np.float32) - 127.5) / 127.5
        emb = self.session.run(None, {self.key: x})[0][0]
        return emb / np.linalg.norm(emb)


def js(prob, reference):
    mid = 0.5 * (prob + reference)
    return 0.5 * (rel_entr(prob, mid) + rel_entr(reference, mid)).sum(-1)


@torch.no_grad()
def measure(run, smoke):
    here = c.local(c.BASE / run)
    _, _, rows = direct.inputs()
    plan, items = c.sealed(run, rows)
    dest = auxiliary_path(here, plan["arms"], smoke)
    records = {k: items for k in plan["arms"]}
    if "B1" in records:
        check(direct.REPORT / "frozen.json", B_SEAL)
        check(
            direct.REPORT / "selection.json", read(direct.REPORT / "frozen.json")["selection.json"]
        )
        first = read(direct.REPORT / "selection.json")["items"]
        direct.validate(rows, first)
        records = {"A": first, "B": first, **records}
    dest.mkdir(exist_ok=False)
    network = teachers.Teachers()
    id2label = network.vit.config.id2label
    order = [id2label[j].lower() for j in range(7)]
    buffalo = Buffalo()
    out = []
    for i, row in enumerate(rows[:3] if smoke else rows):
        x = render.source(row)
        images = [x["src"]]
        for col, values in records.items():
            t = values[i][col]
            images.append(load_png(t["png"], t["sha256"]))
        batch = {
            k: torch.as_tensor(np.stack([x[k]] * WIDTH), device="cuda")
            for k in ("box", "quad", "theta")
        }
        rgb = fusion.pixels(torch.from_numpy(np.stack(fixed_images(images))).cuda())
        y = {k: v[: len(images)] for k, v in network(rgb, batch).items()}
        p = y["logits"].softmax(1).cpu().numpy().astype(float)
        ids = y["id"].cpu().numpy()
        buff = np.stack([buffalo(image, x["five"]) for image in images])
        u = y["au"].cpu().numpy()
        out.append(
            dict(
                vit=p.argmax(1),
                js=js(p[1:], p[:1]),
                libre_mae=np.abs(u[1:] - u[:1]).mean(1),
                casia=ids[1:] @ ids[0],
                buffalo=buff[1:] @ buff[0],
            )
        )
        if (i + 1) % 64 == 0:
            print(i + 1, list(records), flush=True)
    packet = {k: np.array([record[k] for record in out]) for k in out[0]}
    if not all(np.isfinite(v).all() for v in packet.values()):
        raise ValueError("Invalid auxiliary evidence")
    with (dest / "signals.npz").open("xb") as f:
        np.savez_compressed(f, **packet)
    write(
        dest / "complete.json",
        dict(
            n=len(out),
            batch=WIDTH,
            columns=list(records),
            order=order,
            sha256=digest(dest / "signals.npz"),
            archive=digest(here / "frozen.json"),
            code=digest(__file__),
        ),
    )
    print("Sealed independent signals", len(out), order, flush=True)


def join(runs):
    """Reporting only. No image generation, filtering or model selection."""
    from .evidence import read_seals

    _, _, d, reports, locks = read_seals(runs)
    report = reports[runs[-1]]
    w = d["weights"]
    boot = Paired(d["labels"], w)
    values = {}
    seals = {}
    original = None
    for run in runs:
        here = c.BASE / run
        folder = auxiliary_path(here, read(here / "plan.json")["arms"])
        meta = read(folder / "complete.json")
        if meta.get("batch", 1 + len(meta["columns"])) != WIDTH:
            raise ValueError("Auxiliary teacher batch mismatch")
        seals[run] = digest(folder / "complete.json")
        check(folder.parent / "frozen.json", meta["archive"])
        check(folder / "signals.npz", meta["sha256"])
        if meta["order"] != report["classes"] or meta["n"] != len(w):
            raise ValueError("Auxiliary class order or cohort mismatch")
        with np.load(folder / "signals.npz") as z:
            vt = z["vit"][:, 0]
            if original is not None:
                np.testing.assert_array_equal(vt, original)
            original = vt
            for j, k in enumerate(meta["columns"]):
                v = {name: z[name][:, j] for name in ("js", "libre_mae", "casia", "buffalo")}
                v["vit"] = z["vit"][:, j + 1] == vt
                values[k] = v
    official = report["columns"]

    def corr(a, b):
        return float(spearmanr(a, b).statistic)

    jth = {k: official.index(k) for k in values}
    scratch = d["original_classes"][:, 0]
    stats = dict(
        verified=locks,
        aux=seals,
        code=digest(__file__),
        source_agreement=estimate(boot.ratio(original == scratch)),
        points={},
        rank={},
        pairs={},
    )
    draws = {k: {m: boot.ratio(x) for m, x in v.items()} for k, v in values.items()}
    for k, j in jth.items():
        stats["points"][k] = {m: estimate(a) for m, a in draws[k].items()}
        stats["rank"][k] = {m: corr(values[k][m], d["cosine"][:, j]) for m in ("casia", "buffalo")}
    for left, right in combinations(jth, 2):
        i, j = jth[left], jth[right]
        delta = d["cosine"][:, j] - d["cosine"][:, i]
        stats["pairs"][right + "-" + left] = dict(
            rank={m: corr(values[right][m] - values[left][m], delta) for m in ("casia", "buffalo")},
            metrics={m: estimate(draws[right][m] - draws[left][m]) for m in draws[left]},
        )
    path = c.local(c.BASE / runs[-1] / "supervision.json")
    write(path, stats)
    print("Supervision report", path, digest(path))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("stage", choices=("smoke", "measure", "join"))
    args.add_argument("runs", nargs="+", type=c.name)
    opt = args.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if opt.stage == "join":
        join(opt.runs)
    elif len(opt.runs) == 1:
        measure(opt.runs[0], opt.stage == "smoke")
    else:
        raise ValueError("Measure each frozen run separately")
