"""Exploratory JS re-read of the locked original/A survey. No selection or generation."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from facial_recog.core.config import load_runtime_config
from facial_recog.datasets.ferplus import CHECKPOINTS, CLASSES, CONFIG, sha256
from facial_recog.datasets.transforms import clahe_gray, clip_box
from facial_recog.evaluation.ferplus import entropy, probabilities, seven_way
from facial_recog.preprocessing.face_geometry import (
    load_geometry,
    source_image_to_canvas,
    source_to_canvas_box,
)

KEY = "m3_reliability_ddf156e/2753153/review/private_key.json"
TABLE = "portrait_val384_swap224/selection.json"
PINS = "m3_external_v2/predictions/pins_val.npz"
SWAP = "portrait_val384_swap224/evaluation/predictions.npz"
LOCK = {
    KEY: "817c705e2c3914e2854ea00fdf31fc2e2897ebf7e20a2d8f63a95ed971cd3904",
    TABLE: "ab03f886eb635dc8e6f91daa3eb6122ccd12c352cf833550a416019853aedeca",
    PINS: "1dd3bb39ef187252fc1b872aabc0ac67bcba7dc4a9ba8b55a9e61c20379a020a",
    SWAP: "971fd5d5f231e5d623db7c41fb880200a43f2425699a872eaaa18bb550860005",
}
BEST = "6fa21f8d88da1d698876a145f70884403d90bbc66bf3198f93d100128a48f1cd"
RESPONSE = "15abf5035f1f71d142c594c9d45a138a9aeb3503af320c3e276d6db1ad3804e4"
MODELS = ("plus9", "plus7", "scratch", "pretrained")
NAMES = ("M3+ (9)", "M3+ (7)", "Scratch", "R34")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def survey(key, response):
    """Join in questionnaire order, retaining the original zero-based ledger index."""
    require(key["survey"] == response["survey"] == "ca899662c0ca089b2ca3", "Wrong survey")
    require(tuple(key["classes"]) == CLASSES[:7], "Wrong class order")
    require(key["models"][:2] == ["scratch", "pretrained"], "Wrong model order")
    by_pair = {}
    for question, (row, answer) in enumerate(zip(key["rows"], response["answers"], strict=True)):
        i, side = row["pair"], row["side"]
        require(type(answer) is int and answer in range(8), "Invalid answer")
        endpoints = by_pair.setdefault(i, {})
        require(side in (0, 1) and side not in endpoints, "Duplicate or invalid side")
        endpoints[side] = (answer, question, *row["pred"][:2])
    require(len(by_pair) == 70 and all(len(v) == 2 for v in by_pair.values()), "Unpaired")
    indices = np.array(sorted(by_pair))
    values = np.array([[by_pair[i][s] for s in (0, 1)] for i in indices])
    valid = (values[:, :, 0] < 7).all(axis=1)
    require(valid.sum() == 68, "Wrong valid count")
    data = values[valid]
    same = data[:, 0, [0, 2, 3]] == data[:, 1, [0, 2, 3]]
    require(same.sum(0).tolist() == [25, 25, 23], "Historical retention mismatch")
    require((same[:, 1:] == same[:, :1]).sum(0).tolist() == [38, 36], "Agreement mismatch")
    return indices[valid], data


def frames(archive, item):
    pins = load_runtime_config("configs/data.yaml", "data")["pins"]
    rel = Path(item["input"])
    src = Path(pins["root"]) / rel
    geom = Path(pins["manifest"]).parent / "geometry" / rel.with_suffix(".npz")
    require(sha256(src) + sha256(geom) == item["source_geometry_digest"], "Source changed")
    g = load_geometry(geom)
    box = clip_box(source_to_canvas_box(g.face_box, g), (256, 256))
    require(tuple(g.canvas_size) == (256, 256) and list(box) == item["box"], "Box changed")
    with Image.open(src) as image:
        canvas = source_image_to_canvas(image.convert("RGB"), g)
    chosen = item["choices"]["A"]
    candidate = item["candidates"][chosen["column"]]
    png = archive / candidate["png"]
    require(sha256(png) == chosen["sha256"] == candidate["sha256"], "A PNG changed")
    with Image.open(png) as image:
        require(image.size == (256, 256) and image.mode == "RGB", "Unexpected frame")
        anon = np.array(image)
    return [(canvas, box), (anon, box)]


def load_pairs(archive, response):
    root = archive / "outputs/reports/val"
    for path, expected in LOCK.items():
        require(sha256(root / path) == expected, f"Archive changed: {path}")
    require(sha256(response) == RESPONSE, "Expected the de-identified single response")
    key = json.loads((root / KEY).read_text())
    idx, data = survey(key, json.loads(response.read_text()))
    items = json.loads((root / TABLE).read_text())["items"]
    rows = [items[i] for i in idx]
    full = [r["full_index"] for r in rows]
    with np.load(root / PINS) as orig, np.load(root / SWAP) as swap:
        cols = swap["A"][idx]
        ids = swap["labels"][idx]
        require(np.array_equal(ids, orig["labels"][full]), "Identity mismatch")
        require(np.array_equal([r["box"] for r in rows], orig["boxes"][full]), "Box mismatch")
        paths = [r["input"] for r in rows]
        require(np.array_equal(paths, swap["paths"][idx]), "A order changed")
        require(np.array_equal(paths, orig["paths"][full]), "Original order changed")
        require(np.array_equal(cols, [r["choices"]["A"]["column"] for r in rows]), "Slot")
        require(
            np.array_equal(
                swap["png_sha256"][idx, cols], [r["choices"]["A"]["sha256"] for r in rows]
            ),
            "Wrong A",
        )
        refs = {}
        for j, model in enumerate(MODELS[2:]):
            refs[model] = np.stack([orig[model + "_fer"][full], swap[model][idx, cols]], 1)
            require(np.array_equal(refs[model].argmax(2), data[:, :, j + 2]), "Key mismatch")
    batch = [frame for item in rows for frame in frames(archive, item)]
    return idx, data, ids, batch, refs


def plus_predict(batch):
    import torch

    from facial_recog.evaluation.external_models import crops
    from facial_recog.models.fer import build_fer_model

    path = CHECKPOINTS / "best.pt"
    require(sha256(path) == BEST, "Wrong M3+ checkpoint")
    config = load_runtime_config(CONFIG, "ferplus")
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(state["epoch"] == 15 and state["metadata"]["config"] == config, "Config mismatch")
    require(tuple(state["metadata"]["classes"]) == CLASSES, "Wrong M3+ classes")
    model = build_fer_model(config["model"])
    model.load_state_dict(state["model"], strict=True)
    model.cuda().eval()
    pre = config["preprocessing"]
    images = [
        clahe_gray(
            img,
            size=tuple(config["model"]["input_size"]),
            clip_limit=pre["clahe_clip_limit"],
            tile_grid_size=pre["clahe_tile_grid_size"],
        )
        for img in crops(batch)
    ]
    x = torch.from_numpy(np.stack(images)[:, None]).float().div_(127.5).sub_(1).cuda()
    with torch.inference_mode():
        return ((model(x).softmax(1) + model(x.flip(3)).softmax(1)) / 2).cpu().numpy()


def predict(batch, refs):
    from facial_recog.evaluation.external_models import build_evaluator

    specs = load_runtime_config("configs/eval/external_val.yaml", "external_eval")["evaluators"]
    nine = plus_predict(batch)
    preds = {"plus9": nine, "plus7": seven_way(nine)}
    replay = {}
    for model, ref in refs.items():
        net = build_evaluator(model, specs[model])
        p = net.predict(batch)["fer"]
        require(np.array_equal(p.argmax(1), ref.reshape(-1, 7).argmax(1)), "Replay mismatch")
        replay[model] = dict(
            max_abs=float(abs(p.reshape(ref.shape) - ref).max()), sha256=specs[model]["sha256"]
        )
        preds[model] = p
    return preds, replay


def divergence(pred):
    """Adjacent rows are original then A. Natural logs, not the square-root distance."""
    p = probabilities(pred, pred.shape[1])
    require(len(p) % 2 == 0, "Missing endpoint")
    p = p / p.sum(1, keepdims=True)
    a, b = p[::2], p[1::2]
    return np.maximum(entropy((a + b) / 2) - (entropy(a) + entropy(b)) / 2, 0)


def cluster_auc(y, js, ids):
    """Same identity draws across all scores. Count tied pairs as half a win."""
    _, groups = np.unique(ids, return_inverse=True)
    n = int(groups.max()) + 1
    freq = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=5000)[:, groups]
    positive, negative = freq[:, y], freq[:, ~y]
    denom = positive.sum(1) * negative.sum(1)
    valid = denom > 0
    samples = []
    for score in -js.T:
        diff = score[y, None] - score[None, ~y]
        credit = (diff > 0).astype(float) + 0.5 * (diff == 0)
        wins = ((positive @ credit) * negative).sum(1)
        samples.append(wins[valid] / denom[valid])
    return np.stack(samples, axis=1)


def interval(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def describe(x):
    q1, median, q3 = np.quantile(x, [0.25, 0.5, 0.75])
    return dict(n=len(x), mean=float(x.mean()), q1=q1, median=median, q3=q3)


def summarize(y, js, ids):
    draws = cluster_auc(y, js, ids)
    metrics = {}
    for j, name in enumerate(MODELS):
        x = js[:, j]
        metrics[name] = dict(
            kept=describe(x[y]),
            changed=describe(x[~y]),
            auc=float(roc_auc_score(y, -x)),
            ci=interval(draws[:, j]),
        )
    delta = {}
    for j, name in enumerate(MODELS[1:], 1):
        delta[name] = dict(
            auc=metrics["plus9"]["auc"] - metrics[name]["auc"],
            ci=interval(draws[:, 0] - draws[:, j]),
        )
    return dict(
        models=metrics,
        plus9_minus=delta,
        identities=len(np.unique(ids)),
        valid_draws=len(draws),
        seed=42,
        positive="same valid human label",
        score="-JS",
    )


def typical(y, js):
    """Illustrate both directions without choosing a decision threshold."""
    ranks = rankdata(js, axis=0)
    gap = ranks[:, 0] - ranks[:, 2:].mean(axis=1)
    chosen = {}
    for label, key in [
        ("Kept / largest M3+ JS", np.where(y, js[:, 0], -np.inf)),
        ("Changed / smallest M3+ JS", np.where(~y, -js[:, 0], -np.inf)),
        ("M3+ ranks higher than baselines", gap),
        ("M3+ ranks lower than baselines", -gap),
    ]:
        i = next(i for i in np.argsort(-key, kind="stable") if i not in chosen)
        chosen[int(i)] = label
    return chosen


def plot(out, y, js, metrics):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, figsize=(10, 7.5), sharex=True)
    rng = np.random.default_rng(42)
    for ax, title, x, name in zip(axes, NAMES, js.T, MODELS, strict=True):
        for row, mask, color in [(1, y, "#087e83"), (0, ~y, "#bb4931")]:
            vals = x[mask]
            ax.scatter(
                vals, row + rng.uniform(0.05, 0.48, len(vals)), s=17, color=color, alpha=0.75
            )
            lo, med, hi = np.quantile(vals, [0.25, 0.5, 0.75])
            ax.plot([lo, hi], [row - 0.16] * 2, lw=6, color=color, solid_capstyle="round")
            ax.plot(med, row - 0.16, "|", color="#142940", ms=12, mew=2)
        ax.set_yticks([1, 0], [f"Kept ({y.sum()})", f"Changed ({(~y).sum()})"])
        ax.set_ylim(-0.39, 1.68)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#dce3eb")
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontweight="bold")
        a = metrics[name]
        lo, hi = a["ci"]
        ax.set_title(f"AUROC {a['auc']:.3f}   [{lo:.3f}, {hi:.3f}]", loc="right", fontsize=10)
    axes[-1].set_xlim(-0.01, np.log(2) + 0.01)
    axes[-1].set_xlabel("Jensen-Shannon divergence (nats)   /   lower = more similar")
    fig.suptitle("Single-rater reference   •   68 original / A pairs", fontsize=16)
    fig.text(
        0.5,
        0.02,
        "Dots: pairs     Bars: IQR and median     95% intervals: identity bootstrap",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.99))
    fig.savefig(out / "distribution.png", dpi=180)
    plt.close(fig)


def gallery(archive, out, examples, data):
    """Use the exact original survey thumbnails, never model inputs resized from HTML."""
    html = archive / "outputs/reports/val" / Path(KEY).with_name("review.html")
    require(
        sha256(html) == "4d6d8b3e416fff61b371d69f4446b6f2dcb41a59c0a43a3180d03258fbaeb32f",
        "Survey thumbnails changed",
    )
    tiles, _ = json.JSONDecoder().raw_decode(html.read_text().split("frames=", 1)[1])
    require(len(tiles) == 140, "Incomplete questionnaire")
    page = [
        '<!doctype html><meta charset="utf-8"><title>M3 paired JS</title>',
        "<style>body{font:16px system-ui;max-width:850px;margin:32px auto;color:#183447}"
        "article{border-top:1px solid #bbb;margin:25px 0}img{margin-right:12px}"
        "td,th{padding:6px 20px 6px 0;text-align:left}</style>",
        "<h1>单人盲评 · 分歧案例</h1>左为原图，右为固定 A。仅作探索性参考。",
    ]
    for i, case in examples.items():
        page.append(f"<article><h2>#{case['pair']} · {case['reason']}</h2>")
        for q in data[i, :, 1]:
            page.append(f'<img alt="Question {q + 1}" src="data:image/png;base64,{tiles[q]}">')
        page.append(
            f"<p>单人选择 {case['human']}</p><table>"
            "<tr><th>模型</th><th>Top-1 原图 → A</th><th>JS</th><th>升序排名</th></tr>"
        )
        for title, k in zip(NAMES, MODELS, strict=True):
            m = case[k]
            page.append(
                f"<tr><td>{title}</td><td>{m['labels']}</td>"
                f"<td>{m['js']:.5f}</td><td>{m['rank']}/68</td></tr>"
            )
        page.append("</table></article>")
    (out / "cases.html").write_text("".join(page), encoding="utf-8")


def write_results(out, archive, idx, data, ids, preds, replay):
    y = data[:, 0, 0] == data[:, 1, 0]
    js = np.column_stack([divergence(preds[k]) for k in MODELS])
    ranks = rankdata(js, axis=0)
    report = summarize(y, js, ids)
    selected = typical(y, js)
    examples = {}
    rows = []
    for i, pair in enumerate(idx):
        labels = " → ".join(CLASSES[a] for a in data[i, :, 0])
        row = dict(pair=int(pair), kept=int(y[i]), human=labels, identity=int(ids[i]))
        case = dict(pair=int(pair), human=labels, reason=selected.get(i))
        for j, k in enumerate(MODELS):
            p = preds[k][2 * i : 2 * i + 2]
            top = " → ".join(CLASSES[a] for a in p.argmax(1))
            row[k + "_js"] = js[i, j]
            case[k] = dict(js=js[i, j], rank=ranks[i, j], labels=top)
            for side, v in zip(("orig", "A"), p, strict=True):
                row.update({f"{k}_{side}_{c}": val for c, val in zip(CLASSES, v, strict=False)})
        rows.append(row)
        if i in selected:
            examples[i] = case
    report.update(
        examples=list(examples.values()),
        replay=replay,
        inputs=LOCK,
        response=RESPONSE,
        checkpoint=BEST,
        log_base="e",
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    out.mkdir(parents=True, exist_ok=False)
    with (out / "pairs.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    gallery(archive, out, examples, data)
    plot(out, y, js, report["models"])
    report["files"] = {p.name: sha256(p) for p in out.iterdir()}
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--response", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists() and not args.out.is_symlink(), "Output already exists")
    require(args.out.resolve().is_relative_to(Path.cwd() / "outputs/reports"), "Unsafe output")
    require(not subprocess.check_output(["git", "status", "--porcelain"]), "Dirty worktree")
    torch.backends.cudnn.allow_tf32 = True
    idx, data, ids, batch, refs = load_pairs(args.archive, args.response)
    preds, replay = predict(batch, refs)
    write_results(args.out, args.archive, idx, data, ids, preds, replay)


if __name__ == "__main__":
    main()
