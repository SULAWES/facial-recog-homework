"""Collect the three sample albums and build a static index using only the standard library."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from string import Template

from . import contract as c

GOALS = (
    ("top1", "Top-1", 10),
    ("tar", "固定 TAR", 18),
    ("scratch", "主 ECR", 60),
    ("scratch_macro", "Macro", 40),
    ("nonneutral", "非中性", 60),
    ("mean_ecr", "五模型均值", 62),
    ("detected", "重检测", 99),
)
COHORTS = ("历史分层", "补集复核", "有效 Val")
PAIRS = (
    (0, "B1", "B", "扩大覆盖"),
    (0, "D", "D0", "固定历史代理，打开残差"),
    (0, "Dplus", "Dfit", "重新选代理"),
    (1, "Dplus", "ZeroRank", "16 选 1 时打开残差"),
    (2, "First", "First0", "固定随机首位，打开残差"),
    (2, "Four", "First", "随机首位到 4 选 1"),
    (2, "Dplus", "Four", "4 选 1 到 16 选 1"),
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        sha = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b""):
            sha.update(block)
    return sha.hexdigest()


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Export mismatch: {path}")


def load_bundle(root):
    """Check downloaded albums, metrics and checkpoint lineage before linking them."""
    reports = []
    for name, key in ((".", "dp_clean"), ("crossed", "cross_clean"), ("remaining", None)):
        folder = root / name
        seal = read(folder / "completion.json")
        album = read(folder / "gallery_manifest/completion.json")
        stamp = album["frozen"][key] if key else album["official"]
        check(folder / "completion.json", stamp)
        if name != ".":
            parent = seal["previous"]["dp_clean"] if key else seal["prior"]
            check(root / "completion.json", parent)
        for file in ("sample.html", "summary.html"):
            check(folder / file, album["sha256"][file])
        for file in ("results.json", "paired.csv"):
            check(folder / file, seal["sha256"][file])
        reports.append(read(folder / "results.json"))
    extra = read(root / "remaining/completion.json")
    check(root / "remaining/census.json", extra["sha256"]["census.json"])
    reports.append(read(root / "remaining/census.json"))
    training = read(root / "training.json")
    check(root / "training_plan.json", training["sha256"]["plan.json"])
    config = read(root / "training_plan.json")["contract"]["config"]
    curves = read(root / "training_curves.json")
    check(root / "training.png", curves["plots"][f"through_{training['last_epoch']:02}.png"])
    plan = read(root / "crossed/plan.json")
    check(root / "crossed/plan.json", read(root / "crossed/frozen.json")["plan.json"])
    check(root / "crossed/frozen.json", read(root / "crossed/completion.json")["frozen"])
    check(root / "training.json", plan["recipe"]["training"])
    if (
        config["pool"] != "train_clean"
        or plan["frozen"] != read(root / "completion.json")["frozen"]
        or plan["recipe"]["best"] != training["sha256"]["best.pt"]
        or training["sha256"]["history.json"] != curves["history"]
        or training["best_epoch"] != curves["best_epoch"]
    ):
        raise ValueError("Unrelated training curve or checkpoint")
    return reports


def endpoint(report, name):
    cells = []
    reached = 0
    for key, _, target in GOALS:
        data = report["metrics"][key]["Dplus"]
        v = data["mean"]
        lo, hi = data["ci95"]
        if not (0 <= lo <= hi <= 1 and 0 <= v <= 1):
            raise ValueError("Invalid proportion")
        ok = v < target / 100 if key in ("top1", "tar") else v >= target / 100
        reached += ok
        style = "pass" if ok else "miss"
        cells.append(
            f'<td class="{style}">{100*v:.2f}<small>{100*lo:.2f} – {100*hi:.2f}</small></td>'
        )
    return (
        f'<tr><th scope="row">{name}<small>{report["n"]:,} 张</small></th>'
        + "".join(cells)
        + f"<td>{reached}/7</td></tr>"
    )


def delta(report, key, left, right):
    scores = report["metrics"][key]
    if f"{left}-{right}" in scores:
        data = scores[f"{left}-{right}"]
        return data["mean"], *data["ci95"]
    data = scores[f"{right}-{left}"]
    lo, hi = data["ci95"]
    return -data["mean"], -hi, -lo


def plot(key, values, limit):
    v, lo, hi = values
    style = ""
    if lo > 0 or hi < 0:
        style = "pass" if (hi < 0) == (key == "tar") else "miss"
    start = 50 + 50 * lo / limit
    width = 50 * (hi - lo) / limit
    point = 50 + 50 * v / limit
    return (
        f'<td class="{style}"><div class="pair"><span>{100*v:+.2f}'
        f'<small>[{100*lo:+.2f}, {100*hi:+.2f}]</small></span>'
        f'<i aria-hidden="true"><b style="left:{start:.4f}%;width:{width:.4f}%"></b>'
        f'<u style="left:{point:.4f}%"></u></i></div></td>'
    )


def render(reports):
    dev, crossed, extra, full = reports
    if (
        [r["n"] for r in reports] != [384, 384, 2220, 2604]
        or len({r["threshold"] for r in reports}) != 1
        or any(dev["metrics"][k]["Dplus"] != crossed["metrics"][k]["Dplus"] for k, _, _ in GOALS)
    ):
        raise ValueError("Mismatched cohorts")
    heads = []
    for key, title, target in GOALS:
        sign = "&lt;" if key in ("top1", "tar") else "≥"
        heads.append(f'<th scope="col">{title}<small>{sign} {target}%</small></th>')
    rows = [endpoint(r, n) for r, n in zip((dev, extra, full), COHORTS, strict=True)]
    keys = ("tar", "scratch", "mean_ecr")
    matrix = [[delta(reports[j], k, a, b) for k in keys] for j, a, b, _ in PAIRS]
    limit = max(0.01, max(abs(x) for row in matrix for cell in row for x in cell) * 1.06)
    changes = []
    for (j, a, b, label), row in zip(PAIRS, matrix, strict=True):
        pair = f"{a} − {b}".replace("Dplus", "D+")
        cells = "".join(plot(k, x, limit) for k, x in zip(keys, row, strict=True))
        group = "补集" if j == 2 else "分层"
        changes.append(
            f'<tr><th scope="row">{label}<small>{group}　{pair}</small></th>{cells}</tr>'
        )
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    return Template(template).substitute(
        heads="".join(heads), rows="".join(rows), changes="".join(changes)
    )


def publish(root):
    page = render(load_bundle(root))
    with (root / "index.html").open("x", encoding="utf-8") as output:
        output.write(page)


def sources():
    """Allowlist for the clean run. No raw rows, model files or full albums."""
    model = c.CKPT / "model_clean"
    files = {
        "training.json": model / "complete.json",
        "training_history.json": model / "history.json",
        "training_plan.json": model / "plan.json",
        "training_probe.json": c.CKPT / "probe_clean/smoke.json",
        "training_curves.json": model / "curves/complete.json",
        "training.png": model / "curves/through_10.png",
        "secondary.json": c.BASE / "dp_clean/secondary/secondary.json",
        "remaining/replication.json": c.BASE / "val_clean/secondary/replication.json",
        "remaining/teacher/complete.json": c.BASE / "val_clean/teacher/complete.json",
        "remaining/four/plan.json": c.BASE / "four_clean/plan.json",
        "remaining/four/frozen.json": c.BASE / "four_clean/frozen.json",
        "remaining/census.json": c.BASE / "val_clean/evaluation/census.json",
    }
    for run in ("bplus_v2", "d_clean", "dp_clean"):
        files[f"boundary/{run}/boundary.json"] = c.BASE / run / "boundary.json"
    for prefix, run, extras in (
        ("", "dp_clean", "diagnostics selection_report supervision latency"),
        ("crossed/", "cross_clean", "plan frozen diagnostics contrasts"),
        ("remaining/", "val_clean", "selection_report boundary census_check"),
    ):
        base = c.BASE / run
        for name in extras.split():
            files[prefix + name + ".json"] = base / (name + ".json")
        for name in ("results.json", "summary.csv", "paired.csv", "completion.json"):
            files[prefix + name] = base / "evaluation" / name
        for name in ("sample.html", "summary.html"):
            files[prefix + name] = base / "gallery" / name
        files[prefix + "gallery_manifest/completion.json"] = base / "gallery/completion.json"
    return files


def collect(key):
    root = c.local(c.BASE / c.name(key))
    root.mkdir(mode=0o700, exist_ok=False)
    files = sources()
    for name, source in files.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with c.local(source).open("rb") as src, target.open("xb") as dest:
            shutil.copyfileobj(src, dest)
        check(target, digest(source))
    publish(root)
    with (root / "SHA256SUMS").open("x", encoding="ascii") as f:
        for name in sorted([*files, "index.html"]):
            print(digest(root / name), name, sep="  ", file=f)
    print("Verified offline export", len(files) + 1, digest(root / "SHA256SUMS"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--local", type=Path, help="Existing local export without index.html")
    dest.add_argument("--collect", type=c.name, help="New export directory under the report root")
    args = parser.parse_args()
    if args.local is not None:
        publish(args.local)
    else:
        collect(args.collect)
