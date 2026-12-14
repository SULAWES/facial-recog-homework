"""Read atomic history files and save immutable per-epoch learning curves."""

import argparse
import math

from . import contract as c

if __name__ == "__main__":
    c.protect(training=True)

from ..protocol import digest, read, write

PANELS = (
    ("total", "Total objective", 1),
    ("vit", "ViT agreement (%)", 100),
    ("au_mae", "LibreFace MAE", 1),
    ("cosine", "Auxiliary CASIA cosine", 1),
)


def selected(history):
    if [record["epoch"] for record in history] != list(range(len(history))) or len(history) < 2:
        raise ValueError("Missing internal baseline or epoch")
    for record in history:
        for split in ("train", "internal") if record["epoch"] else ("internal",):
            if not all(math.isfinite(record[split][k]) for k, _, _ in PANELS):
                raise ValueError("Nonfinite training metric")
    return min(history[1:], key=lambda r: r["internal"]["total"])["epoch"]


def plot(history, dest):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    epoch = len(history) - 1
    best = selected(history)
    ink = "#172c3f"
    teal = "#007c73"
    gold = "#995402"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.titlecolor": ink,
            "xtick.color": "#4a6271",
            "ytick.color": "#4a6271",
            "text.color": ink,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), dpi=135)
    fig.subplots_adjust(top=0.81, bottom=0.11, left=0.086, right=0.968, hspace=0.48, wspace=0.24)
    fig.text(0.045, 0.925, "LivePortrait-Anon    /    Expression residual", size=20, weight="bold")
    fig.text(
        0.045,
        0.87,
        f"CelebA-HQ Train   ·   epoch 0 = D0   ·   best internal loss at epoch {best}",
        size=11,
        color="#475d6d",
    )
    for ax, (k, title, mult) in zip(axes.flat, PANELS, strict=True):
        ax.set_title(title, loc="left", pad=11, fontsize=12)
        ax.grid(axis="y", color="#dce5ea", linestyle=":", linewidth=1)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ticks = list(range(epoch + 1))
        ax.set_xticks(ticks)
        ax.set_xlim(-0.15, epoch + 0.15)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.axvline(best, linewidth=1, color="#8799a3", linestyle=(0, (3, 3)))
        for split, label, color, start in (
            ("train", "Train", gold, 1),
            ("internal", "Internal validation", teal, 0),
        ):
            y = [r[split][k] * mult for r in history[start:]]
            ax.plot(
                ticks[start:], y, linewidth=1.8, markersize=5, marker="o", color=color, label=label
            )
        ax.scatter(
            [best],
            [history[best]["internal"][k] * mult],
            s=65,
            color=teal,
            edgecolors="white",
            zorder=4,
        )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=2,
        bbox_to_anchor=(0.975, 0.957),
        loc="upper right",
        frameon=False,
    )
    fig.text(
        0.045,
        0.025,
        "Epoch   /   Train shows epoch averages. Validation uses the end-of-epoch model.",
        fontsize=10,
        color="#4e6676",
    )
    with dest.open("xb") as f:
        fig.savefig(f, format="png")
    plt.close(fig)


def main(exp):
    root = c.local(c.CKPT / exp)
    history = read(root / "history.json")
    best = selected(history)
    folder = c.local(root / "curves")
    folder.mkdir(exist_ok=True)
    for epoch in range(1, len(history)):
        path = folder / f"through_{epoch:02}.png"
        if not path.exists():
            plot(history[: epoch + 1], path)
    if (root / "complete.json").exists():
        seal = read(root / "complete.json")
        if (
            seal["best_epoch"] != best
            or digest(root / "history.json") != seal["sha256"]["history.json"]
        ):
            raise ValueError("Unverified history")
        record = dict(
            best_epoch=best,
            history=seal["sha256"]["history.json"],
            code=digest(__file__),
            plots={p.name: digest(p) for p in sorted(folder.glob("through_*.png"))},
        )
        manifest = folder / "complete.json"
        if manifest.is_file():
            if read(manifest) != record:
                raise ValueError("Curves changed")
        else:
            write(manifest, record)
    print("Through epoch", len(history) - 1, "minimum at", best, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", type=c.name)
    main(ap.parse_args().exp)
