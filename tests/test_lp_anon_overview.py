import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.portrait_val.anon import overview


def report(j):
    metrics = {}
    for key, _, goal in overview.GOALS:
        v = goal / 100
        entries = {"Dplus": {"mean": v, "ci95": [v - 0.01, v + 0.01]}}
        for k, a, b, _ in overview.PAIRS:
            if j == k:
                entries[f"{b}-{a}"] = {"mean": 0.02, "ci95": [-0.04, 0.05]}
        metrics[key] = entries
    return dict(n=[384, 384, 2220, 2604][j], threshold=0.37, metrics=metrics)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def export(root):
    cfg = put(root / "training_plan.json", dict(contract=dict(config=dict(pool="train_clean"))))
    sha = {"plan.json": cfg, "best.pt": "ckpt", "history.json": "history"}
    train = put(root / "training.json", dict(sha256=sha, last_epoch=10, best_epoch=9))
    plots = {"through_10.png": put(root / "training.png", "curve")}
    put(root / "training_curves.json", dict(plots=plots, history="history", best_epoch=9))
    recipe = dict(best="ckpt", training=train)
    plan = put(root / "crossed/plan.json", dict(recipe=recipe, frozen="dev"))
    stamp = put(root / "crossed/frozen.json", {"plan.json": plan})
    parent = ""
    for i, folder in enumerate((root, root / "crossed", root / "remaining")):
        files = {"results.json": put(folder / "results.json", report(i))}
        files["paired.csv"] = put(folder / "paired.csv", "paired")
        if i == 2:
            files["census.json"] = put(folder / "census.json", report(3))
        seal = dict(sha256=files, frozen="dev" if not i else stamp)
        if i:
            seal.update(prior=parent, previous=dict(dp_clean=parent))
        digest = put(folder / "completion.json", seal)
        if not i:
            parent = digest
        gallery = {f: put(folder / f, "sample") for f in ("sample.html", "summary.html")}
        frozen = dict(dp_clean=parent, cross_clean=digest)
        meta = dict(sha256=gallery, frozen=frozen, official=digest)
        put(folder / "gallery_manifest/completion.json", meta)


class OverviewTest(unittest.TestCase):
    def test_exact_thresholds_and_reverse_signs(self):
        data = report(1)
        self.assertIn("5/7", overview.endpoint(data, "A"))
        self.assertEqual(
            overview.delta(data, "tar", "Dplus", "ZeroRank"), (-0.02, -0.05, 0.04)
        )
        self.assertEqual(
            overview.delta(data, "tar", "ZeroRank", "Dplus"), (0.02, -0.04, 0.05)
        )
        self.assertIn('class="pass"', overview.plot("tar", (-0.02, -0.04, -0.01), 0.1))
        self.assertIn('class="miss"', overview.plot("scratch", (-0.02, -0.04, -0.01), 0.1))

    def test_wrong_cohort_or_changed_dplus(self):
        reports = [report(i) for i in range(4)]
        reports[1]["metrics"]["scratch"]["Dplus"]["mean"] = 0.61
        with self.assertRaises(ValueError):
            overview.render(reports)
        reports[1] = report(1)
        reports[2]["n"] -= 1
        with self.assertRaises(ValueError):
            overview.render(reports)

    def test_export_links_and_immutability(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            export(root)
            overview.publish(root)
            page = (root / "index.html").read_text(encoding="utf-8")
            self.assertEqual(page.count("/7</td>"), 3)
            self.assertEqual(page.count('aria-hidden="true"'), 21)
            self.assertIn("D+ − ZeroRank", page)
            self.assertNotIn("<script", page)
            for prefix in ("", "crossed/", "remaining/"):
                for file in ("sample.html", "summary.html", "paired.csv"):
                    self.assertIn(f'href="{prefix}{file}"', page)
            with self.assertRaises(FileExistsError):
                overview.publish(root)
            put(root / "remaining/sample.html", "modified")
            with self.assertRaises(ValueError):
                overview.load_bundle(root)

    def test_collect_only_the_publication_files(self):
        with tempfile.TemporaryDirectory(dir=".") as path:
            base = Path(path).resolve().relative_to(Path.cwd())
            with (
                patch.object(overview.c, "BASE", base / "report"),
                patch.object(overview.c, "CKPT", base / "models"),
            ):
                export(base / "demo")
                files = overview.sources()
                self.assertEqual(len(files), 47)
                for name, source in files.items():
                    self.assertIn(source.suffix, (".csv", ".json", ".png", ".html"))
                    self.assertNotIn("predictions", name)
                    if source.suffix == ".html":
                        self.assertIn(source.name, ("sample.html", "summary.html"))
                    source.parent.mkdir(parents=True, exist_ok=True)
                    file = base / "demo" / name
                    source.write_bytes(file.read_bytes() if file.is_file() else b"{}")
                put(base / "models/model_clean/best.pt", "do not export")
                overview.collect("export_1")
                root = base / "report/export_1"
                lines = (root / "SHA256SUMS").read_text().splitlines()
                self.assertEqual(len(lines), 48)
                self.assertFalse(list(root.rglob("*.pt")))
                for line in lines:
                    sha, name = line.split("  ")
                    overview.check(root / name, sha)
                with self.assertRaises(FileExistsError):
                    overview.collect("export_1")
                with self.assertRaises(ValueError):
                    overview.collect("../other")
