import base64
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.portrait_val.anon import review

SEED = "a0" * 32


def album(root, ids):
    sheet = Image.new("RGB", (1280, 256))
    for j, shade in enumerate((10, 20, 30, 40, 40)):
        sheet.paste((shade, 10, 0), (256 * j, 0, 256 * (j + 1), 256))
    stream = io.BytesIO()
    sheet.save(stream, format="WEBP", lossless=True)
    code = base64.b64encode(stream.getvalue()).decode()
    sample = root / "sample.html"
    sample.write_text(
        "".join(
            f'<script type="application/octet-stream" id="s{i}">{code}</script>' for i in ids
        )
    )
    manifest = root / "completion.json"
    manifest.write_text(
        json.dumps(
            dict(
                n=2220,
                sample={"随机 32 张": review.IDS},
                sha256={"sample.html": review.digest(sample.read_bytes())},
            )
        )
    )
    return sample, manifest


class ReviewTest(unittest.TestCase):
    def test_balanced_allocation_and_spacing(self):
        trials = review.schedule(SEED)["trials"]
        self.assertEqual(len(trials), 64)
        self.assertEqual(trials, review.schedule(SEED)["trials"])
        self.assertNotEqual(trials, review.schedule("ef" * 32)["trials"])
        for i in review.IDS:
            a, b = [j for j, t in enumerate(trials) if t["index"] == i]
            self.assertGreater(b - a, 16)
            self.assertNotEqual(trials[a]["pair"], trials[b]["pair"])
        for k, pair in enumerate(review.PAIRS):
            group = [t for t in trials if t["pair"] == k]
            self.assertEqual(len(group), 32)
            self.assertEqual(sum(t["L"] == pair[0] for t in group), 16)
            self.assertTrue(all({t["L"], t["R"]} == set(pair) for t in group))
        with self.assertRaises(ValueError):
            review.schedule("abc123")

    def test_reveal_preserves_ties_and_locks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve() / "review"
            key = review.prepare(root, SEED)
            with self.assertRaises(FileExistsError):
                review.prepare(root, SEED)
            panels = review.display(root, key, *album(root, review.IDS))
            with Image.open(root / "panels/panel_01.png") as page:
                self.assertEqual(page.size, (768, 1112))
                self.assertEqual(page.getpixel((0, 22)), (10, 10, 0))
                trial = review.schedule(SEED)["trials"][0]
                shade = (10, 20, 30, 40, 40)[review.ORDER.index(trial["L"])]
                self.assertEqual(page.getpixel((256, 22)), (shade, 10, 0))
            with self.assertRaises(ValueError):
                review.record(root, panels, "T" * 63, "U" * 64)
            with self.assertRaises(ValueError):
                review.record(root, panels, "X" * 64, "U" * 64)
            trials = review.schedule(SEED)["trials"]
            exp = "".join("T" if t["pair"] else "L" for t in trials)
            seams = "".join("U" if t["pair"] else "R" for t in trials)
            ballot = review.record(root, panels, exp, seams)
            with self.assertRaises(FileExistsError):
                review.record(root, panels, exp, seams)
            with self.assertRaises(ValueError):
                review.reveal(root, "0" * 64, ballot)
            result = review.reveal(root, key, ballot)["counts"]
            self.assertEqual(result["First-First0"]["expression"]["all"]["First"], 16)
            self.assertEqual(result["First-First0"]["seams"]["identical"]["First0"], 0)
            self.assertEqual(result["Dplus-Four"]["expression"]["all"]["tie"], 32)
            self.assertEqual(result["Dplus-Four"]["seams"]["identical"]["unclear"], 32)
            (root / "panels/panel_01.png").write_bytes(b"different")
            with self.assertRaises(ValueError):
                review.reveal(root, key, ballot)

    def test_reject_wrong_album_or_missing_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for ids in (review.IDS[:-1], review.IDS + review.IDS[:1]):
                with self.assertRaises(ValueError):
                    review.strips(*album(root, ids))
            sample, manifest = album(root, review.IDS)
            sample.write_text("damaged")
            with self.assertRaises(ValueError):
                review.strips(sample, manifest)
