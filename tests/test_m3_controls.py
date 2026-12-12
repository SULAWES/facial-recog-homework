"""No network, private images, or GPU required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_m3_audit import seal_fixture

from scripts.eval.m3_reliability import m3_controls as controls
from scripts.eval.m3_reliability import m3_review as review


class ControlTests(unittest.TestCase):
    def test_perturbations(self):
        a = np.zeros((256, 256, 3), np.uint8)
        a[40, 40] = [200, 255, 0]
        old = a.copy()
        for name in controls.VARIANTS:
            b = controls.change(a, name)
            self.assertEqual((b.shape, b.dtype), (a.shape, a.dtype))
            np.testing.assert_array_equal(b, controls.change(a, name))
        np.testing.assert_array_equal(a, old)
        np.testing.assert_array_equal(controls.change(a, "identity"), a)
        np.testing.assert_array_equal(controls.change(a, "translate_right2")[40, 42], a[40, 40])
        np.testing.assert_array_equal(controls.change(a, "brightness_plus5")[40, 40], [210, 255, 0])

    def test_paired_stability(self):
        y = np.eye(7)[[0, 0, 1, 1]]
        t = np.eye(7)[[1, 0, 1, 1]]
        rows = controls.summarize(
            y, y, t, y, np.array([2, 1, 1, 1]), np.array([0, 0, 1, 1]), "test"
        )
        a = {r["metric"]: r for r in rows if r["original_stratum"] == "all"}
        self.assertAlmostEqual(a["original_flip"]["value"], 0.4)
        self.assertAlmostEqual(a["A_minus_original_flip"]["value"], -0.4)
        self.assertAlmostEqual(a["delta_ecr"]["value"], -0.4)
        self.assertTrue(
            all(
                r["value"] is None and r["valid_draws"] == 0
                for r in rows
                if r["original_stratum"] == "fear"
            )
        )

    def test_macro_groups_stay_fixed(self):
        y = np.eye(7)[[0, 0, 1, 2, 3, 4, 5, 6]]
        t = y.copy()
        t[0] = y[2]
        row = controls.fixed_macro(y, y, t, y, np.ones(8), np.arange(8), "test")
        self.assertAlmostEqual(row["delta"], -0.5 / 7)
        self.assertGreater(row["valid_draws"], 0)
        self.assertLess(row["valid_draws"], 5000)

    def test_stable_partition(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            seal_fixture(self, root)
            _, p, q, swap, _ = controls.snapshot(root)
            y = p[:, 0].argmax(1)
            rows = controls.stable_groups(y != 2, y, q, swap)
            self.assertEqual(rows[0]["n"] + rows[8]["n"], 384)
            self.assertEqual(rows[0]["kept_n"] + rows[8]["kept_n"], 195)
            self.assertIsNone(rows[3]["kept_rate"])
            self.assertAlmostEqual(rows[0]["weight_share"] + rows[8]["weight_share"], 1)

    def test_blind_and_consensus(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            seal_fixture(self, root)
            x = np.zeros((32, 32, 3), dtype=np.uint8)
            out = root / "review"
            with patch.object(review, "images", return_value=(x, 255 - x, (0, 0, 32, 32))):
                review.build(root, out)
            key = controls.read(out / "private_key.json")
            page = (out / "review.html").read_text(encoding="utf-8")
            self.assertNotIn("private_key", page)
            self.assertNotIn("__IMAGES__", page)
            self.assertNotIn("scratch", page)
            self.assertEqual(len(key["rows"]), 140)
            positions = {}
            for j, row in enumerate(key["rows"]):
                positions.setdefault(row["pair"], []).append(j)
            self.assertEqual(len(positions), 70)
            self.assertTrue(all(b - a >= 35 for a, b in positions.values()))
            responses = [
                dict(
                    rater="r" + str(j),
                    survey=key["survey"],
                    answers=[row["pred"][0] for row in key["rows"]],
                )
                for j in range(3)
            ]
            result = review.summarize(key, responses)
            self.assertEqual(result["sides"]["original"]["model_agreement"]["scratch"], 1)
            self.assertEqual(result["pairs"]["all"]["human_same_M3_changed"], 0)
            self.assertEqual(result["pairs"]["all"]["human_changed_M3_same"], 0)
            for r in responses:
                r["answers"] = [7] * 140
            result = review.summarize(key, responses)
            self.assertEqual(result["pairs"]["all"]["no_pair_consensus"], 70)
            self.assertIsNone(result["sides"]["A"]["model_agreement"]["scratch"])
            with self.assertRaises(ValueError):
                review.summarize(key, responses[:2])
            responses[2]["rater"] = "r1"
            with self.assertRaises(ValueError):
                review.summarize(key, responses)
            (root / "portrait_val384_swap224" / "selection.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                controls.snapshot(root)


if __name__ == "__main__":
    unittest.main()
