"""Synthetic archives only. Run python -B -m unittest -v test_m3_audit.py."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.eval.m3_reliability import m3_audit as audit


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(root):
    """An invented ledger with the same marginal replay checks, no user data."""
    counts = [
        [7, 6, 23, 0],
        [20, 0, 0, 0],
        [4, 13, 0, 0],
        [9, 1, 7, 95],
        [4, 28, 30, 53],
        [10, 14, 36, 0],
        [3, 21, 0, 0],
    ]
    first = [
        [3, 2, 5, 0],
        [4, 0, 0, 0],
        [0, 0, 0, 0],
        [6, 1, 0, 72],
        [1, 2, 25, 25],
        [3, 4, 16, 0],
        [1, 1, 0, 0],
    ]
    picked = [
        [2, 1, 5, 0],
        [4, 0, 0, 0],
        [0, 1, 0, 0],
        [7, 1, 0, 76],
        [0, 14, 24, 36],
        [3, 4, 10, 0],
        [0, 7, 0, 0],
    ]
    rows = [
        (i, j, k < first[i][j], k < picked[i][j])
        for i in range(7)
        for j in range(4)
        for k in range(counts[i][j])
    ]
    y, strata, l0, kept = np.array(rows).T
    matched = np.zeros((384, 8), bool)
    matched[:, 0], matched[:, 1] = l0, kept
    missed = np.where(~matched.any(1))[0]
    matched[missed[104:], 2] = True
    passed = np.ones_like(matched)
    passed[missed[104:111], 2] = False
    classified = np.where(matched, y[:, None], (y[:, None] + 1) % 7)
    labels = np.arange(2604) % 105
    labels[:384] %= 102
    paths = np.array([f"val{i}.png" for i in range(2604)])
    base = np.arange(2604) % 7
    base[:384] = y
    ext = root / "m3_external_v2"
    ext.mkdir()
    audit.write(ext / "assets.json", dict(classes=audit.CLASSES))
    lock = sha(ext / "assets.json")
    truth = np.arange(7178) % 7
    fer = dict(labels=truth, paths=[f"test{i}.png" for i in range(7178)], lock=lock)
    pins = dict(labels=labels, paths=paths, lock=lock)
    swap = dict(
        paths=paths[:384],
        cosine=np.zeros((384, 8)),
        threshold=0.38,
        png_sha256=np.tile(np.array(list("abcdefgh")), (384, 1)),
        proxy=np.tile(np.arange(8) % 4, (384, 1)),
        labels=labels[:384],
        models=audit.MODELS,
        strata=strata,
        columns="L0 L1 L2 L3 S0 S1 S2 S3".split(),
        original_classes=np.tile(y[:, None], (1, 5)),
        pred_cls=np.repeat(classified[:, :, None], 5, axis=2),
        passed=passed,
        valid=np.ones_like(passed),
        has_png=np.ones_like(passed),
        top1_hit=np.zeros_like(passed),
        weights=(audit.SIZES / audit.QUOTAS)[strata],
    )
    for name, pool in audit.POOLS.items():
        swap[name] = np.full(384, 1 if name == "A" else pool[0])
    for j, n in enumerate((0, 2, 3, 1)):
        swap["top1_hit"][np.flatnonzero(strata == j)[:n], 1] = True
    for m in audit.MODELS:
        fer[m + "_fer"] = np.eye(7)[truth]
        pins[m + "_fer"] = np.eye(7)[base]
        swap[m] = np.eye(7)[classified]
    pins["boxes"] = np.tile([0, 0, 32, 32], (2604, 1))
    folder = root / "portrait_val384_swap224"
    folder.mkdir()
    ledger = []
    for i in range(384):
        candidates = [
            dict(
                slot=j % 4,
                proxy=j % 4,
                valid=True,
                passed=bool(passed[i, j]),
                sha256=str(swap["png_sha256"][i, j]),
            )
            for j in range(8)
        ]
        choices = {}
        for arm, pool in audit.POOLS.items():
            j = int(swap[arm][i])
            choices[arm] = dict(slot=pool.index(j), column=j, sha256=candidates[j]["sha256"])
        ledger.append(
            dict(
                box=pins["boxes"][i].tolist(),
                full_index=i,
                input=str(paths[i]),
                candidates=candidates,
                choices=choices,
            )
        )
    audit.write(folder / "selection.json", dict(split="val", items=ledger))
    audit.write(folder / "frozen.json", {"selection.json": sha(folder / "selection.json")})
    seals = {}
    for folder, key, items in [
        (
            "m3_external_v2",
            "product_sha256",
            {"predictions/pins_val.npz": pins, "predictions/fer_test.npz": fer},
        ),
        ("portrait_val384_swap224/evaluation", "sha256", {"predictions.npz": swap}),
    ]:
        hashes = {}
        for fname, payload in items.items():
            p = root / folder / fname
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(p, **payload)
            hashes[fname] = hashlib.sha256(p.read_bytes()).hexdigest()
        path = root / folder / "completion.json"
        audit.write(
            path,
            {
                key: hashes,
                "lock": lock,
                "evaluators": audit.MODELS,
                "status": "completed",
                "frozen": sha(root / "portrait_val384_swap224/frozen.json"),
            },
        )
        seals[folder] = sha(path)
    return seals


def seal_fixture(test, root):
    seals = patch.object(audit, "SEALS", fixture(root))
    seals.start()
    test.addCleanup(seals.stop)


class Audit(unittest.TestCase):
    def test_end_to_end_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            seal_fixture(self, root)
            out = root / "audit"
            # Synthetic FER has perfect accuracy and no historical phase-one report.
            with patch.object(audit, "reconcile"):
                metrics = audit.run(root, out)
            self.assertEqual(metrics["partition"]["kept_n"], 195)
            self.assertEqual(metrics["partition"]["eligible_n"], 273)
            self.assertAlmostEqual(metrics["partition"]["kept_share"], 0.5712, places=4)
            self.assertAlmostEqual(metrics["arms"]["A"]["macro"], 0.3585, places=4)
            self.assertEqual(len(list(out.glob("*.csv"))), 10)
            self.assertEqual(json.loads((out / "summary.json").read_text())["n_pins"], 2604)
            with self.assertRaises(FileExistsError):
                audit.run(root, out)
            path = root / "m3_external_v2/predictions/fer_test.npz"
            path.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                audit.run(root, root / "other")
            self.assertFalse((root / "other").exists())

    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(FileNotFoundError):
                audit.run(root, root / "out")
            seal_fixture(self, root)
            fer, pins, swap, _ = audit.load_data(root)
            for field in ["paths", "labels", "models", "weights", "original_classes", "A"]:
                with self.subTest(field=field):
                    altered = swap[field].copy()
                    if field in ("paths", "models"):
                        altered = altered[::-1]
                    else:
                        altered[0] = 99
                    with self.assertRaises(ValueError):
                        audit.validate(fer, pins, {**swap, field: altered})

    def test_signed_manifest_and_frozen_choices(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            seal_fixture(self, root)
            fer, pins, swap, _ = audit.load_data(root)
            _, _, _, rows = audit.validate(fer, pins, swap)
            folder = root / "portrait_val384_swap224"
            for key, value in (("Mix4", 1), ("S4", 5), ("png_sha256", "z"), ("passed", False)):
                altered = swap[key].copy()
                altered[0] = value
                with self.assertRaisesRegex(ValueError, "choice|Candidate"):
                    audit.ledger(folder, pins, {**swap, key: altered}, rows)
            (folder / "evaluation/completion.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                audit.load_data(root)

    def test_paired_comparison_and_empty_intersection(self):
        source = np.tile(np.arange(7)[:, None], (1, 5))
        source[:, 1] = 0
        p = np.eye(7)[source]
        q = p.copy()
        q[0, 2] = np.eye(7)[1]
        swap = dict(labels=np.arange(7), weights=np.ones(7), A=np.zeros(7, int))
        rows = audit.compare_models(p, q[:, None], swap)
        self.assertIsNone(rows[7]["value"])
        self.assertEqual(rows[7]["valid_draws"], 0)
        self.assertAlmostEqual(rows[10]["value"], -1 / 7)
        self.assertLess(rows[11]["valid_draws"], 5000)
        p[:, 3] = np.ones(7) / 7
        table = audit.confident(p, np.arange(7), q[:, None], swap)
        self.assertTrue(
            all(t["n"] == 0 and t["ecr"] is None for t in table if t["group"] == "common")
        )

    def test_independent_control_and_clustered(self):
        y = np.array([0, 1, 0, 1])
        z = np.array([0, 0, 0, 0])
        w = np.array([4.0, 2.0, 1.0, 3.0])
        self.assertEqual(audit.expected_agreement(y, z, w)["kappa"], 0)
        self.assertIsNone(audit.expected_agreement(z, z, w)["kappa"])
        data = audit.clustered_rates({"ecr": y == z}, audit.group_labels(y), w, z)
        self.assertEqual(data[0]["valid_draws"], 5000)
        self.assertEqual(data[0]["low"], 0.5)
        self.assertEqual(data[-1]["valid_draws"], 0)

    def test_gap_decomposition_and_missing_class(self):
        src = np.tile(np.arange(7)[:, None], (1, 5))
        src[:, 1] = 0
        dst = src.copy()
        dst[6, 0] = 0
        swap = {"weights": np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5]), "A": np.zeros(7, int)}
        rows = audit.gap_by_class(np.eye(7)[src], np.eye(7)[dst][:, None], swap)
        self.assertAlmostEqual(sum(x["contribution"] for x in rows[:7]), 6 / 6.5 - 6 / 7)
        self.assertGreater(rows[6]["contribution"], 0)
        self.assertIsNone(rows[7]["gap"])
        self.assertIsNone(rows[8]["class_ecr"])
        self.assertEqual(rows[14]["gap"], 0)

    def test_calibration_and_empty_groups(self):
        y = np.arange(7)
        probabilities = np.eye(7)
        probabilities[3] = [0.6, 0, 0, 0.4, 0, 0, 0]
        p = np.repeat(probabilities[:, None, :], 5, axis=1)
        stats, classes, bins = audit.fer_report(p, y)
        self.assertAlmostEqual(stats["scratch"]["ece10"], 0.6 / 7)
        self.assertEqual(stats["scratch"]["confusion"][3][0], 1)
        self.assertIsNone(classes[3]["precision"])
        self.assertIsNone(bins[0]["accuracy"])
        self.assertEqual(bins[9]["n"], 6)
        self.assertEqual(bins[10]["accuracy"], 1)
        self.assertEqual(bins[11]["n"], 6)

    def test_self_excluded_and_boundaries(self):
        p = np.eye(7)[[0, 0, 1, 0, 2]][None]
        _, _, votes = audit.original_groups(p)
        self.assertEqual(votes.tolist(), [[2, 2, 0, 2, 0]])
        slices = list(
            audit.slice_masks(np.zeros(3), np.array([0.099, 0.1, 0.3]), np.array([1, 2, 3]))
        )
        self.assertEqual(sum(mask.sum() for g, mask in slices if "all" not in g.values()), 3)
        self.assertTrue(
            any(
                g["margin"] == "10to30"
                and g["agree"] == "2"
                and mask.tolist() == [False, True, False]
                for g, mask in slices
            )
        )


if __name__ == "__main__":
    unittest.main()
