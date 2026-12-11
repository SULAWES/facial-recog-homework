import runpy
from pathlib import Path

import numpy as np


def test_cluster_macro_reweights_each_class_and_exposes_missing_support():
    path = Path(__file__).resolve().parents[1] / "scripts/eval/external/paired_audit.py"
    macro_draws = runpy.run_path(str(path))["macro_draws"]
    orig = np.eye(7)[[0, 0, 1]]
    anon = np.eye(7)[[0, 1, 1]]
    result = macro_draws(orig, anon, np.array([0, 0, 1]), np.array([[1, 1], [2, 0], [0, 2]]))
    np.testing.assert_allclose(result, [0.75, np.nan, np.nan])
