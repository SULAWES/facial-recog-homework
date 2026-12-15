from types import SimpleNamespace

import numpy as np
import pytest

from scripts.portrait_val.dpp import report, score
from scripts.portrait_val.evaluate import MODELS, TAU


def panel(ids):
    ix = np.asarray(ids)
    n = len(ix)
    y = ix % 7
    pred = np.stack([y, (y + 2) % 7], axis=1)
    prob = np.eye(7)[pred]
    labels = ix % 7
    data = dict(
        paths=np.array([str(i) for i in ix]), labels=labels, weights=np.full(n, 2.5),
        full_index=ix, threshold=np.array(TAU), models=np.array(MODELS),
        original_au=np.ones((n, 20)), original_features=np.eye(7)[labels], gallery=np.eye(7),
        original_classes=np.tile(y[:, None], (1, 5)), pred_cls=np.tile(pred[:, :, None], (1, 1, 5)),
        au=np.ones((n, 2, 20)), columns=np.array(["Dplus", "Variant"]),
        features=np.eye(7)[pred], png_sha256=pred.astype(str),
        top1_hit=pred == labels[:, None], top5_hit=pred == labels[:, None],
        cosine=(pred == labels[:, None]).astype(float), **{k: prob for k in MODELS},
    )
    det = dict(
        attempted=n, detected=n - 1, indices=list(range(1, n)), cosine=[0.0] * (n - 1),
        failures=[0],
    )
    return data, [det, det]


def test_recount_preserves_all_failures_and_unweights_once():
    full = [SimpleNamespace(path=str(i), label=i % 7) for i in range(2604)]
    idx = np.random.default_rng(12).permutation(2604)
    dev, more = panel(idx[:384]), panel(idx[384:])
    data, det, result = report.merge(dev, more, full)
    assert result["detected"].sum(0).tolist() == [2602, 2602]
    assert det[0]["attempted"] == 2604 and data["weights"].sum() == 2604
    assert dev[0]["weights"].sum() == 960
    np.testing.assert_array_equal(result["paths"], [str(i) for i in range(2604)])
    more[0]["paths"][0] = "0"
    more[0]["paths"][1] = "0"
    with pytest.raises(AssertionError):
        report.merge(dev, more, full)


def test_joint_hard_and_disjoint_class_totals():
    data, det = panel(np.arange(28))
    d = report.verify(data, det)
    hard = report.hard_classes(d, data["columns"])
    assert hard["n"] == 16
    assert hard["changes"]["Variant-Dplus"]["lost"] == 16
    assert hard["estimates"]["Dplus"]["hard_joint"]["mean"] == 0
    assert hard["estimates"]["Variant-Dplus"]["hard_macro"]["mean"] == -1
    data["threshold"] = 0.333
    with pytest.raises(ValueError):
        report.verify(data, det)


def test_missing_row_and_changed_original_rejected():
    data, det = panel(np.arange(14))
    new = {k: data[k][:, 1:] for k in report.OUT}
    old = dict(data, **{k: data[k][:, :1] for k in report.OUT})
    joined = score.assemble(old, new, ["Variant"])
    report.verify(joined, det)
    new["pred_cls"] = new["pred_cls"][:-1]
    with pytest.raises(ValueError):
        score.assemble(old, new, ["Variant"])
    joined["pred_cls"][0] = 4
    with pytest.raises(AssertionError):
        report.verify(joined, det)
