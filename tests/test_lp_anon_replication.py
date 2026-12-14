import numpy as np
import pytest

from scripts.portrait_val.anon import holdout, recount, replicate
from scripts.portrait_val.motion_metrics import Paired


def test_independent_recount_uses_full_rankings_and_correct_cluster_draws():
    rng = np.random.default_rng(482)
    n, width, depth = 168, 4, 13
    labels = np.arange(n) % 24
    gallery = rng.normal(size=(24, depth))
    features = rng.normal(size=(n, width, depth)).astype("f")
    ref = rng.normal(size=(n, depth)).astype("f")
    pred = rng.random((n, width, 5, 7)).astype("f")

    def norm(z):
        return z.astype(float) / np.linalg.norm(z.astype(float), axis=-1, keepdims=True)

    sim = norm(features) @ norm(gallery).T
    cosine = np.sum(norm(features) * norm(ref)[:, None], axis=-1)
    data = dict(
        paths=np.arange(n).astype(str),
        columns=np.array(replicate.NAMES),
        threshold=holdout.TAU,
        labels=labels,
        weights=rng.uniform(0.5, 2, n),
        features=features,
        original_features=ref,
        original_classes=rng.integers(0, 7, size=(n, 5)),
        original_au=rng.random((n, 20)).astype("f"),
        au=rng.random((n, width, 20)).astype("f"),
        gallery=gallery,
        cosine=cosine,
        top1_hit=sim.argmax(2) == labels[:, None],
        top5_hit=(np.argpartition(-sim, 4, axis=-1)[:, :, :5] == labels[:, None, None]).any(2),
        pred_cls=pred.argmax(-1),
        **{k: pred[:, :, j] for j, k in enumerate(holdout.MODELS)},
    )
    detections = [
        dict(
            attempted=n,
            detected=n - j,
            indices=np.arange(j, n),
            cosine=rng.normal(size=n - j),
            failures=[{}] * j,
        )
        for j in range(width)
    ]
    d = holdout.pack(data, detections)
    results = holdout.summarize(d, replicate.NAMES)
    audit = recount.verify(data, detections, results)
    assert audit["checked"] == 220 and audit["max_abs_error"] < 1e-10
    data["top5_hit"][1, 3] ^= True
    with pytest.raises(AssertionError):
        recount.verify(data, detections, results)
    data["top5_hit"][1, 3] ^= True
    results["metrics"]["tar"]["Dplus-Four"]["ci95"][1] -= 0.01
    with pytest.raises(AssertionError):
        recount.verify(data, detections, results)


def test_vit_disagreement_compares_the_same_rows_and_records_teacher_pull():
    boot = Paired(np.arange(12), np.ones(12))
    y = np.zeros(12, int)
    initial = np.tile([1, 0], 6)
    final = 1 - initial
    predictions = np.stack([initial, final], 1)
    teacher = np.stack([final, initial, final], 1)
    out = replicate.transfer(y, predictions, teacher, boot, ["First0", "First"])
    assert out["agree"] == 6
    assert out["vit"]["First-First0"]["mean"] == 1
    row = out["groups"]["First-First0"]
    assert row["main"]["yes"]["difference"]["mean"] == 1
    assert row["main"]["no"]["difference"]["mean"] == -1
    assert row["toward_teacher"]["mean"] == 1
    with pytest.raises(ValueError):
        replicate.transfer(y, predictions, teacher[:, :2], boot, ["First0", "First"])


def test_per_person_tail_does_not_weight_a_frequent_person_more():
    x = replicate.by_identity(np.array([8, 8, 8, 9, 9, 7]), np.array([0, 0, 0, 1, 0, 1]))
    assert x["mean"] == x["median"] == 0.5
    assert x["identities"] == 3 and x["at_least_half"] == 2
    assert x["none"] == x["min_images"] == 1 and x["max_images"] == 3
