import numpy as np

from facial_recog.evaluation.classification import classification_report, verification_scores


def test_classification_report_and_verification_pairs() -> None:
    report = classification_report(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0, 1, 1, 1]),
        num_classes=2,
    )
    assert report["accuracy"] == 0.75
    assert report["macro_accuracy"] == 0.75
    assert report["confusion_matrix"] == [[1, 1], [0, 2]]

    features = np.asarray([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    positive, negative = verification_scores(
        features, np.asarray([0, 0, 1, 1]), max_negative_pairs=20
    )
    assert len(positive) == 2
    assert len(negative) == 20
    assert positive.mean() > negative.mean()
