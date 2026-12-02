from collections import Counter

from facial_recog.datasets.manifest import ImageRecord
from facial_recog.datasets.torch_datasets import _balanced_prefix


def test_smoke_limit_is_class_balanced() -> None:
    records = [
        ImageRecord(path=f"{label}/{index}.png", split="train", label=label, class_name=str(label))
        for label in range(4)
        for index in range(5)
    ]
    selected = _balanced_prefix(records, 10)
    counts = Counter(record.label for record in selected)
    assert len(selected) == 10
    assert set(counts) == {0, 1, 2, 3}
    assert max(counts.values()) - min(counts.values()) <= 1
