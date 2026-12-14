import numpy as np
import torch

from scripts.portrait_val.anon.cache import repair_train, semantic_map


def test_train_repair_keeps_slot_and_uses_projected_donor():
    oval = np.zeros((256, 256), np.uint8)
    oval[40:210, 30:230] = 255
    sample = dict(
        src=np.zeros((256, 256, 3), np.uint8), inner=oval, five=np.array([[70, 90], [150, 90]])
    )
    raw = torch.full((1, 3, 512, 512), 0.25)
    labels = np.zeros((2, 256, 256), np.int64)
    labels[0, oval > 0] = 1
    expected = labels.copy()
    expected[1] = expected[0]

    def parse(x, y):
        assert np.all(x == 0) and np.all(y == 64)
        return expected.copy()

    matrix, audit = repair_train(sample, labels, raw, parse)
    assert audit == ["semantic_map"]
    np.testing.assert_array_equal(labels, expected)
    np.testing.assert_allclose(matrix, semantic_map(oval > 0))
    assert repair_train(sample, labels, raw, None) == (None, [])
    sample["five"] = np.array([[129, 105], [133, 106]])
    assert repair_train(sample, labels, raw, parse)[1] == ["semantic_map"]


def test_empty_both_train_uses_fixed_oval():
    oval = np.zeros((256, 256), np.uint8)
    oval[20:210, 40:222] = 255
    sample = dict(src=np.zeros((256, 256, 3), np.uint8), inner=oval, five=np.zeros((5, 2)))
    labels = np.zeros((2, 256, 256), np.int64)
    raw = torch.zeros((1, 3, 512, 512))
    _, audit = repair_train(sample, labels, raw, lambda *_: np.zeros_like(labels))
    assert audit == ["source_oval", "semantic_map", "donor_support"]
    np.testing.assert_array_equal(labels[0], labels[1])
    np.testing.assert_array_equal(labels[0] > 0, oval > 0)
