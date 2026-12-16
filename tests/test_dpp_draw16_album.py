import numpy as np
import pytest

from scripts.portrait_val.dpp import draw16_album as book


def test_contact_sheet_matches_actual_shortlist_and_slot(monkeypatch):
    monkeypatch.setattr(book.album, "eye_fill", lambda t: 0.0)
    a, b = [dict(proxy=i, sha256=str(i)) for i in (8, 9)]
    old = dict(full_index=71, input="test", proposals=[a, b])
    chosen = dict(full_index=71, input="test", size=2, choices={"ScoutOld": 1}, ScoutOld=b)
    c = dict(choices={"Draw16": 0}, records=[a, b])
    row = dict(arms={"Draw16": a}, winners={"Draw16": 8}, pools=[c])
    page = book.compare_row(row, old, chosen, "9")
    assert page["winners"] == {"ScoutOld": 9, "Draw16": 8}
    assert [p["choices"] for p in page["pools"]] == [{"ScoutOld": 1}, {"Draw16": 0}]
    with pytest.raises(ValueError, match="output"):
        book.compare_row(row, old, chosen, "8")
    chosen["choices"]["ScoutOld"] = 2
    with pytest.raises(ValueError, match="outside"):
        book.compare_row(row, old, chosen, "9")


def test_gallery_groups_are_after_scoring_and_reproducible():
    n = 384
    original = [{"full_index": book.cases.HISTORICAL.get(i, i)} for i in range(n)]
    classes = np.zeros((n, 1), int)
    predictions = np.zeros((n, 3, 1), int)
    predictions[1:10, 1, :] = 3
    data = dict(
        columns=book.COLUMNS[1:], pred_cls=predictions, original_classes=classes,
        top1_hit=np.zeros((n, 3), bool), cosine=np.zeros((n, 3)),
    )
    groups = book.groups(original, data)
    assert groups == book.groups(original, data)
    assert len(groups["历史七例"]) == 7
    assert set(groups["主表情救回 · 相对 ScoutOld"]) == set(range(1, 10))
    assert "主表情丢失 · 相对 ScoutOld" not in groups
    original[47]["full_index"] = 0
    with pytest.raises(ValueError, match="historical"):
        book.groups(original, data)


def test_group_differences_are_weighted_paired_and_respect_fixed_threshold():
    labels = np.repeat(np.arange(12), 2)
    n = len(labels)
    y = np.zeros((n, 1), int)
    pred = np.zeros((n, 3, 1), int)
    pred[1::2, 0] = 3
    pred[::2, 1] = 3
    cosine = np.zeros((n, 3))
    cosine[1::2, 2] = book.report.TAU
    data = dict(
        labels=labels, original_classes=y, pred_cls=pred, top1_hit=np.zeros((n, 3), bool),
        cosine=cosine, weights=np.tile([1, 3], 12),
    )
    table = list(book.teacher_rows(data, {"high": labels < 8}))
    assert len(table) == 10
    for group, metric, size, arm, value, lo, hi in table:
        assert group == "high" and size == 16
        assert lo == hi == value
        expected = {
            "ecr": [0.25, 0.75, 1, 0.75, 0.25],
            "joint": [0.25, 0.75, 0.25, 0, -0.5],
        }
        order = ["Dplus", "ScoutOld", "Draw16", "Draw16-Dplus", "Draw16-ScoutOld"]
        assert expected[metric][order.index(arm)] == value
