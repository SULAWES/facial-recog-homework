import numpy as np
import pytest

from scripts.portrait_val.dpp import paired_control, rank, report


def mock_panel(names, offset):
    d = {k: np.arange(4) for k in (*report.FIXED, *report.CONSTANTS, "full_index")}
    d["columns"] = np.array(names)
    entries = [0 if k == "Dplus" else offset + j for j, k in enumerate(names)]
    d.update({k: np.tile(entries, (4, 1)) for k in report.OUT})
    return d, [dict(t=i) for i in entries]


def test_control_joins_on_names_preserving_source_and_history():
    left = mock_panel(["Dplus", *rank.REFINED, "Fast", "Scout"], 0)
    right = mock_panel(["Dplus", *rank.STANDARD[::-1]], 10)
    panel, det = paired_control.union(left, right)
    assert panel["columns"][6] == "FixedSame"
    assert panel["cosine"][0, 6] == 15 and det[6]["t"] == 15
    assert len(panel["columns"]) == 11 and "Refined" not in panel["columns"]
    right[0]["top1_hit"][0, 0] = 1
    with pytest.raises(AssertionError):
        paired_control.union(left, right)
    right[0]["top1_hit"][0, 0] = 0
    right[0]["full_index"] = np.arange(4)[::-1]
    with pytest.raises(AssertionError):
        paired_control.union(left, right)
