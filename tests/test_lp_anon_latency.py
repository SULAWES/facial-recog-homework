import numpy as np
import pytest

from scripts.portrait_val.anon import latency


def test_budget_and_tie_policy():
    assert latency.minimum([0.4]) == 0
    assert latency.minimum([0.1, -0.2, -0.2, 1.0]) == 1
    assert latency.minimum(np.arange(16, 0, -1)) == 15
    for values in ([0, 1, 2], [0, 1, 2, np.nan]):
        with pytest.raises(ValueError):
            latency.minimum(values)


def test_pixel_parity_and_slot_parity_are_separate():
    before = np.zeros((4, 5, 5, 3), np.uint8)
    after = before.copy()
    after[0, 1, 1, 0] = 255
    a = latency.compare(after, 0, before, 0)
    assert a["same_candidates"] == 3 and a["same_slot"] and not a["same_result"]
    assert a["mean_abs"] == pytest.approx(255 / after.size)
    b = latency.compare(after, 1, before, 2)
    assert not b["same_slot"] and b["same_result"]
    with pytest.raises(ValueError):
        latency.compare(after, 4, before, 0)
    stats = latency.summarize(
        [dict(**a, ms=80, peak_bytes=1048576), dict(**b, ms=100, peak_bytes=0)]
    )
    assert stats["n"] == 2 and stats["same_slot"] == stats["same_result"] == 1
    assert stats["mean_ms"] == stats["median_ms"] == 90 and stats["peak_mib"] == 1
