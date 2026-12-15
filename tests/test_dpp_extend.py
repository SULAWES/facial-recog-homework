import pytest

from scripts.portrait_val.dpp.extend import joined


def test_extend_keeps_old_pairs_and_proxy_stream():
    rows = [dict(path=k, proxy=i, label=i % 2) for i, k in enumerate("abcde")]
    old = [rows[0], dict(rows[2], proxy=1)]
    result = joined(old, rows, 1)
    assert result[:2] == old
    assert [r["path"] for r in result] == list("acbde")
    assert [r["proxy"] for r in result] == list(range(5))
    with pytest.raises(ValueError, match="Internal"):
        joined(old, rows[::-1], 1)
    with pytest.raises(ValueError, match="Repeated"):
        joined(old, rows + rows[:1], 1)
    with pytest.raises(ValueError, match="changed"):
        joined([rows[0], dict(old[1], label=1)], rows, 1)
    with pytest.raises(ValueError, match="missing"):
        joined(old, rows[:2], 1)
