import base64
import io

import numpy as np
import pytest
from PIL import Image

from scripts.portrait_val.gallery_guided384 import album, strip
from scripts.portrait_val.score_guided384 import COLS, comparisons


def test_same_draw_differences_and_six_transition_tables():
    y = np.array([0, 1, 2, 3])
    classes = np.column_stack([y, y, y[::-1], [0, 1, 3, 2]])
    values = np.array([0.4, 0.2, 0.5, 0.9])
    stats = {key: dict(test=values + j * 0.01) for j, key in enumerate(COLS)}
    metrics, counts = comparisons(stats, y, classes)
    for i, k in enumerate(COLS[:-1]):
        np.testing.assert_allclose(metrics["test"]["C1-" + k]["ci95"], (3 - i) * 0.01)
    assert len(counts) == 6
    assert counts["C1-C0"]["all"]["rescued"] == 2
    assert counts["C1-A"]["all"]["lost"] == 2
    assert counts["C1-B"]["all"]["net"] == -2
    with pytest.raises(ValueError):
        comparisons(stats, y, classes[:, 1:])


def test_embedded_png_order_and_no_external_fetch(tmp_path):
    images = [Image.new("RGB", (256, 256), (n, 10, 20)) for n in range(6)]
    data = strip(images)
    with Image.open(io.BytesIO(data)) as im:
        assert im.size == (1536, 256)
        assert [im.getpixel((i * 256, 100))[0] for i in range(6)] == list(range(6))
    dest = tmp_path / "sample.html"
    album(dest, {7: data}, {"group": [7]}, [], {})
    html = dest.read_text()
    assert html.count(base64.b64encode(data).decode()) == 1
    assert 'id="s7"' in html and 'src="http' not in html
    assert "/*INDEX*/" not in html and "<!--IMAGES-->" not in html
    with pytest.raises(ValueError):
        strip(images[:5])
