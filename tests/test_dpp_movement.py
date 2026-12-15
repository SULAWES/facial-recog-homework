from types import SimpleNamespace

import numpy as np
import pytest

from scripts.portrait_val.dpp import measure, movement, signals


def examples(ix, names):
    labels = ["eyeBlinkLeft", "eyeLookUpRight", "browLower", "noseSneer", "mouthOpen"]
    n, m = len(ix), len(names)
    return dict(
        full_index=ix, columns=np.array(names), visible=np.ones((n, len(signals.NAMES))),
        fixed=np.zeros((n, m, len(signals.NAMES))), native=np.zeros((n, m, len(signals.NAMES))),
        blend=np.zeros((n, m, len(labels))), blend_labels=np.array(labels),
        contrast=np.zeros((n, m, 2)), tracked=np.ones((n, m), bool), presence=np.ones((n, m)),
    )


def test_native_miss_cannot_remove_a_fixed_measurement():
    base = examples(np.arange(2604)[::-1], measure.REFERENCE)
    extra = examples([50, 2, 3, 0], ["Fast", "Fast_layer"])
    extra["tracked"][0, 0] = False
    extra["tracked"][1, 1] = False
    extra["fixed"][0, 0, :2] = 1
    extra["native"][0, 0, :2] = 1
    extra["native"][1, 0, :2] = 1
    base["visible"][2603 - 3] = 0
    raw = movement.join(base, [extra])
    assert raw["visible"][2].sum() == 0
    results = movement.summarize(raw, np.arange(4), np.ones(4), np.arange(4))
    cells = results["versus_Dplus"]["Fast"]
    assert results["native_common"] == 3 and results["visible_iris"] == 3
    assert cells["fixed.EAR"]["after"]["mean"] == 0.25
    assert cells["native.EAR"]["after"]["mean"] == pytest.approx(1 / 3)
    assert cells["fixed.EAR"]["n"] == 4
    assert results["composite_minus_layer"]["Fast"]["fixed.EAR"]["change"]["mean"] == 0.25
    with pytest.raises(ValueError, match="Duplicate"):
        movement.join(base, [extra, extra])


def test_detect_failure_explicit_and_zero_values_never_treated_as_success():
    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    target = SimpleNamespace(detect=lambda im: SimpleNamespace(face_landmarks=[]))
    mp = SimpleNamespace(Image=lambda **kwargs: kwargs, ImageFormat=SimpleNamespace(SRGB=1))
    pts, blend, detected = measure.scan(mp, target, frame, [])
    assert not detected and pts.shape == (478, 2) and blend.shape == (52,)
    assert not pts.any() and not blend.any()
