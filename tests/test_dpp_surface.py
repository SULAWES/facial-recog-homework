import numpy as np
import pytest

from scripts.portrait_val.dpp import signals, surface


def frame(size, edge, fill=0):
    return dict(
        contrast=np.tile(np.array(edge, float), (size, 1)),
        fixed=np.full((size, len(signals.NAMES)), fill, float),
        tracked=np.ones(size, bool),
    )


def test_do_not_confuse_smaller_boundary_steps_with_better_preservation():
    pts = frame(5, (5, 4))
    test = frame(5, (1, 6), 0.25)
    test["tracked"][0] = False
    data = dict(Original=pts, Dplus=frame(5, (7, 5)), A=test, A_layer=frame(5, (12, 2), 1))
    result = surface.compare(data, np.array([0, 0, 1, 2, 3]))
    lookup = {(k, name): np.array(r) for k, name, n, *r in result}
    assert len(lookup) == 3 * 4 + 5
    np.testing.assert_allclose(lookup["A", "luma"], [7, 1, -6, -6, -6])
    np.testing.assert_allclose(lookup["A", "abs_luma"], [2, 4, 2, 2, 2])
    np.testing.assert_allclose(lookup["A", "abs_chroma"], [1, 2, 1, 1, 1])
    np.testing.assert_allclose(lookup["A", "tracked"][:3], [1, 0.8, -0.2])
    for field in surface.REGIONS:
        np.testing.assert_allclose(lookup["A", field], [1, 0.25, -0.75, -0.75, -0.75])
    assert ("A_layer", "luma") not in lookup
    del data["A_layer"]
    with pytest.raises(KeyError):
        surface.compare(data, np.array([0, 0, 1, 2, 3]))


def test_first_measurement_preserved_and_duplicate_boundary_verified():
    merged = {}
    table = dict(columns=np.array(["A"]), **{
        k: v[:, None] for k, v in frame(3, (0.5, 0.4)).items()
    })
    surface.insert(merged, table)
    surface.insert(merged, dict(table, fixed=table["fixed"] + 0.1))
    assert np.max(merged["A"]["fixed"]) == 0
    with pytest.raises(AssertionError):
        surface.insert(merged, dict(table, contrast=table["contrast"] + 1))


def test_conditioning_on_selected_slot_requires_sealed_hash(monkeypatch):
    row = dict(input="a", full_index=7, mask={"sha256": "m"})
    record = dict(row, choices={"Union": 1}, proposals=[
        dict(sha256="f", layer={"sha256": "wrong"}),
        dict(sha256="y", layer={"sha256": "image"}),
    ])
    data = dict(paths=np.array(["a"]), columns=np.array(["Dplus", "Union"]),
                png_sha256=np.array([["d", "y"]]))
    monkeypatch.setattr(surface.report, "verified", lambda k: (data, None))
    monkeypatch.setattr(surface.four, "rows", lambda k: [record])
    monkeypatch.setattr(surface, "read", lambda path: dict(runs={"fake": "hash"}))
    with pytest.raises(ValueError, match="Wrong projection"):
        record["choices"]["Union"] = 0
        surface.gather(["dev", "more"], [{}], [row])
    record["choices"]["Union"] = -1
    with pytest.raises(ValueError, match="Invalid proposal"):
        surface.gather(["dev", "more"], [{}], [row])
    record["choices"]["Union"] = 1
    with pytest.raises(ValueError, match="differs across"):
        surface.gather(["dev", "more"], [{"Union_layer": {"sha256": "other"}}], [row])


def test_followup_renames_only_the_five_matched_arms_and_their_layers():
    names = ("Same", "Legacy", "Balanced", "Expression", "Private", "Draw16")
    table = dict(Original=frame(4, (2, 1)), Dplus=frame(4, (4, 2)))
    for key in names:
        table[key] = frame(4, (3, 1))
        table[key + "_layer"] = frame(4, (2, 2), 0.5)
    renamed = surface.labeled(table, True)
    assert len(renamed) == len(table)
    for key, values in table.items():
        expected = key if key in ("Original", "Dplus", "Draw16", "Draw16_layer") else "Fixed" + key
        assert renamed[expected] is values
    stats = surface.compare(renamed, np.arange(4))
    assert len(stats) == 8 * 4 + 6 * 5
    assert {r[0] for r in stats if r[1] == "iris"} == {
        "FixedSame", "FixedLegacy", "FixedBalanced", "FixedExpression", "FixedPrivate", "Draw16",
    }
    with pytest.raises(ValueError, match="Wrong coverage"):
        surface.labeled(table, False)
    # Replacing a missing layer with one from a different experiment must not pass by count.
    table["Scout_layer"] = table.pop("Draw16_layer")
    with pytest.raises(ValueError, match="Wrong coverage"):
        surface.labeled(table, True)


def test_primary_names_stay_unchanged():
    names = ("Same", "Legacy", "Balanced", "Expression", "Private", "Refined", "Fast", "Scout",
             "ScoutEye", "ScoutOld", "Cascade", "Union")
    data = dict.fromkeys(["Original", "Dplus", *names, *(k + "_layer" for k in names)])
    assert surface.labeled(data, False) is data
    with pytest.raises(ValueError, match="Wrong coverage"):
        surface.labeled(data, True)


def test_followup_rejects_foreign_motion_seal_before_matching(monkeypatch):
    monkeypatch.setattr(surface.sources, "rows", lambda: (None, []))
    monkeypatch.setattr(surface, "digest", lambda p: "correct")
    monkeypatch.setattr(surface, "read", lambda p: {"seal": {"dpp_dev": "correct"}})
    with pytest.raises(ValueError, match="not bound"):
        surface.load_inputs(surface.FOLLOWUP, surface.FOLLOWUP_EXTRA)
