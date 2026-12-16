import numpy as np
import pytest

from scripts.portrait_val.dpp import paired_census as pairs
from scripts.portrait_val.dpp import rank, report


def test_full_comparison_requires_exact_parent_budget_and_recipe():
    ref = dict(arms=list(rank.STANDARD), n=384, prior=None, recipe="one model")
    new = dict(ref, n=2220, prior="digest", order=list(range(2220)))
    pairs.verify_child(new, ref, "digest")
    for k, value in [
        ("prior", "different"), ("recipe", "changed"), ("arms", ["Other"]),
        ("order", [1, 2]), ("n", 384),
    ]:
        with pytest.raises(ValueError, match="continuation"):
            pairs.verify_child(dict(new, **{k: value}), ref, "digest")
    with pytest.raises(ValueError, match="continuation"):
        pairs.verify_child(new, dict(ref, prior="second"), "digest")


def test_joint_changes_preserve_threshold_equality_and_top_one():
    cols = ["Dplus", *rank.STANDARD, *("Fixed" + a for a in rank.STANDARD)]
    pred = np.zeros((5, len(cols), 1), int)
    pred[0, 0] = pred[1, 1] = pred[2, 6] = 1
    hit = np.zeros((5, len(cols)), bool)
    hit[3, 0] = True
    cos = np.zeros_like(hit, dtype=float)
    cos[4, 6] = report.TAU
    panel = dict(
        columns=np.array(cols), original_classes=np.zeros((5, 1), int), pred_cls=pred,
        top1_hit=hit, cosine=cos,
    )
    groups = {"all": np.ones(5, bool), "last": np.arange(5) > 2}
    stats = list(pairs.changes(panel, groups))
    assert len(stats) == 20
    assert stats[0] == ["all", "Dplus", "FixedSame", 5, 4, 4, 1, 1, 2, 2]
    assert stats[1] == ["all", "Same", "FixedSame", 5, 4, 4, 1, 1, 1, 2]
    assert stats[10][-4:] == [0, 0, 1, 1]
