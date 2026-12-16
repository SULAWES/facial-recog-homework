"""The offline screen may be inconsistent, unparseable or neutral on identical inputs."""

import pytest

from scripts.portrait_val.dpp import inspection
from scripts.portrait_val.dpp import visual_check as qc


def ballot(job, a, b):
    layers = job[1] in ("gap", "layer")
    return dict(job=list(job), votes=[a, b], flags=qc.stable(a, b, layers))


def test_unclear_and_disagreement_are_not_counted_as_negative():
    job = [0, "Dplus", "Balanced"]
    normal = ["12000000", "00000000"]
    r = ballot(job, normal, ["12100000", normal[1]])
    m = inspection.counts([r, ballot(job, normal, None)], 0, 8)
    assert (m["n"], m["valid"], m["any_flag"]) == (2, 1, 1)
    for field, label in zip(qc.CODES[:4], ("yes", "unsure", "changed", "no"), strict=True):
        assert m["fields"][field][label] == 1 and sum(m["fields"][field].values()) == 1
    assert inspection.note(r, 0, 8) == "开合（待查 视线、眼球）"
    assert inspection.note(ballot(job, normal, None), 0, 8) == "格式无效"


def test_per_case_notes_never_enter_the_aggregate():
    meta = dict(
        groups={key: [15, 16] for key in qc.TOPICS}, audit=["Refined", "ScoutEye"],
        rows={str(i): {"v": i + 100} for i in range(64)},
    )
    meta["groups"].update({"历史七例": list(range(7)), "全量随机 32": list(range(32, 64))})
    meta["rows"]["2"]["proof"] = [dict(name="测试", slot=11)]
    answer = ["00100011", "00000011"]
    rows = [ballot(job, answer, answer) for job in qc.plan(meta, False)]
    info, text = inspection.build(meta, rows)
    assert info["random_ScoutEye"][0]["n"] == 32
    assert info["history_Refined"][1]["n"] == 7
    assert info["null"][1]["n"] == 8
    assert info["layers_ScoutEye"][1]["any_flag"] == 0
    assert info["gaps"][0]["any_flag"] == 1
    assert "seam" not in info["gaps"][0]["fields"]
    assert "测试 第 12 槽投影" in text and "#002 · V0102" in text
    assert "../dpp_album/album/index.html" in text
    more, alternate = inspection.build(meta, rows, "dpp_route_album")
    assert info == more and alternate == text.replace("../dpp_album/", "../dpp_route_album/")
    with pytest.raises(ValueError, match="Invalid"):
        inspection.build(meta, rows, "../outside")
    assert "V0102" not in str(info) and "#002" not in str(info)
    with pytest.raises(ValueError, match="tasks"):
        inspection.build(meta, rows[:-1])
    rows[-1]["flags"] = [[], []]
    with pytest.raises(ValueError, match="flag"):
        inspection.build(meta, rows)
