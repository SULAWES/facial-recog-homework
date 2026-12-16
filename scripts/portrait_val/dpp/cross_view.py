"""Assemble one on-host overview of the two sealed compact gallery exports."""

import json
from pathlib import Path
from zipfile import ZipFile

TEMPLATE = Path(__file__).with_suffix(".html")
TAG = '<script id="manifest" type="application/json">'
COLUMNS = {
    "fixed": ["Original", "Dplus", "FixedLegacy", "FixedBalanced", "FixedExpression",
              "FixedPrivate"],
    "route": ["ScoutOld", "ScoutEye", "Fast", "Scout", "Cascade", "Union",
              "Legacy", "Balanced", "Refined", "Expression", "Private"],
}
GROUPS = [
    "历史七例", "全量随机 32", "开发集随机 32",
    "愤怒 · 原图主类", "恐惧 · 原图主类", "厌恶 · 原图主类", "惊讶 · 原图主类",
    "侧视候选", "单眼闭合与不对称", "眯眼", "挑眉与眉形不对称", "噘嘴与收唇", "大张嘴",
    "眼镜与镜片", "遮挡与发际线", "大侧脸",
]


def manifest(left, right):
    """Include only matching groups. Never copy paths, faces or per-image scores."""
    pairs = {"fixed": left, "route": right}
    layout = {}
    for key, data in pairs.items():
        names = data["names"]
        if names[:2] != ["Original", "Dplus"] or len(set(names)) != len(names):
            raise ValueError("Wrong columns")
        layout.update({a: [key, names.index(a)] for a in COLUMNS[key]})
    groups = {}
    for k in GROUPS:
        ids = left["groups"][k]
        if not ids or len(set(ids)) != len(ids) or right["groups"][k] != ids:
            raise ValueError("Unmatched groups")
        groups[k] = ids
    if [len(groups[k]) for k in GROUPS[:3]] != [7, 32, 32]:
        raise ValueError("Historical or random panel drift")
    rows = {}
    seen = set()
    for i in sorted({j for ids in groups.values() for j in ids}):
        a, b = (x["rows"][str(i)] for x in (left, right))
        v = a["v"]
        if (type(i) is not int or not 0 <= i < 2604 or type(v) is not int or v in seen
                or not 0 <= v < 2604 or a["p"]["Dplus"] != b["p"]["Dplus"]
                or any(a[k] != b[k] for k in ("v", "eyes", "mouth"))):
            raise ValueError("Different source or D+ record")
        seen.add(v)
        rows[i] = {k: a[k] for k in ("v", "eyes", "mouth")}
    return dict(layout=layout, groups=groups, rows=rows)


def page(folder, files):
    """Call after checking the source archives and their exported member digests."""
    inputs = []
    for key in COLUMNS:
        with ZipFile(folder / f"dpp_{key}_album/review.zip") as z:
            body = z.read("index.html").decode()
        inputs.append(json.loads(body.split(TAG)[1].split("</script>")[0]))
    data = manifest(*inputs)
    for row in data["rows"].values():
        for key in COLUMNS:
            name = f'dpp_{key}_album/album/images/{row["v"]:04}.webp'
            if name not in files:
                raise ValueError("Missing referenced sheet")
    tag = "@@CROSS@@"
    template = TEMPLATE.read_text()
    if template.count(tag) != 1:
        raise ValueError("Overview template changed")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return template.replace(tag, payload.replace("<", "\\u003c")).encode(), len(data["rows"])
