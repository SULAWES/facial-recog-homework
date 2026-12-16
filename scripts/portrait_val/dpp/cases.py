"""Offline gallery selection. All indices are display metadata, never inference inputs."""

import numpy as np

from facial_recog.preprocessing.face_geometry import EYE_CONTOURS, MOUTH_CONTOURS

from .. import direct384 as direct
from ..evaluate import CLASSES, TAU
from . import generate

HISTORICAL = dict(zip(generate.HISTORICAL, [347, 1269, 2023, 2165, 2131, 255, 252], strict=True))
PROXIES = [43, 34, 55, 56, 58, 63, 41]
DIFFICULT = {"angry": "愤怒", "fear": "恐惧", "disgust": "厌恶", "surprise": "惊讶"}
TITLES = {
    "Original": "Original · 原图", "Dplus": "D+ · 历史基线",
    "Same": "同代理 · 新残差", "Legacy": "D++ · 旧排序", "Balanced": "D++ · 综合",
    "Expression": "D++ · 表情优先", "Fast": "D++ Fast", "Scout": "D++ · 学习预筛",
    "Private": "D++ · 隐私优先",
    "Refined": "D++ · 同代理动作修正",
    "ScoutEye": "D++ · 预筛后眼部修正",
    "ScoutOld": "D++ · 预筛后旧排序",
    "Cascade": "D++ · 高风险时追加 16 个代理",
    "Union": "D++ · 两组候选合选",
}


def original_groups(rows, base):
    ids = base["full_index"]
    np.testing.assert_array_equal(ids, [r["full_index"] for r in rows])
    np.testing.assert_array_equal(np.sort(ids), np.arange(2604))
    for (i, full), p in zip(HISTORICAL.items(), PROXIES, strict=True):
        if full != ids[i] or rows[i]["choice"]["proxy"] != p:
            raise ValueError("Historical index system changed")
    five = np.array([r["five"] for r in rows])
    axis = five[:, 1] - five[:, 0]
    ratio = ((five[:, 2] - five[:, :2].mean(1)) * axis).sum(1) / (axis * axis).sum(1)
    yaw = np.abs(ratio)
    v, x = base["visible"], base["fixed"][:, 0]
    front = (v[:, :2].min(1) > 0.53) & (yaw < 0.32)

    def blend(prefix):
        index = [i for i, name in enumerate(base["blend_labels"]) if name.startswith(prefix)]
        return base["blend"][:, 0][:, index]

    def top(value):
        return np.argsort(-value, kind="stable")[:8].tolist()

    view = np.abs(x[:, 6:8].mean(1)) * (v[:, 6:8].min(1) > 0.6)
    ordered = np.argsort(ids)
    return {
        "历史七例": list(HISTORICAL),
        "开发集随机 32": direct.RANDOM,
        "全量随机 32": ordered[np.random.default_rng(42).choice(2604, 32, replace=False)].tolist(),
        "侧视候选": top(view),
        "单眼闭合与不对称": top(np.ptp(blend("eyeBlink"), axis=1) * front),
        "眯眼": top(blend("eyeSquint").mean(1) * front),
        "挑眉与眉形不对称": top(np.ptp(blend("browOuter"), axis=1) * front),
        "噘嘴与收唇": top(blend("mouthPucker")[:, 0] * front),
        "大张嘴": top(x[:, 21] * v[:, 21]),
        "大侧脸": top(yaw),
        "眼镜与镜片": [29, 30, 268, 278, 628],
        "遮挡与发际线": [312, 289, 348, 294, 1374, 2334, 1188, 1352],
    }


def changes(data, motion, highlight, fast):
    names = data["columns"].tolist()
    if (names[0] != "Dplus" or highlight == fast or highlight not in names
            or fast not in names or len(data["paths"]) != 2604):
        raise ValueError("Missing full comparison")
    y = data["original_classes"][:, 0]
    retained = data["pred_cls"][:, :, 0] == y[:, None]
    private = (data["cosine"] < TAU) & ~data["top1_hit"]
    joint = retained & private
    result = {}
    rng = np.random.default_rng(42)
    for k, title in DIFFICULT.items():
        population = np.flatnonzero(y == CLASSES.index(k))
        result[title + " · 原图主类"] = rng.permutation(population).tolist()
    for arm in (highlight, fast):
        j = names.index(arm)
        for kind, values in (("表情", retained), ("三项", joint)):
            prefix = TITLES[arm] + " · " + kind
            gain = values[:, j] & ~values[:, 0]
            loss = ~values[:, j] & values[:, 0]
            for label, mask in (("救回", gain), ("丢失", loss)):
                if mask.any():
                    result[prefix + label] = rng.permutation(np.flatnonzero(mask)).tolist()
    ix = motion["columns"].tolist().index(highlight)
    raw = motion["fixed"]
    diff = np.abs(raw[:, [1, ix], :10] - raw[:, :1, :10]) * motion["visible"][:, None, :10]
    delta = diff[:, 0].mean(1) - diff[:, 1].mean(1)
    result["眼部误差降低"] = np.argsort(-delta)[:12].tolist()
    result["眼部误差升高"] = np.argsort(delta)[:12].tolist()
    return result


def index(rows, data, motion, highlight, fast):
    np.testing.assert_array_equal(data["full_index"], motion["full_index"])
    np.testing.assert_array_equal(data["paths"], [r["input"] for r in rows])
    controls = original_groups(rows, motion)
    post = changes(data, motion, highlight, fast)
    audit = list(dict.fromkeys([
        *HISTORICAL, *direct.RANDOM[:4], *(a[0] for a in post.values()),
    ]))
    groups = {**controls, **post, "候选与赢家": audit}
    groups = {k: list(dict.fromkeys(v)) for k, v in groups.items()}
    compact = {k: v[:12] if k in post else v for k, v in groups.items()}
    complete = {**groups, "开发集全部": list(range(384)),
                "补集全部": list(range(384, 2604)),
                "完整 Val": np.argsort(data["full_index"]).tolist()}
    return complete, compact, audit


def crop(points, lines, scale, aspect):
    xy = points[np.concatenate(lines)]
    low, high = xy.min(0), xy.max(0)
    x, y = (low + high) / 2
    side = min(256, max(45, int(round(scale * max(high[0] - low[0],
                                                     (high[1] - low[1]) * aspect)))))
    height = int(round(side / aspect))
    left = int(np.clip(round(x - side / 2), 0, 256 - side))
    top = int(np.clip(round(y - height / 2), 0, 256 - height))
    return [left, top, side, height]


def detail(points):
    return dict(
        eyes=crop(points, EYE_CONTOURS, 1.29, 2.65),
        mouth=crop(points, MOUTH_CONTOURS, 1.65, 1.88),
    )
