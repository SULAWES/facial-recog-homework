"""Frozen, replayable D++ decisions. Only independent signals from candidate pixels."""

import numpy as np

from ..anon import auxiliary, partners

STANDARD = ("Same", "Legacy", "Balanced", "Expression", "Private")
REFINED = (*STANDARD, "Refined")
FAST = ("Fast",)
SCOUT = ("Scout",)
STAGED = {"fast": FAST, "scout": SCOUT}


def softened(prob):
    """Temper concentrated votes; retain low-probability events and both extra classes."""
    p = np.maximum(prob, 1e-8) ** 0.60
    return p / p.sum(-1, keepdims=True)


def vote_error(prob):
    p = softened(prob)
    return np.maximum(auxiliary.js(p[1:], p[:1]), 0)


def independent_cost(entry):
    e, m = entry["independent"], entry["local"]
    if entry["cost"] != partners.penalty(e):
        raise ValueError("D+ score drift")
    z = np.asarray(e["z"], float)
    g = m["g"]
    if not 0 <= g <= 1.00001 or not 0 <= m["presence"] <= 1:
        raise ValueError("Invalid reliability")
    # Three independent identities. The proxy prior never gets a vote here.
    arc = m["glint_z"]
    risk = 0.68 * entry["cost"]["privacy"] + 0.32 * arc
    risk += 0.16 * max(0, arc - 2) + 0.08 * max(0, max(z) - 2)
    # Both semantic costs are dimensionless. Trade a fraction for measured
    # movement when the source is confidently disputed.
    vote = 0.5 * np.sqrt(e["vote_js"] / 0.08) + 0.5 * np.sqrt(m["soft_js"] / 0.055)
    vit = np.sqrt(e["vit_js"] / 0.08)
    au = e["au"] / 0.025
    local = m["error"] / 0.22
    expression = (
        (0.41 - 0.13 * g) * vote + (0.24 - 0.10 * g) * vit
        + (0.15 + 0.07 * g) * au + (0.20 + 0.16 * g) * local
    )
    quality = entry["cost"]["quality"] + 0.35 * m["seam"] + 1.2 * m["eye_gap"]
    quality += 0.45 * (not e["tracked"]) + 1.2 * (1 - m["presence"])
    scores = dict(
        risk=float(risk), expression=float(expression), quality=float(quality),
        Legacy=entry["cost"]["total"],
        Balanced=float(risk + 1.70 * expression + quality),
        Expression=float(0.60 * risk + 2.50 * expression + quality),
        Private=float(risk + 0.65 * expression + quality),
    )
    if not np.isfinite(list(scores.values())).all():
        raise ValueError("Invalid candidate score")
    return scores


def best(entries, key):
    if not entries:
        raise ValueError("Empty set")
    for r in entries:
        if r["scores"] != independent_cost(r):
            raise ValueError("Independent scores changed")
    return min(range(len(entries)), key=lambda j: (entries[j]["scores"][key], j))


def extend(entry):
    """Allow one extra batch when independent finished-image checks give little assurance."""
    e, m = entry["independent"], entry["local"]
    return bool(
        entry["scores"]["risk"] > 0.80 or m["glint_z"] > 2.5
        or not e["tracked"] or e["fallback"] or m["presence"] < 0.6
        or m["eye_gap"] > 0.45
    )


def retry(entry):
    """Only spend a final correction on a measurable, successfully mapped face."""
    e, local = entry["independent"], entry["local"]
    return bool(
        e["tracked"] and not e["fallback"] and local["presence"] >= 0.75
        and local["eye_gap"] <= 0.45 and local["error"] > 0.09
    )


def corrected(items, base):
    """This is a same-proxy refinement. Never use extra poses as new identities."""
    old = items[base]
    if len(items) != 16 + int(retry(old)):
        raise ValueError("Wrong refinement budget")
    if len(items) == 16:
        return base
    new = items[-1]
    if (new["proxy"] != old["proxy"] or new["matrix"] != old["matrix"]
            or new["scores"] != independent_cost(new)):
        raise ValueError("Changed refinement binding")
    a, b = old["scores"], new["scores"]
    x, y = old["local"], new["local"]
    accept = (
        new["independent"]["tracked"] and not new["independent"]["fallback"]
        and y["presence"] >= 0.75 and y["eye_gap"] <= x["eye_gap"] + 0.05
        and y["error"] <= 0.94 * x["error"] and b["risk"] <= a["risk"] + 0.12
        and b["quality"] <= a["quality"] + 0.08
        and b["expression"] <= a["expression"] + 0.05
        and b["Balanced"] <= a["Balanced"] + 0.16
    )
    return 16 if accept else base


def draft_cost(row):
    # This proxy-only stage observes a quantized anonymous draft but never
    # the adapted output. Use a weaker semantic term before correction.
    x = row["measure"]
    cost = (
        0.58 * x["casia_z"] + 0.42 * x["glint_z"] + 0.30 * np.sqrt(x["vote_js"] / 0.08)
        + 0.20 * np.sqrt(x["vit_js"] / 0.08) + 0.16 * x["au"] / 0.025
        + 0.22 * x["local"] / 0.22 + 1.25 * x["gap"] + x["eye_gap"]
        + 0.75 * x["fallback"] + (1 - x["presence"])
    )
    if not np.isfinite(cost):
        raise ValueError("Invalid draft")
    return float(cost)


def finalists(drafts, count):
    if not 0 < count <= len(drafts) or len({r["proxy"] for r in drafts}) != len(drafts):
        raise ValueError("Invalid draft count")
    if any(r["cost"] != draft_cost(r) for r in drafts):
        raise ValueError("Changed draft score")
    return sorted(range(len(drafts)), key=lambda j: (drafts[j]["cost"], j))[:count]


def blend_prior(raw, predicted):
    """Standardize within one subject. Keep the third encoder in the raw prior."""
    if np.shape(raw) != (64,) or np.shape(predicted) != (64, 3):
        raise ValueError("Invalid forecast shape")
    cost = predicted @ [1.0, 0.70, 0.12]
    result = 0.65 * (cost - cost.mean()) / max(0.30, cost.std()) + 0.35 * np.asarray(raw)
    if not np.isfinite(result).all():
        raise ValueError("Invalid forecast values")
    return result


def ordered(bank, prior, count=8):
    """Apply the same identity and shape diversity penalty to both priors."""
    if np.shape(prior) != (64,) or not np.isfinite(prior).all() or not 1 <= count <= 64:
        raise ValueError("Invalid screening prior")
    kp = bank["canonical"]
    kp = (kp - kp.mean(0)) / kp.std(0).clip(1e-6)
    kp /= np.linalg.norm(kp, axis=1, keepdims=True).clip(1e-6)
    data = bank["identity"]
    allowed = np.ones(len(kp), bool)
    penalty = np.zeros(len(kp))
    ids = []
    for _ in range(count):
        k = int(np.argmin(np.where(allowed, prior + penalty, np.inf)))
        ids.append(k)
        allowed[k] = False
        affinity = np.einsum("bkd,kd->bk", data, data[k]).mean(1)
        penalty = np.maximum(penalty, 1.4 * affinity + 0.25 * (kp @ kp[k]))
    return ids


def replay(trace, index, historical, bank=None):
    """Verify shortlist, second-pass budget, fallback policy and all released arms."""
    proposals = trace["proposals"]
    ids = [r["proxy"] for r in proposals]
    mode = trace["mode"]
    if mode in ("standard", "refined"):
        if (ids[:16] != partners.partners(index) or trace["drafts"] or trace["expanded"]
                or trace["shortlist"] or trace["prior"]):
            raise ValueError("Full candidate set changed")
        if historical not in ids[:16]:
            raise ValueError("Historical proxy drift")
        choices = {k: best(proposals[:16], k) for k in STANDARD[1:]}
        if mode == "refined":
            choices["Refined"] = corrected(proposals, choices["Balanced"])
        elif len(ids) != 16:
            raise ValueError("Extra unauthorized proposal")
        return {"Same": ids.index(historical), **choices}
    if mode not in STAGED:
        raise ValueError("Unknown selection rule")
    draft = trace["drafts"]
    pre = trace["shortlist"]
    if len(pre) != 8 or len(set(pre)) != 8 or not set(pre) <= set(range(64)):
        raise ValueError("Preselection drift")
    if bank is not None and pre != ordered(bank, trace["prior"]):
        raise ValueError("Wrong diversity order")
    first = finalists(draft[:4], 2)
    chosen = best(proposals[:2], "Balanced")
    expanded = extend(proposals[chosen])
    if expanded != trace["expanded"] or len(draft) != (8 if expanded else 4):
        raise ValueError("Wrong adaptive path")
    if [r["proxy"] for r in draft] != pre[:len(draft)]:
        raise ValueError("Draft identities changed")
    if expanded:
        first += [4 + i for i in finalists(draft[4:], 2)]
    if ids != [pre[j] for j in first]:
        raise ValueError("Wrong adaptation budget")
    return {STAGED[mode][0]: best(proposals, "Balanced")}
