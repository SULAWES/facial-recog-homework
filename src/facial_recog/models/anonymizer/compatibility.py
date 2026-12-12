"""Frozen, outcome-independent GeoAnon v2 proxy selection."""

import numpy as np

MAX_ID_COSINE = 0.20
SHORTLIST = 5


def neutral_shape(points):
    """Remove translation and scale from canonical (zero expression, zero pose) BFM points."""
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (68, 3) or not np.isfinite(points).all():
        raise ValueError("Invalid BFM shape")
    width = np.linalg.norm(points[0] - points[16])
    if width < 1e-8:
        raise ValueError("Degenerate BFM face width")
    return (points - points.mean(axis=0)) / width


def appearance_distance(source, candidate):
    # The binary appearance output and coarse age bands are visual proxies only.
    return (
        float(source["style"] != candidate["style"])
        + abs(source["age_band"] - candidate["age_band"]) / 2
        + abs(source["jaw_shadow"] - candidate["jaw_shadow"])
        + abs(source["cheek_light"] - candidate["cheek_light"])
    )


def rank_candidates(source, proxies):
    """Measure compatibility without using identity similarity as a reward."""
    distances = np.array(
        [np.linalg.norm(p["shape"] - source["shape"], axis=1).mean() for p in proxies]
    )
    scale = max(float(np.median(distances)), 1e-8)
    ranked = []
    for proxy, distance in zip(proxies, distances, strict=True):
        cosine = float(source["identity"] @ proxy["identity"])
        appearance = appearance_distance(source["appearance"], proxy["appearance"])
        geometry = float(distance / (distance + scale))
        if not np.isfinite([cosine, appearance, geometry]).all():
            raise ValueError("Non-finite compatibility evidence")
        ranked.append(
            dict(
                proxy=proxy["proxy"],
                proxy_seed=proxy["seed"],
                cosine=cosine,
                eligible=cosine < MAX_ID_COSINE,
                geometry=geometry,
                appearance=appearance,
                cost=appearance + geometry,
            )
        )
    return sorted(ranked, key=lambda c: (c["cost"], c["proxy"]))


def choose(ranked, seed):
    eligible = [c for c in ranked if c["cosine"] < MAX_ID_COSINE]
    shortlist = eligible[:SHORTLIST]
    if len(shortlist) < 2:
        raise ValueError("Too few identity-distinct proxies for random selection")
    position = int(np.random.default_rng(seed).integers(len(shortlist)))
    return dict(
        proxy=shortlist[position]["proxy"],
        proxy_seed=shortlist[position]["proxy_seed"],
        draw_seed=seed,
        rank=position + 1,
        eligible=len(eligible),
        shortlist=[c["proxy"] for c in shortlist],
    )


def validate_plan(plan, expected, bank, header):
    if plan["max_id_cosine"] != MAX_ID_COSINE or plan["shortlist_size"] != SHORTLIST:
        raise ValueError("Selection policy differs")
    for key in ("bank_sha256", "config_sha256", "input_manifest_sha256", "assets"):
        if plan[key] != header[key]:
            raise ValueError(f"Selection plan mismatch: {key}")
    seeds = {meta["proxy"]: meta["seed"] for meta, _ in bank}
    result = {}
    for row, (index, path) in zip(plan["items"], expected, strict=True):
        ranked = row["candidates"]
        if row["input"] != path or row["full_index"] != index:
            raise ValueError("Selection plan order differs")
        if len(ranked) != len(seeds) or {r["proxy"]: r["proxy_seed"] for r in ranked} != seeds:
            raise ValueError("Candidate bank differs")
        for r in ranked:
            if (
                not np.isfinite([r["cosine"], r["cost"]]).all()
                or r["cost"] != r["appearance"] + r["geometry"]
                or r["eligible"] != (r["cosine"] < MAX_ID_COSINE)
            ):
                raise ValueError("Invalid selection evidence")
        if ranked != sorted(ranked, key=lambda c: (c["cost"], c["proxy"])):
            raise ValueError("Selection costs out of order")
        selected = choose(ranked, header["seed"] + index)
        if row["selected"] != selected:
            raise ValueError("Selection cannot be reproduced")
        result[index] = row
    return result
