"""Predeclared, fixed-budget comparison. Columns 0..3 are L, columns 4..7 are S."""

import numpy as np

from .motion_rules import choose_a
from .protocol import draw

POOLS = {"L0": [0], "S0": [4], "A": [0, 1, 2, 3], "S4": [4, 5, 6, 7], "Mix4": [0, 1, 6, 7]}
PAIRS = (("Mix4", "A"), ("S4", "A"), ("S0", "L0"))
N = 384


def design():
    rng = np.random.default_rng(42)
    return dict(
        split="val",
        samples=N,
        arms=POOLS,
        comparisons=[list(p) for p in PAIRS],
        bootstrap=dict(unit="identity", seed=42, draws=5000),
        privacy="top1 < 0.10",
        screen="choose_a",
        blind=dict(
            seed=42,
            order=rng.permutation(N).tolist(),
            sides=rng.integers(0, 2, N).tolist(),
            random=32,
            diagnostic=8,
        ),
    )


def select(index, candidates):
    expected = draw(index)
    if len(candidates) != 8:
        raise ValueError("Incomplete candidate ledger")
    for j, c in enumerate(candidates):
        if (c["slot"], c["proxy"]) != (j % 4, expected[j % 4]) or c.get("corrected", False):
            raise ValueError("Wrong assignment")
        if c["valid"] and (not c.get("png") or "passed" not in c):
            raise ValueError("Missing screening evidence")
        if not c["valid"] and not c.get("failure"):
            raise ValueError("Missing failure reason")
    choices = {}
    for key, ids in POOLS.items():
        pool = [candidates[j] for j in ids]
        if len(pool) == 1:
            c = pool[0]
            # Never discard a rendered slot 0 on account of its screen.
            status = (
                "missing"
                if not c.get("png")
                else ("invalid" if not c["valid"] else "ok" if c["passed"] else "screen_failed")
            )
            pick = dict(slot=0 if c.get("png") else None, status=status)
        else:
            pick = choose_a(pool)
        k = pick["slot"]
        col = ids[k] if k is not None else None
        choices[key] = dict(
            **pick, column=col, sha256=candidates[col]["sha256"] if col is not None else None
        )
    return choices


def verify_choices(index, candidates, choices):
    if select(index, candidates) != choices:
        raise ValueError("Selection replay differs")


def ledger_counts(items):
    result = {}
    for name, ids in POOLS.items():
        picks = [r["choices"][name] for r in items]
        pool = [r["candidates"][j] for r in items for j in ids]
        result[name] = dict(
            attempted=len(items),
            delivered=sum(p["column"] is not None for p in picks),
            candidates=len(pool),
            missing=sum(not c.get("png") for c in pool),
            invalid=sum(not c["valid"] for c in pool),
            rejected=sum(c["valid"] and not c["passed"] for c in pool),
            fallback=sum(p["status"] == "privacy_fallback" for p in picks),
            no_survivors=sum(
                not any(r["candidates"][i].get("passed", False) for i in ids) for r in items
            ),
            selected_s=sum(p["column"] is not None and p["column"] >= 4 for p in picks),
        )
    return result
