"""Lock one selective escalation and both constant-budget controls before scoring.

First run the unchanged Scout search, including its own optional second batch.
Rerank its actual finalists with the historical D+ rule. For risky outputs add
the frozen 16-proxy run, without its optional eye retry. Never load evaluator data.
"""

import argparse
import os

from ..anon import contract as c

if __name__ == "__main__":
    c.protect()

import numpy as np
from PIL import Image

from .. import direct384 as direct
from ..anon import four
from ..protocol import check, digest, load_png, read, write
from . import generate, rank, sources

ARMS = ("Legacy", "Scout", "ScoutOld", "Cascade", "Union")
NEW = ARMS[2:]


def request(short):
    if len(short) not in (2, 4):
        raise ValueError("Expected all Scout finalists")
    slot = rank.best(short, "Legacy")
    chosen = short[slot]
    # Keep the pre-existing risk cutoff, including the original two-network risk.
    extra = rank.extend(chosen) or chosen["cost"]["privacy"] > 0.80
    return slot, bool(extra)


def combine(short, j, long):
    """Tie goes to the first search. Never count the eye-only 17th adaptation."""
    if len(long) != 16 or not 0 <= j < len(short):
        raise ValueError("Invalid pair of budgets")
    k = rank.best(long, "Legacy")
    best = len(short) + k if long[k]["cost"]["total"] < short[j]["cost"]["total"] else j
    return k, best


def select(s, large):
    a, b = s["proposals"], large["proposals"][:16]
    j, extra = request(a)
    k, winner = combine(a, j, b)
    if (large["choices"]["Legacy"] != k or s["choices"]["Scout"] != rank.best(a, "Balanced")
            or s["mask"]["sha256"] != large["mask"]["sha256"]
            or any(s[key] != large[key] for key in (*generate.FIELDS, "index"))):
        raise ValueError("Parent mismatch")
    choices = dict(
        Legacy=len(a) + k, Scout=s["choices"]["Scout"], ScoutOld=j,
        Cascade=winner if extra else j, Union=winner,
    )
    keep = ("png", "sha256", "proxy", "layer", "mix")
    entries = [{key: x[key] for key in keep} for x in [*a, *b]]
    return dict(
        **{key: s[key] for key in (*generate.FIELDS, "index", "mask")},
        choices=choices, proposals=entries, extra=extra, expanded=s["expanded"],
        size=len(a), **{key: entries[slot] for key, slot in choices.items()},
    )


def totals(items):
    results = {}
    for arm in NEW:
        attempts = finals = longer = changed = returned = overlap = 0
        for r in items:
            n = r["size"]
            second = arm == "Union" or (arm == "Cascade" and r["extra"])
            actual = n + 16 * second
            trials = r["proposals"][:actual]
            attempts += 2 * n + 16 * second
            finals += actual
            longer += second
            returned += r["choices"][arm] >= n
            changed += r[arm]["sha256"] != r["Scout"]["sha256"]
            overlap += actual - len({v["proxy"] for v in trials})
            if r["choices"][arm] >= actual:
                raise ValueError("Selected a non-rendered candidate")
        results[arm] = dict(
            n=len(items), attempts=attempts, adapted=finals, second_stage=longer,
            second_won=returned, changed=changed, duplicate_proxies=overlap,
            expanded=sum(r["expanded"] for r in items),
        )
    return results


def validate(items, originals):
    for t, row in zip(items, originals, strict=True):
        if (t["input"] != row["input"] or t["full_index"] != row["full_index"]
                or t["mask"]["sha256"] != row["mask"]["sha256"]):
            raise ValueError("Mismatched input or support")
        check(t["mask"]["png"], t["mask"]["sha256"])
        with Image.open(t["mask"]["png"]) as im:
            outside = np.array(im) == 0
        x = direct.canvas(row)[0]
        for slot in set(t["choices"].values()):
            v = t["proposals"][slot]
            y = load_png(v["png"], v["sha256"])
            np.testing.assert_array_equal(y[outside], x[outside])


def recipe():
    return dict(rule=digest(__file__), rank=digest(rank.__file__), arms=list(ARMS))


def freeze(name, prior=None):
    _, source = sources.rows()
    suffix = "more" if prior else "dev"
    parents = [f"dpp_{k}_{suffix}" for k in ("scout", "std")]
    rows = source[384:] if prior else source[:384]
    runs = []
    for key, mode in zip(parents, ("scout", "refined"), strict=True):
        plan, data = generate.reopen(key, source)
        if (plan["recipe"]["mode"] != mode or plan["recipe"]["model"] != "dpp_main"
                or plan["n"] != len(rows)):
            raise ValueError("Wrong frozen panel")
        runs.append(data)
    if prior:
        root = c.local(c.BASE / prior)
        check(root / "plan.json", read(root / "frozen.json")["plan.json"])
        previous = read(root / "plan.json")
        if previous["recipe"] != recipe() or previous["prior"] or previous["n"] != 384:
            raise ValueError("Late change of selection policy")
        for key in parents:
            p = read(c.BASE / key / "plan.json")
            if previous["parents"][p["prior_run"]] != p["prior"]:
                raise ValueError("Incorrect source archive")
    dest = c.local(c.BASE / name)
    dest.mkdir(exist_ok=False)
    smoke = list(range(6)) if prior else generate.SMOKE
    plan = dict(
        n=len(rows), order=[[r["input"], r["full_index"]] for r in rows],
        recipe=recipe(), smoke=smoke, prior=prior, split="val",
        prior_sha=digest(c.BASE / prior / "frozen.json") if prior else None,
        parents={k: digest(c.BASE / k / "frozen.json") for k in parents},
    )
    write(dest / "plan.json", plan)
    sha = digest(dest / "plan.json")
    preview = [dict(select(runs[0][j], runs[1][j]), plan=sha) for j in smoke]
    validate(preview, [rows[j] for j in smoke])
    generate.preview(dest, rows, preview, list(NEW))
    write(dest / "smoke.json", dict(plan=sha, items=preview))
    items = [dict(select(a, b), plan=sha) for a, b in zip(*runs, strict=True)]
    validate(items, rows)
    if preview != [items[j] for j in smoke]:
        raise ValueError("Selection drift")
    write(dest / "selection.json", dict(items=items, totals=totals(items)))
    for key, sig in plan["parents"].items():
        check(c.BASE / key / "frozen.json", sig)
    write(dest / "frozen.json", {k: digest(dest / k) for k in generate.SEALS})


def reopen(name):
    root = c.local(c.BASE / name)
    items = four.rows(name)
    plan = read(root / "plan.json")
    if (plan["recipe"] != recipe() or totals(items) != read(root / "selection.json")["totals"]
            or [items[i] for i in plan["smoke"]] != read(root / "smoke.json")["items"]):
        raise ValueError("Changed decision")
    for key, sig in plan["parents"].items():
        check(c.BASE / key / "frozen.json", sig)
    return plan, items


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", type=c.name)
    ap.add_argument("--prior", type=c.name)
    args = ap.parse_args()
    os.umask(0o077)
    freeze(args.name, args.prior)
