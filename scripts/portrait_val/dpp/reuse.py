"""Post-seal proxy concentration. Count only actual pairs of distinct pictures."""

import argparse
import csv
import json
import os

import numpy as np

from facial_recog.datasets.manifest import read_manifest

from ..anon import contract as c
from ..anon import partners
from ..motion_metrics import Paired, estimate
from ..protocol import PINS, check, digest, read, write
from . import infer, rank, visual_check

MEASURES = ("same", "other", "gap", "macro_same")


def assignments(meta, size):
    """Use the original V order, not the development subset's local order."""
    if len(meta["rows"]) != size or meta["names"][:2] != ["Original", "Dplus"]:
        raise ValueError("Wrong album")
    names = meta["names"][1:]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate policy")
    table = {k: np.full(size, -1, np.int64) for k in names}
    for row in meta["rows"].values():
        i = row["v"]
        if type(i) is not int or not 0 <= i < size or table["Dplus"][i] != -1:
            raise ValueError("Bad original order")
        for k in names:
            p = row["p"][k]
            if type(p) is not int or not 0 <= p < 64:
                raise ValueError("Unexpected proxy")
            table[k][i] = p
    return table


def multiplicities(boot):
    freq = np.ones((1 + len(boot.draw), boot.n))
    freq[1:] = 0
    np.add.at(freq[1:], (np.arange(len(boot.draw))[:, None], boot.draw), 1)
    return freq


def rates(idx, proxies, weights):
    """Repeated draws of one person are never paired with one another as strangers."""
    people = weights.shape[1]
    if (idx.shape != proxies.shape or idx.ndim != 1 or np.min(idx) < 0
            or np.max(idx) >= people or np.min(proxies) < 0 or np.max(proxies) >= 64):
        raise ValueError("Unexpected assignment")
    return pair_rates(idx, np.eye(64)[proxies], weights)


def pair_rates(idx, probabilities, weights):
    """Conditional expected matches if each picture draws a proxy independently."""
    people = weights.shape[1]
    if (probabilities.shape != (len(idx), 64) or not np.isfinite(probabilities).all()
            or np.min(probabilities) < 0 or not np.allclose(probabilities.sum(1), 1, rtol=0)):
        raise ValueError("Invalid draw probabilities")
    by_proxy = np.zeros((people, 64))
    np.add.at(by_proxy, idx, probabilities)
    counts = np.bincount(idx, minlength=people).astype(float)[:, None]
    diagonal = np.bincount(idx, weights=(probabilities ** 2).sum(1), minlength=people)

    def across(arr):
        # Single triangle. Exclude the diagonal even when a multiplicity is above one.
        return ((weights @ np.triu(arr @ arr.T, 1)) * weights).sum(1)

    def ratio(num, den):
        return np.divide(num, den, out=np.full(len(num), np.nan), where=den > 0)

    # Subtract the squared probabilities of each picture before counting unordered pairs.
    repeats = ((by_proxy ** 2).sum(1) - diagonal) / 2
    pairs = (counts[:, 0] * (counts[:, 0] - 1)) / 2
    same = ratio(weights @ repeats, weights @ pairs)
    other = ratio(across(by_proxy), across(counts))
    macro = ratio(weights @ np.nan_to_num(ratio(repeats, pairs)), weights @ (pairs > 0))
    return dict(same=same, other=other, gap=same - other, macro_same=macro)


def chances(sets):
    out = np.zeros((len(sets), 64))
    for j, pool in enumerate(sets):
        if not pool or len(set(pool)) != len(pool) or not set(pool) <= set(range(64)):
            raise ValueError("Invalid proxy set")
        out[j, pool] = 1 / len(pool)
    return out


def stages(folder, key, paths, table, seals):
    """Recover preselection, actual drafts and finalists without reading formal metrics."""
    result = {}
    for split, n in (("dev", 384), ("more", 2220)):
        run = f"dpp_{folder}_{split}"
        root = c.local(c.BASE / run)
        seals[run] = digest(root / "frozen.json")
        seal = read(root / "frozen.json")
        check(root / "selection.json", seal["selection.json"])
        rows = read(root / "selection.json")["items"]
        if len(rows) != n:
            raise ValueError("Unexpected split size")
        for row in rows:
            i = row["full_index"]
            if (i in result or not 0 <= i < len(paths)
                    or paths[i] != row["input"] or row["mode"] != folder):
                raise ValueError("Source mismatch")
            if rank.replay(row, i, None) != row["choices"]:
                raise ValueError("Shortlist or choice changed")
            pre = row["shortlist"]
            final = [v["proxy"] for v in row["proposals"]]
            if table[key][i] != final[row["choices"][key]]:
                raise ValueError("Winner mismatch")
            result[i] = [pre, pre[:4], pre[:len(row["drafts"])], final[:2], final]
    names = ["shortlist", "first4", "drafts", "first2", "finalists"]
    return {key + "_" + k: chances([result[i][j] for i in range(len(paths))])
            for j, k in enumerate(names)}


def export(path, stats, ref, draws):
    with path.open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arm", "metric", "value", "lo", "hi", "delta", "delta_lo", "delta_hi"])
        for arm, values in stats.items():
            for key in MEASURES:
                a = estimate(values[key])
                b = estimate(values[key] - ref[key])
                if a["valid_draws"] != draws or b["valid_draws"] != draws:
                    raise ValueError("Non-finite bootstrap draws")
                writer.writerow([arm, key, a["mean"], *a["ci95"], b["mean"], *b["ci95"]])


def run(name, main_only):
    os.umask(0o077)
    paths = infer.roster()
    lookup = {r.path: r.label for r in read_manifest(PINS["manifest"], "val")}
    boot = Paired([lookup[p] for p in paths], np.ones(len(paths)))
    if boot.n != 105:
        raise ValueError("Val identities changed")
    table, seals = {}, {}
    albums = ["dpp_route_album"] if main_only else ["dpp_route_album", "dpp_fixed_album"]
    for folder in albums:
        base = c.local(c.BASE / folder)
        index = c.local(base / "album/index.html")
        seals[folder] = digest(base / "complete.json")
        check(index, read(base / "complete.json")["index"])
        text = index.read_text().split(visual_check.TAG)[1].split("</script>")[0]
        current = assignments(json.loads(text), len(paths))
        for k in set(current) & set(table):
            np.testing.assert_array_equal(table[k], current[k])
        table.update(current)
    expected = {"Dplus", "Same", *infer.MODES}
    if not main_only:
        expected.add("FixedSame")
    if set(table) != {k for k in expected if not main_only or not k.startswith("Fixed")}:
        raise ValueError("Unexpected policy set")
    freq = multiplicities(boot)
    stats = {k: rates(boot.idx, v, freq) for k, v in table.items()}
    dest = c.local(c.BASE / name)
    dest.mkdir(exist_ok=False)
    path = dest / "repeat.csv"
    export(path, stats, stats["Dplus"], len(boot.draw))
    deck = {"bank": np.full((len(paths), 64), 1 / 64),
            "fixed": chances([partners.partners(i) for i in range(len(paths))])}
    for arm in ("Fast", "Scout"):
        deck.update(stages(arm.lower(), arm, paths, table, seals))
    panels = {k: pair_rates(boot.idx, v, freq) for k, v in deck.items()}
    for folder, token in seals.items():
        lock = "complete.json" if folder in albums else "frozen.json"
        check(c.BASE / folder / lock, token)
    export(dest / "stage.csv", panels, stats["Dplus"], len(boot.draw))
    write(dest / "complete.json", dict(
        n=len(paths), subjects=boot.n, draws=len(boot.draw), inputs=seals, order=infer.ROSTER,
        main_only=main_only, code=digest(__file__), table=digest(path),
        stages=digest(dest / "stage.csv"),
    ))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", type=c.name)
    ap.add_argument("--main-only", action="store_true")
    opts = ap.parse_args()
    run(opts.name, opts.main_only)
