"""Paired, name-masked visual review of the Val album's fixed random 32.

No prediction or model imports. Keep the key away from the reviewer until
both answers per trial have been recorded. This is a visual diagnostic only.
"""

import argparse
import base64
import hashlib
import hmac
import io
import json
import re
import secrets
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PAIRS = (("First0", "First"), ("Four", "Dplus"))
ORDER = ("Source", *PAIRS[0], *PAIRS[1])
IDS = np.random.default_rng(42).choice(2220, 32, replace=False).tolist()
AXES = ("expression", "seams")
CHOICES = {"T": "tie", "U": "unclear"}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def put(path, obj):
    raw = (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode()
    with path.open("xb") as f:
        f.write(raw)
    return digest(raw)


def get(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"Review checksum mismatch for {path.name}")
    return json.loads(raw)


def schedule(seed):
    """Balance sides for each comparison, with at least 16 intervening trials."""
    if not re.fullmatch("[0-9a-f]{64}", seed):
        raise ValueError("Expected a 32-byte hexadecimal key")

    def shuffle(values, tag):
        def rank(i):
            return hmac.digest(bytes.fromhex(seed), f"{tag}/{i}".encode(), "sha256")

        return sorted(values, key=rank)

    first = shuffle(IDS, "order")
    second = shuffle(first[:16], "repeat") + shuffle(first[16:], "repeat")
    group = set(shuffle(IDS, "group")[:16])
    flips = [set(shuffle(IDS, f"side{k}")[:16]) for k in range(2)]
    trials = []
    for j, i in enumerate(first + second):
        k = int(i in group) ^ (j // 32)
        left, right = PAIRS[k][::-1] if i in flips[k] else PAIRS[k]
        trials.append(dict(index=i, pair=k, L=left, R=right))
    return dict(seed=seed, trials=trials, axes=list(AXES), responses="LRTU")


def prepare(root, seed=None):
    if root.resolve() != root.absolute():
        raise ValueError("Use a dedicated directory without symbolic links")
    plan = schedule(secrets.token_hex(32) if seed is None else seed)
    root.mkdir(mode=0o700, exist_ok=False)
    return put(root / "key.json", plan)


def strips(sample, manifest):
    """Read just the five-tile RGB strips. Never execute the HTML or parse labels."""
    m = json.loads(manifest.read_bytes())
    raw = sample.read_bytes()
    if m["n"] != 2220 or m["sample"]["随机 32 张"] != IDS:
        raise ValueError("Expected the exact Val complement random sample")
    if digest(raw) != m["sha256"]["sample.html"]:
        raise ValueError("Album checksum mismatch")
    tiles = {}
    pattern = rb'<script type="application/octet-stream" id="s([0-9]+)">([^<]+)</script>'
    for match in re.finditer(pattern, raw):
        index = int(match[1])
        if index not in IDS:
            continue
        if index in tiles:
            raise ValueError("Duplicate row")
        with Image.open(io.BytesIO(base64.b64decode(match[2], validate=True))) as strip:
            if strip.format != "WEBP" or strip.size != (1280, 256) or strip.mode != "RGB":
                raise ValueError("Expected five 256px RGB tiles")
            tiles[index] = {
                k: strip.crop((256 * j, 0, 256 * (j + 1), 256)) for j, k in enumerate(ORDER)
            }
    if set(tiles) != set(IDS):
        raise ValueError("Incomplete random sample")
    return tiles, digest(raw)


def display(root, commitment, sample, manifest):
    plan = get(root / "key.json", commitment)
    tiles, album = strips(sample, manifest)
    dest = root / "panels"
    dest.mkdir(mode=0o700, exist_ok=False)
    same, hashes = [], {}
    for j, trial in enumerate(plan["trials"]):
        row = tiles[trial["index"]]
        imgs = [row[k] for k in ("Source", trial["L"], trial["R"])]
        same.append(imgs[1].tobytes() == imgs[2].tobytes())
        if j % 4 == 0:
            sheet = Image.new("RGB", (3 * 256, 4 * 278), "#121b22")
        for k, title in enumerate((f"{j + 1:02}   Source", "L", "R")):
            x, y = k * 256, j % 4 * 278
            ImageDraw.Draw(sheet).text((x + 8, y + 4), title, fill="#acf7d8")
            sheet.paste(imgs[k], (x, y + 22))
        if j % 4 == 3:
            name = f"panel_{j // 4 + 1:02}.png"
            with (dest / name).open("xb") as f:
                sheet.save(f, format="PNG")
            hashes[name] = digest((dest / name).read_bytes())
    return put(root / "panels.json", dict(key=commitment, album=album, files=hashes, same=same))


def record(root, panels, expression, seams):
    obj = dict(expression=expression, seams=seams)
    if any(not re.fullmatch("[LRTU]{64}", v) for v in obj.values()):
        raise ValueError("Enter all 64 choices for each axis: L, R, T (tie), U (unclear)")
    get(root / "panels.json", panels)
    return put(root / "answers.json", dict(panels=panels, **obj))


def reveal(root, commitment, ballot):
    votes = get(root / "answers.json", ballot)
    panels = get(root / "panels.json", votes["panels"])
    plan = get(root / "key.json", commitment)
    if panels["key"] != commitment or plan != schedule(plan["seed"]):
        raise ValueError("Allocation changed")
    for j in range(1, 17):
        name = f"panel_{j:02}.png"
        if digest((root / "panels" / name).read_bytes()) != panels["files"][name]:
            raise ValueError("Displayed images changed")
    result = {}
    for k, (a, b) in enumerate(PAIRS):
        summary = {}
        for axis in AXES:
            counts = dict.fromkeys((a, b, "tie", "unclear"), 0)
            identical = counts.copy()
            for t, vote, same in zip(plan["trials"], votes[axis], panels["same"], strict=True):
                if t["pair"] == k:
                    winner = CHOICES[vote] if vote in CHOICES else t[vote]
                    counts[winner] += 1
                    if same:
                        identical[winner] += 1
            summary[axis] = dict(all=counts, identical=identical)
        result[f"{b}-{a}"] = summary
    return dict(key=commitment, ballot=ballot, album=panels["album"], counts=result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    for name in ("prepare", "display", "record", "reveal"):
        p = sub.add_parser(name)
        p.add_argument("root", type=Path)
        if name == "prepare":
            p.add_argument("--seed", help="Only for reproducing an already unmasked review")
        if name in ("display", "reveal"):
            p.add_argument("commitment")
        if name == "display":
            p.add_argument("sample", type=Path)
            p.add_argument("manifest", type=Path)
        if name == "record":
            p.add_argument("panels")
            p.add_argument("expression")
            p.add_argument("seams")
        if name == "reveal":
            p.add_argument("ballot")
    args = vars(ap.parse_args())
    actions = dict(prepare=prepare, display=display, record=record, reveal=reveal)
    action = args.pop("action")
    answer = actions[action](**args)
    if action == "reveal":
        put(args["root"] / "result.json", answer)
        print(json.dumps(answer, indent=2))
    else:
        print(answer)
