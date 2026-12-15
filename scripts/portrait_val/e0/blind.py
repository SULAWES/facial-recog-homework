"""Build and score a standalone, name-masked paired review. No metric access."""

import argparse
import base64
import hmac
import io
import json
import re
import secrets
from pathlib import Path

from PIL import Image, ImageDraw

from . import archive as a

AXES = ("natural", "motion")
OPTIONS = ("L", "R", "T", "U")
SCHEMA = "pair-1"
TEMPLATE = Path(__file__).with_name("blind.html")
GROUPS = ("random32", "diagnostic20")
PANELS = rb'<script type="application/octet-stream" id="p(\d+)">([^<]+)</script>'


def put(path, obj):
    raw = (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False) + "\n"
    ).encode()
    with path.open("xb") as f:
        f.write(raw)
    return a.fingerprint(raw)


def schedule(ids, seed):
    if (
        len(set(ids)) != 52
        or len(ids) != 52
        or ids[:32] != a.RANDOM
        or not re.fullmatch("[a-f0-9]{64}", seed)
    ):
        raise ValueError("Expected the fixed 32+20 and a secret seed")

    def order(group, tag):
        return sorted(
            group, key=lambda i: hmac.digest(bytes.fromhex(seed), f"{tag}/{i}".encode(), "sha256")
        )

    left = set(order(ids[:32], "side")[:16] + order(ids[32:], "side")[:10])
    trials = []
    for t, i in enumerate(order(ids, "order"), 1):
        lhs, rhs = ("E0", "Dplus") if i in left else ("Dplus", "E0")
        trials.append(dict(trial=t, index=i, group=a.group(i), L=lhs, R=rhs))
    return dict(seed=seed, trials=trials)


def strip(source, left, right):
    """Equal encoding and resolution. Drop all metadata. Verify exact RGB round-trip."""
    sheet = Image.new("RGB", (768, 256), "#293035")
    for j, img in enumerate((left, source, right)):
        if img is None:
            if j == 1:
                raise ValueError("Missing reference")
            pen = ImageDraw.Draw(sheet)
            pen.text((256 * j + 128, 128), "Unavailable", anchor="mm", fill="#ffffff")
        else:
            if img.mode != "RGB" or img.size != (256, 256):
                raise ValueError("Wrong panel shape")
            sheet.paste(img, (j * 256, 0))
    data = io.BytesIO()
    sheet.save(data, format="WEBP", lossless=True, method=4)
    with Image.open(io.BytesIO(data.getvalue())) as rebuilt:
        if rebuilt.mode != "RGB" or rebuilt.tobytes() != sheet.tobytes():
            raise ValueError("Lossy review panel")
    return data.getvalue()


def render_html(token, panels):
    if not re.fullmatch("[0-9a-f]{64}", token) or len(panels) != 52:
        raise ValueError("Invalid review inputs")
    scripts = "".join(
        f'<script type="application/octet-stream" id="p{i}">'
        + base64.b64encode(raw).decode()
        + "</script>\n"
        for i, raw in enumerate(panels, 1)
    )
    doc = TEMPLATE.read_text()
    if doc.count("@@ALBUM@@") != 1 or doc.count("@@PANELS@@") != 1:
        raise ValueError("Invalid template")
    return doc.replace("@@ALBUM@@", token).replace("@@PANELS@@", scripts).encode()


def unpack(raw):
    panels = re.findall(PANELS, raw)
    if [int(k) for k, _ in panels] != list(range(1, 53)):
        raise ValueError("Missing or repeated trial")
    return [base64.b64decode(b, validate=True) for _, b in panels]


def rgb(path):
    if path is None:
        return None
    with Image.open(path) as im:
        if im.mode != "RGB" or im.size != (256, 256):
            raise ValueError("Unexpected review image")
        return im.copy()


def make(name):
    from ..protocol import digest
    from . import files

    root, out = files.folders(name)
    _, items, refs = files.verified(name)
    by_id = {t["index"]: (t, row) for t, (row, _) in zip(items, refs, strict=True)}
    public, private = root / "gallery", root / "private"
    seal = digest(root / "frozen.json")
    if (private / "key.json").exists():
        key = json.loads((private / "key.json").read_bytes())
        if key != dict(**schedule(list(by_id), key["seed"]), frozen=seal):
            raise ValueError("Different schedule")
        token = digest(private / "key.json")
    else:
        private.mkdir(mode=0o700)
        key = dict(**schedule(list(by_id), secrets.token_hex(32)), frozen=seal)
        token = put(private / "key.json", key)
    panels = []
    for r in key["trials"]:
        i = r["index"]
        t, row = by_id[i]
        d = out / f"{i:03}"
        candidates = {
            "E0": rgb(d / "final.png") if t["ok"] else None,
            "Dplus": rgb(row["Dplus"]["png"]),
        }
        panels.append(strip(rgb(d / "source.png"), candidates[r["L"]], candidates[r["R"]]))
    raw = render_html(token, panels)
    if unpack(raw) != panels:
        raise ValueError("Review rendering changed strips")
    public.mkdir(mode=0o700)
    with (public / "blind.html").open("xb") as f:
        f.write(raw)
    stamp = dict(
        schema=SCHEMA, album=token, n=52, axes=list(AXES), sha256=digest(public / "blind.html")
    )
    print("gallery", put(public / "completion.json", stamp), stamp)


def validate(ballot, album, kind):
    if (
        kind not in ("ai", "human")
        or ballot.get("kind") != kind
        or ballot.get("schema") != SCHEMA
        or ballot.get("album") != album
        or set(ballot) != {"kind", "schema", "album", "answers"}
        or len(ballot["answers"]) != 52
    ):
        raise ValueError("Wrong ballot kind, size or album")
    for j, v in enumerate(ballot["answers"], 1):
        if (
            set(v) != {"trial", "natural", "motion", "note"}
            or type(v["trial"]) is not int
            or v["trial"] != j
            or any(v[k] not in OPTIONS for k in AXES)
            or not isinstance(v["note"], str)
            or len(v["note"]) > 600
        ):
            raise ValueError(f"Incomplete or invalid response {j}")


def pack(gallery, path, kind, dest):
    """Standalone ballot lock. No need for the decoder, original ids or the server."""
    meta = json.loads((gallery / "completion.json").read_bytes())
    a.checked(gallery / "blind.html", meta["sha256"])
    ballot = json.loads(path.read_bytes())
    validate(ballot, meta["album"], kind)
    print("ballot", put(dest, ballot))


def decode(key, ballot):
    rows = []
    for k, v in zip(key["trials"], ballot["answers"], strict=True):
        if v["trial"] != k["trial"]:
            raise ValueError("Trial order mismatch")
        result = {axis: k.get(v[axis], v[axis]) for axis in AXES}
        rows.append(
            dict(index=k["index"], group=k["group"], trial=k["trial"], note=v["note"], **result)
        )
    totals = {}
    for group in GROUPS:
        subset = [r for r in rows if r["group"] == group]
        totals[group] = {
            ax: {k: sum(v[ax] == k for v in subset) for k in ("Dplus", "E0", "T", "U")}
            for ax in AXES
        }
    return dict(kind=ballot["kind"], totals=totals, rows=rows)


def reveal(name, path, sha, kind, slug):
    """Require the completed, externally hashed answer sheet before reading the key."""
    from ..anon import contract as c
    from ..protocol import digest
    from . import files

    root, _ = files.folders(name)
    gallery = root / "gallery"
    meta = json.loads((gallery / "completion.json").read_bytes())
    ballot = json.loads(a.checked(path, sha))
    validate(ballot, meta["album"], kind)
    a.checked(gallery / "blind.html", meta["sha256"])
    key = json.loads(a.checked(root / "private/key.json", meta["album"]))
    if key != dict(**schedule(list(a.tiles()), key["seed"]), frozen=digest(root / "frozen.json")):
        raise ValueError("Changed gallery key")
    payload = decode(key, ballot)
    result = root / "reviews" / kind / c.name(slug)
    result.mkdir(parents=True)
    sig = put(result / "results.json", dict(answers=sha, album=meta["album"], **payload))
    print("review", sig, kind, payload["totals"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("make").add_argument("run")
    p = commands.add_parser("lock")
    p.add_argument("gallery", type=Path)
    p.add_argument("dest", type=Path)
    q = commands.add_parser("reveal")
    q.add_argument("run")
    q.add_argument("sha")
    q.add_argument("slug")
    for op in (p, q):
        op.add_argument("kind", choices=["ai", "human"])
        op.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.action == "lock":
        pack(args.gallery, args.path, args.kind, args.dest)
        return
    from ..anon import contract as c

    c.protect()
    if args.action == "make":
        make(args.run)
    else:
        reveal(args.run, args.path, args.sha, args.kind, args.slug)


if __name__ == "__main__":
    main()
