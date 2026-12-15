"""Local, non-blind case evidence. No identity features, paths to subjects, or review key."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ..anon import contract as c
from ..protocol import check, digest, read, write
from . import archive as a
from . import files, report

ARTIFACTS = (
    "source",
    "target",
    "raw",
    "native_mask",
    "network",
    "projected",
    "projected_mask",
    "valid",
    "alpha",
    "mix",
    "direct_detail",
    "final",
)
FOCUS = ("GAZE", "GAZE", "PROFILE", "EYELID", "SMILE")
BALLOT = "734a1a4fa8089a3735adf84819a7f6752a7db5c35a5c84fb20fab3953f58c760"
REVIEW = "63891f70bcbf77f1243a411fd52847a09d7c9191e7588c3120fead341519e01e"


def witness(root):
    check(root / "ballots/model01.json", BALLOT)
    path = root / "reviews/ai/model01/results.json"
    check(path, REVIEW)
    review = read(path)
    token = read(root / "gallery/completion.json")["album"]
    if review["kind"] != "ai" or review["answers"] != BALLOT or review["album"] != token:
        raise ValueError("Not the locked AI review of this gallery")
    return review


def contact(folder):
    # Only the five pre-specified cases. All three views at the same scale.
    result = Image.new("RGB", (3 * 256 + 2 * 6 + 36, 5 * 286 + 48), "#171b20")
    draw = ImageDraw.Draw(result)
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=13)
    for col, txt in enumerate(("Original", "D+", "E0")):
        draw.text((18 + col * 262, 16), txt, fill="#fbfbf9", font=font)
    for row, (i, topic) in enumerate(zip(a.FOCUS, FOCUS, strict=True)):
        y = 44 + row * 286
        draw.text(
            (18, y), f"#{i:03}     {topic}      /      {a.group(i)}", font=small, fill="#b8e9d7"
        )
        for j, k in enumerate(("source", "Dplus", "final")):
            path = folder / "png" / f"{i:03}" / (k + ".png")
            if path.is_file():
                with Image.open(path) as im:
                    result.paste(im, (18 + j * 262, y + 22))
            else:
                draw.text((18 + j * 262, y + 30), "Unavailable", font=font)
    with (folder / "focus.png").open("xb") as f:
        result.save(f, format="PNG")


def original_files(d, out, t, r):
    d.mkdir(parents=True)
    for k in ARTIFACTS:
        fn = k + ".png"
        if fn not in t["files"]:
            if t["ok"]:
                raise ValueError("Incomplete image set")
            continue
        with (d / fn).open("xb") as f:
            f.write(a.checked(out / d.name / fn, t["files"][fn]))
    with (d / "Dplus.png").open("xb") as f:
        f.write(a.checked(Path(r["Dplus"]["png"]), r["Dplus"]["sha256"]))
    check(r["partner_png"], r["partner_sha"])
    with Image.open(r["partner_png"]) as im:
        thumb = im.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
        if a.fingerprint(thumb.tobytes()) != r["rgb"]["partner"]:
            raise ValueError("Wrong partner thumbnail")
        with (d / "partner.png").open("xb") as f:
            thumb.save(f, format="PNG")


def build(name):
    root, out = files.folders(name)
    evaluation, manifest, data, items, refs = report.load(name)
    final = read(evaluation / "completion.json")
    if final["frozen"] != manifest["frozen"]:
        raise ValueError("Different evaluation")
    for fn, sha in final["sha256"].items():
        check(evaluation / fn, sha)
    review = witness(root)
    answers = {r["index"]: {k: r[k] for k in ("natural", "motion", "note")} for r in review["rows"]}
    folder = c.local(root / "inspection")
    folder.mkdir()
    case_data = report.detail(data, report.events(data), items, refs)
    for case, t, (r, _) in zip(case_data, items, refs, strict=True):
        i = r["index"]
        original_files(folder / "png" / f"{i:03}", out, t, r)
        case.update(ai=answers[i], clipped=t.get("stats", {}).get("clipped_samples"))
    result = read(evaluation / "results.json")
    write(
        folder / "cases.json",
        dict(
            threshold=result["threshold"],
            groups=result["groups"],
            ai=review["totals"],
            counts=dict(human=0, ai=1),
            focus=a.FOCUS,
            cases=case_data,
        ),
    )
    contact(folder)
    hashes = {
        str(x.relative_to(folder)): digest(x) for x in sorted(folder.rglob("*")) if x.is_file()
    }
    write(
        folder / "manifest.json",
        dict(
            frozen=manifest["frozen"],
            evaluation=digest(evaluation / "completion.json"),
            review=REVIEW,
            code=digest(__file__),
            sha256=hashes,
        ),
    )
    print("export", digest(folder / "manifest.json"), len(hashes))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=c.name)
    build(cli.parse_args().run)
