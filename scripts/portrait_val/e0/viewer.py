"""Create a local, unblinded inspection page after checking the offline export."""

import argparse
import hashlib
import json
from pathlib import Path

TEMPLATE = Path(__file__).with_name("inspection.html")


def verify(folder, expected):
    payload = (folder / "manifest.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Untrusted export manifest")
    manifest = json.loads(payload)
    for path, sha in manifest["sha256"].items():
        target = folder / path
        if (
            not target.resolve().is_relative_to(folder.resolve())
            or hashlib.sha256(target.read_bytes()).hexdigest() != sha
        ):
            raise ValueError(f"Wrong exported file {path}")
    return manifest


def page(data):
    if [r["group"] for r in data["cases"]] != ["random32"] * 32 + ["diagnostic20"] * 20:
        raise ValueError("Not the paired-case export")
    if len({r["index"] for r in data["cases"]}) != 52:
        raise ValueError("Repeated case")
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    template = TEMPLATE.read_text()
    if template.count("@@DATA@@") != 1:
        raise ValueError("Missing embedded data slot")
    return template.replace("@@DATA@@", raw).encode()


def build(folder, expected):
    manifest = verify(folder, expected)
    data = json.loads((folder / "cases.json").read_bytes())
    result = page(data)
    file = folder / "index.html"
    if not file.exists():
        with file.open("xb") as f:
            f.write(result)
    if file.read_bytes() != result:
        raise FileExistsError("Different page already present")
    print("Verified", len(manifest["sha256"]), "files. Page", hashlib.sha256(result).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("expected")
    args = parser.parse_args()
    build(args.folder, args.expected)
