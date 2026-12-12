"""Fetch only the pinned upstream SimSwap files on the compute volume."""

import base64
import hashlib
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path("/root/autodl-tmp/portrait_swap224")


def verify(file, expected):
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Wrong SHA-256: {file}")


def fetch(lock, name, stream):
    source = name.startswith("official/")
    path = name.removeprefix("official/")
    url = lock["raw"] + path if source else lock["release"] + name
    curl = ["curl", "-fsSL", "--connect-timeout", "15", "--retry", "2"]
    try:
        subprocess.run(
            [*curl, "--max-time", "45" if source else "900", url], stdout=stream, check=True
        )
    except subprocess.CalledProcessError:
        if not source:
            raise
        # The GitHub raw host may time out. The same pinned blob is available via Contents.
        revision = lock["raw"].rstrip("/").split("/")[-1]
        api = f"https://api.github.com/repos/neuralchen/SimSwap/contents/{path}?ref={revision}"
        data = json.loads(subprocess.check_output([*curl, "--max-time", "45", api]))
        stream.seek(0)
        stream.truncate()
        stream.write(base64.b64decode(data["content"]))


def main():
    lock = json.loads(Path(__file__).with_name("swap_assets.json").read_text())
    ROOT.mkdir(exist_ok=True)
    for name, sha in lock["files"].items():
        dest = ROOT / name
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
                tmp = Path(folder) / "download"
                with tmp.open("xb") as stream:
                    if name == lock["generator"]:
                        archive = ROOT / "checkpoints.zip"
                        verify(archive, lock["files"][archive.name])
                        with zipfile.ZipFile(archive) as z, z.open(name) as data:
                            shutil.copyfileobj(data, stream)
                    else:
                        fetch(lock, name, stream)
                verify(tmp, sha)
                dest.hardlink_to(tmp)
        verify(dest, sha)
        print("checked", name)


if __name__ == "__main__":
    main()
