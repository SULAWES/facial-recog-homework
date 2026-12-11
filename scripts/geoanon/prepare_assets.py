"""Fetch the pinned inference assets on the compute disk. Recheck every existing file."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FACE_ADAPTER = "6e313885188e05740a7c40e12c1b9015c748bf08"
STYLEGAN = "d72cc7d041b42ec8e806021a205ed9349f87c6a4"
FFHQ_URL = "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/ffhq.pkl"


def digest(path, expected):
    h = hashlib.sha256() if len(expected) == 64 else hashlib.sha1()
    if len(expected) == 40:  # Git blob ID published by the Hub for non-LFS metadata
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(job):
    url, path, expected = job
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if expected and digest(path, expected) != expected:
            raise ValueError(f"Asset checksum differs: {path}")
        return
    partial = path.with_suffix(path.suffix + ".part")
    subprocess.run(
        [
            "curl",
            "-fLsS",
            "--retry",
            "3",
            "--connect-timeout",
            "15",
            "--speed-time",
            "90",
            "--speed-limit",
            "1024",
            "-C",
            "-",
            url,
            "-o",
            str(partial),
        ],
        check=True,
    )
    if expected and digest(partial, expected) != expected:
        raise ValueError(f"Download checksum differs: {path}")
    partial.replace(path)
    print(f"Ready {path}", flush=True)


def checkout(repo, revision, path):
    if not path.exists():
        subprocess.run(["git", "clone", "--depth", "1", repo, str(path)], check=True)
    if (
        subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
        != revision
    ):
        subprocess.run(["git", "-C", path, "fetch", "--depth", "1", "origin", revision], check=True)
        subprocess.run(["git", "-C", path, "checkout", "--detach", revision], check=True)
    if subprocess.check_output(["git", "-C", path, "diff", "HEAD"]):
        raise ValueError(f"Modified upstream checkout: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/geoanon"))
    parser.add_argument("--hub", default="https://huggingface.co")
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(__file__).with_name("assets.json").read_text())
    jobs = [
        (f"{args.hub}/{v['repo']}/resolve/{v['revision']}/{name}", root / key / name, expected)
        for key, v in spec.items()
        for name, expected in v["files"].items()
    ]
    jobs.append(
        (
            FFHQ_URL,
            root / "ffhq.pkl",
            "a205a346e86a9ddaae702e118097d014b7b8bd719491396a162cca438f2f524c",
        )
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fetch, job) for job in jobs]
        checkout(
            "https://github.com/FaceAdapter/Face-Adapter.git", FACE_ADAPTER, root / "Face-Adapter"
        )
        checkout(
            "https://github.com/NVlabs/stylegan2-ada-pytorch.git",
            STYLEGAN,
            root / "stylegan2-ada-pytorch",
        )
        for f in futures:
            f.result()
    version = dict(
        lock=digest(Path(__file__).with_name("assets.json"), "0" * 64),
        ffhq_sha256=digest(root / "ffhq.pkl", "0" * 64),
        face_adapter=FACE_ADAPTER,
        stylegan=STYLEGAN,
        adapter=spec["adapter"]["revision"],
        vae=spec["vae"]["revision"],
    )
    tmp = root / "verified.tmp"
    tmp.write_text(json.dumps(version, indent=2) + "\n")
    tmp.replace(root / "verified.json")
    print("Verified", version)


if __name__ == "__main__":
    main()
