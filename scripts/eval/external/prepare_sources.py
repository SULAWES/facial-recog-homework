"""Stage pinned inference-only upstream Python sources in a separate data-disk directory."""

import argparse
import ast
import hashlib
import urllib.request
from pathlib import Path

EMOTI = ("sb-ai-lab/EmotiEffLib", "8de2d590c5d6174cd6c381848db64da54daff46f")
FEAT = ("cosanlab/py-feat", "4ebb4ecade769d02e962d18c5e6704f01045d931")


def fetch(repo, name):
    url = f"https://raw.githubusercontent.com/{repo[0]}/{repo[1]}/{name}"
    with urllib.request.urlopen(url, timeout=60) as stream:
        return stream.read().decode()


def prepare(root):
    # Stage only official model modules. Avoid importing optional detection, identity,
    # plotting and training packages from the two upstream umbrella packages.
    sources = {}
    for file in ["facial_analysis.py", "engagement_classification_model.py", "utils.py"]:
        name = "emotiefflib/" + file
        sources[name] = fetch(EMOTI, name)
    for file in ["__init__.py", "model_v2.py", "heads_v26.py", "heads_v3.py", "inference.py"]:
        name = "feat/multitask/" + file
        sources[name] = fetch(FEAT, name)
    for file, symbol, imports in [
        (
            "image_operations",
            "extract_face_square_pad_torch",
            "import torch\nimport torch.nn.functional as F\n",
        ),
        ("blendshape_to_au", "DLIB68_FROM_MP478", ""),
    ]:
        name = f"feat/utils/{file}.py"
        source = fetch(FEAT, name)
        for node in ast.parse(source).body:
            if getattr(node, "name", None) == symbol or (
                isinstance(node, ast.AnnAssign) and node.target.id == symbol
            ):
                sources[name] = imports + ast.get_source_segment(source, node) + "\n"
                break
        else:
            raise ValueError(f"Missing upstream symbol {symbol}")
    for package in ("feat", "feat/utils", "emotiefflib"):
        sources[f"{package}/__init__.py"] = ""
    for repo, license_file in [(EMOTI, "LICENSE"), (FEAT, "LICENSE")]:
        sources[repo[0].split("/")[1] + ".LICENSE"] = fetch(repo, license_file)
    for name, contents in sources.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.read_text() != contents:
            raise ValueError(f"Existing different source: {path}")
        path.write_text(contents)
        print(hashlib.sha256(contents.encode()).hexdigest(), name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    prepare(parser.parse_args().destination)
