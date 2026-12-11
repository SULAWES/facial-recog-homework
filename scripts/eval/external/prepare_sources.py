"""Stage pinned inference-only upstream Python sources in a separate data-disk directory."""

import argparse
import ast
import hashlib
import urllib.request
from pathlib import Path

EMOTI = ("sb-ai-lab/EmotiEffLib", "8de2d590c5d6174cd6c381848db64da54daff46f")
POSTER = ("Talented-Q/POSTER_V2", "18de5591c3fa0b7b22bb9fe2d61e7f813e6e3b08")
FEAT = ("cosanlab/py-feat", "4ebb4ecade769d02e962d18c5e6704f01045d931")


def fetch(repo, name):
    url = f"https://raw.githubusercontent.com/{repo[0]}/{repo[1]}/{name}"
    with urllib.request.urlopen(url, timeout=60) as stream:
        return stream.read().decode().replace("\r\n", "\n")


def prepare(root):
    # Stage only official model modules. Avoid importing optional detection, identity,
    # plotting and training packages from the two upstream umbrella packages.
    sources = {}
    for file in ("PosterV2_7cls.py", "ir50.py", "mobilefacenet.py", "vit_model.py"):
        source = fetch(POSTER, "models/" + file)
        if file == "PosterV2_7cls.py":
            # Port only the constructor's hard-coded Windows asset paths and unused profiler.
            source = source.replace("from thop import profile", "")
            cls = next(
                n for n in ast.parse(source).body if getattr(n, "name", "") == "pyramid_trans_expr2"
            )
            for node in ast.walk(cls):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for filename, arg in [
                        ("ir50.pth", "ir50_path"),
                        ("mobilefacenet_model_best.pth.tar", "landmark_path"),
                    ]:
                        if node.value.endswith(filename):
                            # Upstream paths are raw string literals.
                            source = source.replace("r'" + node.value + "'", arg)
            source = source.replace(
                "dims=[64, 128, 256], embed_dim=768):",
                "dims=[64, 128, 256], embed_dim=768, *, ir50_path, landmark_path):",
            )
        sources["poster_v2/" + file] = source
    main = fetch(POSTER, "main.py")
    recorders = [
        ast.get_source_segment(main, node)
        for node in ast.parse(main).body
        if isinstance(node, ast.ClassDef) and node.name in ("RecorderMeter1", "RecorderMeter")
    ]
    sources["poster_v2/recorders.py"] = (
        "import numpy as np\nimport matplotlib.pyplot as plt\n" + "\n\n".join(recorders) + "\n"
    )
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
    for package in ("feat", "feat/utils", "emotiefflib", "poster_v2"):
        sources[f"{package}/__init__.py"] = ""
    for repo, license_file in [(EMOTI, "LICENSE"), (FEAT, "LICENSE"), (POSTER, "LICENSE")]:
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
