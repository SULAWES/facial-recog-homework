"""Counterbalanced on-host inspection. No file or result from here is an inference input."""

import argparse
import base64
import hashlib
import io
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from PIL import Image

from ..anon import contract as c
from ..protocol import check, digest, read, write
from . import visual_check as qc

SEED = 20261216
TEMPLATE = Path(__file__).with_suffix(".html")
PROMPT = """只判断合成图的动作和画面质量。左列 R 为原图，另两列 A 与 B 是候选图，可能相同。
每列上中下分别为完整画面、眼部、嘴部。忽略人物长相本身的差别，不识别人或推断个人属性。
第一题，哪一列更接近 R 的眉眼动作、视线、嘴形和表情？
第二题，哪一列显得更自然，五官重影、眼球异常、镜片破损、边界和明暗断层等瑕疵更少？
每题只选 A、B、T、U 中一个字母。A 或 B 表示该列明显更好，T 表示无明显差别，U 表示无法判断。
两列相同时选 T。只按题序输出两个字母，中间用空格分开，不要解释。"""
README = """请在受控环境打开 questions.html。图像全部内嵌，无需联网。
共 80 题，先独立判断动作和画面质量，允许持平和无法判断。可点击图片放大。
未答完时可下载进度文件，下次打开页面后载入。进度文件只含题号对应的选择和问卷摘要。
全部答完后先保存答卷，最后再载入 key.json 解读汇总。请勿提前查看密钥文件。
请勿公开含人脸的文件。此处没有填好的人工评价，也没有在浏览器上传任何数据。
"""


def design(meta):
    """32 sources x 2 comparisons + eight identical and eight reference controls."""
    sample = meta["groups"]["全量随机 32"]
    ordered = meta["groups"]["完整 Val"]
    np.testing.assert_array_equal(
        [meta["rows"][str(i)]["v"] for i in ordered], np.arange(2604)
    )
    if sample != np.array(ordered)[np.random.default_rng(42).choice(2604, 32, False)].tolist():
        raise ValueError("Mismatched random sample")
    methods = meta["audit"]
    if len(set(["Original", "Dplus", *methods])) != 4 or len(methods) != 2:
        raise ValueError("Need two distinct output methods")
    rng = np.random.default_rng(SEED)
    ids = rng.permutation(sample).tolist()
    extra = rng.choice([i for i in ordered if i not in sample], 16, False).tolist()
    ahead = rng.permutation([0, 1] * 16)
    flips = {m: rng.permutation([0, 1] * 16) for m in methods}
    rounds = [[], []]

    def put(group, i, other, flip):
        pair = ["Dplus", other]
        rounds[group].append([i, *pair[::(-1 if flip else 1)]])

    for j, i in enumerate(ids):
        for k in range(2):
            arm = methods[(k + ahead[j]) % 2]
            put(k, i, arm, flips[arm][j])
    for k in range(2):
        for j, i in enumerate(extra[8 * k:8 * k + 8]):
            pair = ["Dplus", "Original" if j < 4 else "Dplus"]
            position = int(rng.integers(0, len(rounds[k]) + 1))
            rounds[k].insert(position, [i, *pair[::(-1 if j % 2 else 1)]])
    return rounds[0] + rounds[1]


def label(job):
    _, a, b = job
    if a == b == "Dplus":
        return ["Equal", False]
    if (a == "Dplus") == (b == "Dplus"):
        raise ValueError("Invalid comparison")
    return [b if a == "Dplus" else a, a != "Dplus"]


def parse(raw, swap):
    match = re.fullmatch(r"\s*([ABTU])\s*[,，]?\s*([ABTU])\s*", raw)
    if not match:
        return None
    choices = "".join(match.groups())
    return choices.translate(str.maketrans("AB", "BA")) if swap else choices


def counts(tasks, answers):
    output = {}
    for job, (normal, reversed_) in zip(tasks, answers, strict=True):
        name, left = label(job)
        table = output.setdefault(name, dict(motion=Counter(), natural=Counter()))
        for i, field in enumerate(("motion", "natural")):
            if normal is None or reversed_ is None:
                value = "invalid"
            elif normal[i] != reversed_[i]:
                value = "unstable"
            elif normal[i] in ("T", "U"):
                value = "tie" if normal[i] == "T" else "unclear"
            elif name == "Equal":
                value = "false_preference"
            else:
                value = "other" if (normal[i] == "A") == left else "baseline"
            table[field][value] += 1
    return output


def pack(root, archive, meta, jobs, token):
    encoded = []
    for job in jobs:
        row, images = qc.views(archive, meta, job)
        board = qc.board(row, images, False)
        buf = io.BytesIO()
        board.save(buf, format="WEBP", lossless=True, method=1)
        with Image.open(buf) as decoded:
            if board.tobytes() != decoded.convert("RGB").tobytes():
                raise ValueError("Review board changed")
        encoded.append("data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode())
    payload = json.dumps(dict(id=token, images=encoded), separators=(",", ":"))
    template = TEMPLATE.read_text()
    if template.count("@@TRIALS@@") != 1:
        raise ValueError("Wrong questionnaire template")
    out = root / "questions.html"
    out.write_text(template.replace("@@TRIALS@@", payload))
    write(root / "key.json", dict(id=token, key=[label(j) for j in jobs]))
    (root / "README.txt").write_text(README)
    target = root / "paired.zip"
    members = ["questions.html", "key.json", "README.txt"]
    with ZipFile(target, "x", compression=ZIP_STORED) as z:
        for f in members:
            z.write(root / f, f)
    with ZipFile(target) as z:
        if (z.namelist() != members or z.testzip()
                or any(hashlib.sha256(z.read(f)).hexdigest() != digest(root / f) for f in members)):
            raise ValueError("Damaged questionnaire")
    write(root / "complete.json", dict(
        plan=token, export=digest(target), html=digest(out), template=digest(TEMPLATE),
        key=digest(root / "key.json"), n=len(jobs),
    ))
    print(len(jobs), target.stat().st_size, digest(target))


def run(args):
    start = time.perf_counter()
    os.umask(0o077)
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1", TOKENIZERS_PARALLELISM="false",
    )
    sys.addaudithook(qc.block_network)
    dest = c.local(c.BASE / args.name)
    album = c.local(c.BASE / args.album)
    seal = read(c.local(album / "complete.json"))
    check(album / "SHA256SUMS", seal["hashes"])
    files = dict(line.split()[::-1] for line in (album / "SHA256SUMS").read_text().splitlines())
    full = c.local(album / "complete.zip")
    check(full, files[full.name])
    dest.mkdir(exist_ok=False)
    with ZipFile(full) as archive:
        meta = qc.metadata(archive, seal)
        jobs = design(meta)
        plan = dict(
            seed=SEED, album=files[full.name], jobs=jobs, code=digest(__file__),
            boards=digest(qc.__file__), model=qc.MANIFEST, instruction=PROMPT,
        )
        if args.stage == "pack":
            write(dest / "plan.json", plan)
            pack(dest, archive, meta, jobs, digest(dest / "plan.json"))
            return
        parent = c.local(c.BASE / args.parent)
        token = read(parent / "complete.json")["plan"]
        check(parent / "plan.json", token)
        if read(parent / "plan.json") != plan:
            raise ValueError("Changed review design")
        root = c.local(c.DATA / "dpp_vqa_8b")
        qc.verify_model(root)
        inspect = qc.predictor(root, task=PROMPT)
        import torch

        if args.stage == "smoke":
            jobs = [next(j for j in jobs if label(j)[0] == name)
                    for name in [*meta["audit"], "Equal", "Original"]]
        answers = []
        for job in jobs:
            row, images = qc.views(archive, meta, job)
            answers.append([
                parse(inspect(qc.board(row, images, swap), False), swap) for swap in (False, True)
            ])
            if not len(answers) % 16:
                print("Compared", len(answers), "of", len(jobs))
        write(dest / "responses.json", dict(jobs=jobs, answers=answers))
        summary = dict(
            n=len(jobs), pairs=counts(jobs, answers), plan=token,
            responses=digest(dest / "responses.json"), seconds=time.perf_counter() - start,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        write(dest / "complete.json", summary)
        print(summary)
        if args.stage == "smoke" and any(None in a for a in answers):
            raise ValueError("Unrecognized preference output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pack", "smoke", "compare"])
    parser.add_argument("name", type=c.name)
    parser.add_argument("--album", type=c.name, default="dpp_album")
    parser.add_argument("--parent", type=c.name, default="dpp_blind")
    run(parser.parse_args())
