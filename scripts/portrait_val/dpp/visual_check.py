"""On-host inspection of the sealed lossless album. Never used to rank or score images."""

import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont

from ..anon import contract as c
from ..protocol import check, digest, read, write

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
REVISION = "1610d9f98460d59272cd9963efdf92f0cd3c8dc9"
MANIFEST = "15cfc87a019387f685b5c2cc091061a40fe6205fa9ea4c2adaa65029288e859a"
CODES = ("closure", "gaze", "iris", "lens", "lips", "double", "seam", "occlusion")
TOPICS = (
    "侧视候选", "单眼闭合与不对称", "眯眼", "挑眉与眉形不对称", "噘嘴与收唇",
    "大张嘴", "大侧脸", "眼镜与镜片", "遮挡与发际线",
    "愤怒 · 原图主类", "恐惧 · 原图主类", "厌恶 · 原图主类", "惊讶 · 原图主类",
)
TASK = """只检查图像合成和动作，忽略人物本身的长相差别。不要识别人物或做个人推断。
左列 R 是参照图，中列 A 和右列 B 是待检查图。有的列完全相同。
每列自上而下是全图、眼部放大和嘴部放大。请逐列看清后分别与 R 比较。
检查下面八项是否存在明显问题，顺序固定。
1 原图闭眼变成睁眼、睁眼变闭眼、单眼动作明显丢失。
2 水平或上下视线明显改变。
3 眼球、瞳孔缺失、错位或形状异常。
4 眼镜后面本应看得见的眼睛变成皮肤、镜框碎裂。原图无眼镜记0。
5 嘴的张合、抿嘴、嘴角方向明显偏离。
6 出现多余的眼睛、嘴唇、双鼻等重影。
7 面部边沿或发际线显著断层、颜色突变。
8 原图中覆盖脸的头发或手指等被明显破坏。原图没有遮挡记0。
每项用一位数字表示。0 没有明显问题，1 有明确可见的问题，2 看不清、无法判断。
只输出两行，每行列名后加空格和连续八个数字，依次是 A 和 B。不要解释。"""
LAYER = """
本次包含未贴回的中间图。只比较眼睛、嘴和五官，忽略外轮廓和遮挡，末两位固定填2。
不要求中间图保留眼镜，只有实际可见的眼睛被皮肤覆盖时标记镜片问题。"""
TAG = '<script id="manifest" type="application/json">'


def block_network(event, args):
    if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo"):
        raise PermissionError("Offline inspection only")


def verify_model(root):
    """Only the pinned tokenizer, config and safetensors. No repository Python."""
    root = c.local(root)
    record = root / "complete.json"
    check(c.local(record), MANIFEST)
    meta = read(record)
    if meta["model"] != MODEL or meta["revision"] != REVISION:
        raise ValueError("Wrong model")
    files = meta["files"]
    if {p.name for p in root.iterdir()} != {"complete.json", *files}:
        raise ValueError("Unexpected files in checkpoint")
    for name, item in files.items():
        path = c.local(root / name)
        if path.stat().st_size != item["size"]:
            raise ValueError("Incorrect asset size")
        check(path, item["sha256"])


def metadata(archive, seal):
    blob = archive.read("index.html")
    if hashlib.sha256(blob).hexdigest() != seal["index"]:
        raise ValueError("Wrong album index")
    data = json.loads(blob.decode().split(TAG)[1].split("</script>")[0])
    if len(data["rows"]) != 2604 or data["names"][:2] != ["Original", "Dplus"]:
        raise ValueError("Missing full album or historical baseline")
    return data


def plan(meta, smoke):
    groups = meta["groups"]
    special, random = groups["历史七例"], groups["全量随机 32"]
    if len(special) != 7 or len(random) != 32:
        raise ValueError("Unexpected audit sample")
    ids = dict.fromkeys([*special, *random, *(j for k in TOPICS for j in groups[k][:2])])
    tasks = [(j, "Dplus", arm) for j in ids for arm in meta["audit"]]
    before = [(j, "layer", arm) for j in special for arm in meta["audit"]]
    null = [(j, "Original", "Original") for j in random[:8]]
    if smoke:
        return [tasks[0], before[0], null[0]]
    risk = [(int(j), "gap", k) for j, row in meta["rows"].items()
            for k in range(len(row.get("proof", [])))]
    return [*tasks, *before, *null, *risk]


def tile(archive, folder, number, col, row=0):
    if not (0 <= number < 2604 and col >= 0 and row >= 0):
        raise ValueError("Invalid case or column")
    with Image.open(io.BytesIO(archive.read(f"{folder}/{number:04}.webp"))) as f:
        x, y = col * 256, row * 256
        if f.format != "WEBP" or x + 256 > f.width or y + 256 > f.height:
            raise ValueError("Incorrect tile")
        return f.crop((x, y, x + 256, y + 256)).convert("RGB")


def views(archive, meta, job):
    index, a, b = job
    row = meta["rows"][str(index)]

    def get(arm):
        if arm == "layer":
            return tile(archive, "detail", row["v"], 0, meta["audit"].index(b))
        return tile(archive, "images", row["v"], meta["names"].index(arm))

    if a == "gap":
        if not 0 <= b < len(row["proof"]):
            raise ValueError("Missing risk record")
        at = len(meta["audit"]) + b
        return row, [get("Original"), *(tile(archive, "detail", row["v"], i, at)
                                       for i in (0, 3))]
    return row, [get(k) for k in ("Original", a, b)]


def board(row, images, reverse):
    """Show all crops at the reference coordinates. Never persist this composite."""
    out = Image.new("RGB", (960, 672), "#172021")
    pen = ImageDraw.Draw(out)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 19)
    order = [0, 2, 1] if reverse else [0, 1, 2]
    for j, i in enumerate(order):
        x = j * 320
        src = images[i]
        pen.text((x + 152, 2), "RAB"[j], font=font, fill="white")
        for k, pos, height in ((None, 28, 316), ("eyes", 350, 132), ("mouth", 488, 176)):
            im = src
            if k:
                left, top, w, h = row[k]
                if not (0 <= left < left + w <= 256 and 0 <= top < top + h <= 256):
                    raise ValueError("Bad zoom")
                im = src.crop((left, top, left + w, top + h))
            scale = min(316 / im.width, height / im.height)
            w, h = round(im.width * scale), round(im.height * scale)
            out.paste(im.resize((w, h), Image.Resampling.LANCZOS), (x + (320 - w) // 2, pos))
    return out


def parse(text, reverse):
    groups = re.fullmatch(r"\s*A[：:\s]+([012]{8})\s+B[：:\s]+([012]{8})\s*", text)
    if groups is None:
        return None
    pair = list(groups.groups())
    return pair[::-1] if reverse else pair


def stable(first, second, layer=False):
    if first is None or second is None:
        return None
    result = []
    for a, b in zip(first, second, strict=True):
        n = 6 if layer else len(CODES)
        result.append([k for k, x, y in zip(CODES, a, b, strict=True)
                       if x == y == "1" and k in CODES[:n]])
    return result


def predictor(root, *, task=TASK):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(
        str(root), trust_remote_code=False, local_files_only=True, use_fast=True,
    )
    net = Qwen3VLForConditionalGeneration.from_pretrained(
        str(root), local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0},
    ).eval()

    @torch.inference_mode()
    def inspect(im, layer):
        content = [{"type": "image"}, {"type": "text", "text": task + (LAYER if layer else "")}]
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
        )
        x = processor(text=[prompt], images=[im], return_tensors="pt").to("cuda")
        out = net.generate(**x, max_new_tokens=60, do_sample=False, use_cache=True)
        return processor.decode(out[0, x.input_ids.shape[-1]:], skip_special_tokens=True)

    return inspect


def build(args):
    os.umask(0o077)
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1", TOKENIZERS_PARALLELISM="false",
    )
    sys.addaudithook(block_network)
    import torch
    import transformers

    start = time.perf_counter()
    root = c.local(c.DATA / args.model)
    verify_model(root)
    album = c.local(c.BASE / args.album)
    seal = read(c.local(album / "complete.json"))
    check(album / "SHA256SUMS", seal["hashes"])
    files = dict(line.split()[::-1] for line in (album / "SHA256SUMS").read_text().splitlines())
    full = c.local(album / "complete.zip")
    check(full, files[full.name])
    dest = c.local(c.BASE / args.name)
    dest.mkdir(exist_ok=False)
    with ZipFile(full) as archive:
        meta = metadata(archive, seal)
        todo = plan(meta, args.smoke)
        path = dest / "plan.json"
        write(path, dict(
            tasks=todo, version=transformers.__version__, torch=str(torch.__version__),
            model=MANIFEST, album=files[full.name], order=list(CODES), code=digest(__file__),
        ))
        inspect = predictor(root)
        results = []
        for job in todo:
            row, images = views(archive, meta, job)
            layer = job[1] in {"layer", "gap"}
            pair = [parse(inspect(board(row, images, side), layer), side) for side in (False, True)]
            results.append(dict(job=job, votes=pair, flags=stable(*pair, layer)))
            if len(results) % 16 == 0:
                print("Checked", len(results), len(todo), round(time.perf_counter() - start, 2))
    valid = sum(v["flags"] is not None for v in results)
    write(dest / "flags.json", results)
    summary = dict(
        n=len(results), valid=valid, seconds=time.perf_counter() - start,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        plan=digest(path), flags=digest(dest / "flags.json"),
    )
    write(dest / "complete.json", summary)
    print(summary)
    if args.smoke and valid != len(results):
        raise ValueError("Check structured output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    parser.add_argument("--model", type=c.name, default="dpp_vqa_8b")
    parser.add_argument("--album", type=c.name, default="dpp_album")
    parser.add_argument("--smoke", action="store_true")
    build(parser.parse_args())
