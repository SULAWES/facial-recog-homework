"""On-host visual audit, one question per pass and both column orders in a batch."""

import argparse
import os
import sys
import time
from zipfile import ZipFile

from ..anon import contract as c
from ..protocol import check, digest, read, write
from . import visual_check as qc

QUESTION = """只检查图像合成和动作，忽略人物本身的长相差别。不要识别人物或做个人推断。
左列 R 是参照图，中列 A 和右列 B 是待检查图。有的列完全相同。
每列由上至下为全图、眼部放大和嘴部放大。分别将 A、B 与 R 比较。
只判断这一项是否存在明显问题。
{criterion}
{layer}0 表示没有明显问题，1 表示有明确可见的问题，2 表示看不清、无法判断。
依次回答 A、B。只输出两个数字，中间一个空格，不要解释。"""
LAYER = "本次包含贴回前的图。忽略外轮廓和遮挡。镜片只看眼睛是否被皮肤覆盖。\n"


def questions(layer):
    lines = qc.TASK.splitlines()
    prompts = []
    for i in range(1, 7 if layer else 9):
        (item,) = [s for s in lines if s.startswith(f"{i} ")]
        prompts.append(QUESTION.format(criterion=item[2:], layer=LAYER if layer else ""))
    return prompts


def tokens(tokenizer):
    """Constrain only answer syntax. The model decides both digits, including uncertainty."""
    def single(s):
        (v,) = tokenizer.encode(s, add_special_tokens=False)
        if tokenizer.decode([v]) != s:
            raise ValueError("Answer token did not round trip")
        return v

    digits = [single(s) for s in "012"]
    space = [single(" ")]
    if len(set(digits + space)) != 4:
        raise ValueError("Ambiguous tokens")
    return digits, space, digits


def digits(part, choices):
    if len(part) != 2 or any(len(t) != 3 for t in part):
        raise ValueError("Bad reply shape")
    for seq in part:
        if any(y not in allowed for y, allowed in zip(seq, choices, strict=True)):
            raise ValueError("Constrained generation failed")
    return [str(choices[0].index(a)) + str(choices[2].index(b)) for a, _, b in part]


def votes(pairs, layer):
    """For every item, the first reply is A B, the other one is B A."""
    width = 6 if layer else 8
    if len(pairs) != width or any(len(p) != 2 for p in pairs):
        raise ValueError("Wrong number of items")
    result = []
    for side in (0, 1):
        columns = list(zip(*(v[side] for v in pairs), strict=True))
        if len(columns) != 2:
            raise ValueError("Expected two digits")
        a, b = ("".join(t).ljust(8, "2") for t in columns)
        result.append(qc.parse(f"A {a}\nB {b}", bool(side)))
    return result


def predictor(root):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(
        str(root), trust_remote_code=False, local_files_only=True, use_fast=True,
    )
    net = Qwen3VLForConditionalGeneration.from_pretrained(
        str(root), local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0},
    ).eval()
    choices = tokens(processor.tokenizer)

    @torch.inference_mode()
    def inspect(boards, layer):
        if len(boards) != 2 or boards[0].size != boards[1].size:
            raise ValueError("Expected the same sheet in two orders")
        replies = []
        for task in questions(layer):
            content = [{"type": "image"}, {"type": "text", "text": task}]
            prompt = processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
            )
            x = processor(text=[prompt] * 2, images=boards, return_tensors="pt").to("cuda")
            start = x.input_ids.shape[-1]
            out = net.generate(
                **x, max_new_tokens=3, do_sample=False, use_cache=True,
                prefix_allowed_tokens_fn=lambda i, y, n=start: choices[y.shape[0] - n],
            )
            replies.append(digits(out[:, start:].tolist(), choices))
        return votes(replies, layer)
    return inspect


def run(name, gallery, smoke):
    os.umask(0o077)
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1", TOKENIZERS_PARALLELISM="false",
    )
    sys.addaudithook(qc.block_network)
    import torch
    import transformers

    tick = time.perf_counter()
    root = c.local(c.DATA / "dpp_vqa_8b")
    qc.verify_model(root)
    album = c.local(c.BASE / gallery)
    seal = read(album / "complete.json")
    check(album / "SHA256SUMS", seal["hashes"])
    files = dict(line.split()[::-1] for line in (album / "SHA256SUMS").read_text().splitlines())
    full = c.local(album / "complete.zip")
    check(full, files[full.name])
    dest = c.local(c.BASE / name)
    dest.mkdir(exist_ok=False)
    with ZipFile(full) as archive:
        meta = qc.metadata(archive, seal)
        todo = qc.plan(meta, smoke)
        path = dest / "plan.json"
        write(path, dict(
            tasks=todo, torch=str(torch.__version__), version=transformers.__version__,
            album=files[full.name], model=qc.MANIFEST, order=list(qc.CODES),
            code=digest(qc.__file__), fields=digest(__file__), smoke=smoke,
            prompts=[questions(layer) for layer in (False, True)],
        ))
        inspect = predictor(root)
        results = []
        for job in todo:
            row, images = qc.views(archive, meta, job)
            layer = job[1] in {"layer", "gap"}
            boards = [qc.board(row, images, side) for side in (False, True)]
            pair = inspect(boards, layer)
            results.append(dict(job=job, votes=pair, flags=qc.stable(*pair, layer)))
            if not len(results) % 8:
                print("Checked", len(results), len(todo), round(time.perf_counter() - tick, 2))
    valid = sum(v["flags"] is not None for v in results)
    write(dest / "flags.json", results)
    write(dest / "complete.json", dict(
        n=len(results), valid=valid, seconds=time.perf_counter() - tick,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        plan=digest(path), flags=digest(dest / "flags.json"),
    ))
    if valid != len(results):
        raise ValueError("Invalid reply in field-wise audit")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", type=c.name)
    ap.add_argument("--album", type=c.name, default="dpp_album")
    ap.add_argument("--smoke", action="store_true")
    opts = ap.parse_args()
    run(opts.name, opts.album, opts.smoke)
