"""Compare the packaged decoder and controlled depths on independent cases."""

import argparse
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from safetensors.torch import load_file
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "conversation9"))
from depth import AdaptiveLM
from loop import export


def cases(split):
    targets = {}
    for row in (HERE / "patterns.tsv").read_text().splitlines():
        topic, target, _ = row.split("\t")
        assert targets.setdefault(topic, target) == target
    for row in (HERE / "cases.tsv").read_text().splitlines():
        group, topic, question = row.split("\t")
        if group == split:
            yield question, targets[topic]


def clean(text):
    return re.sub("[、。？！ ]", "", text)


def measure(args, folder):
    native = folder / "native"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O3",
            "-ffp-contract=off",
            "-DKLM_BATCH=20",
            "-DKLM_BPE=1",
            "-DKLM_DIM=256",
            "-DKLM_HEADS=8",
            "-DKLM_FF=768",
            "tiny_lm/native.c",
            "tiny_lm/klm.c",
            "-lm",
            "-o",
            str(native),
        ],
        cwd=ROOT,
        check=True,
    )
    model = AdaptiveLM().eval()
    model.load_state_dict(load_file(str(args.packed / "model.safetensors")))
    tok = Tokenizer.from_file(str(args.tokenizer))
    models = {"previous": args.parent / "model.bin", "adaptive": args.packed / "model.bin"}
    export(model, tok, folder / "check.bin")
    assert (folder / "check.bin").read_bytes() == models["adaptive"].read_bytes()
    # Change only the exit thresholds. Keep all projections and step embeddings fixed.
    for depth in range(3):
        model.thresholds[0] = -1e6 if depth >= 1 else 1e6
        model.thresholds[1] = -1e6 if depth >= 2 else 1e6
        path = folder / f"fixed{depth}.bin"
        export(model, tok, path)
        models[str(depth)] = path
    counts = Counter()
    prompts = list(cases(args.split))
    print("input", "target", *models, sep="\t")
    for q, target in prompts:
        answers = []
        for name, path in models.items():
            text = subprocess.run(
                [native, path, q], capture_output=True, text=True, check=True
            ).stdout.strip()
            counts[name] += int(clean(text) == clean(target))
            answers.append(text)
        print(q, target, *answers, sep="\t")
    print("matches", len(prompts), *(counts[k] for k in models), sep="\t")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("parent", "packed", "tokenizer"):
        p.add_argument(name, type=Path)
    p.add_argument("--split", choices=("dev", "held"), default="dev")
    with tempfile.TemporaryDirectory() as tmp:
        measure(p.parse_args(), Path(tmp))
