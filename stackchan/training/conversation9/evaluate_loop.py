"""Compare isolated packed-model answers with the regression targets."""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def cases(split):
    targets = {}
    for row in (HERE / "patterns.tsv").read_text().splitlines():
        topic, target, _ = row.split("\t")
        assert targets.setdefault(topic, target) == target
    for row in (HERE / f"{split}.tsv").read_text().splitlines():
        topic, question = row.split("\t")
        yield question, targets[topic]


def clean(text):
    return re.sub("[、。？！ ]", "", text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--split", choices=["dev", "held"], default="dev")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        native = Path(folder) / "native"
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
        for path in args.models:
            hits = 0
            questions = list(cases(args.split))
            for q, target in questions:
                answer = subprocess.run(
                    [native, path, q], capture_output=True, text=True, check=True
                ).stdout.strip()
                hits += clean(answer) == clean(target)
                print(q, target, answer, sep="\t")
            print(path, args.split, hits, len(questions), sep="\t")


if __name__ == "__main__":
    main()
