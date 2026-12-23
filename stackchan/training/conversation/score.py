"""Score the packed model using the same greedy W8A8 decoder used by v5."""
import argparse
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent


def clean(s):
    return re.sub(r"[。、！？\s]", "", s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("split", choices=("dev", "test", "held"))
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--follow", action="store_true", help="Use conversation2 probes")
    versions.add_argument("--contrast", action="store_true", help="Use conversation3 probes")
    versions.add_argument("--stories", action="store_true", help="Use conversation4 probes")
    versions.add_argument("--listening", action="store_true", help="Use conversation5 probes")
    versions.add_argument("--endings", action="store_true", help="Use conversation6 probes")
    args = parser.parse_args()
    if args.split == "test" and (args.contrast or args.stories or args.listening or args.endings):
        parser.error("conversation3 to conversation6 have dev and held only")
    if args.split == "held" and not (args.follow or args.contrast or args.stories or args.listening or args.endings):
        parser.error("held requires --follow, --contrast, --stories, --listening or --endings")
    folder = HERE
    if args.follow:
        folder = HERE.parent / "conversation2"
    if args.contrast:
        folder = HERE.parent / "conversation3"
    if args.stories:
        folder = HERE.parent / "conversation4"
    if args.listening:
        folder = HERE.parent / "conversation5"
    if args.endings:
        folder = HERE.parent / "conversation6"
    targets = {}
    for line in (folder / "patterns.tsv").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        key, answer, _ = line.split("\t")
        if targets.setdefault(key, answer) != answer:
            raise ValueError(key)
    exact = total = 0
    source = folder / ("held.tsv" if args.split == "held" else "probes.tsv")
    for line in source.read_text().splitlines():
        split, topic, q = (("held\t" if args.split == "held" else "") + line).split("\t")
        if split != args.split:
            continue
        reply = subprocess.check_output([args.native.resolve(), args.model, q], text=True).strip()
        match = clean(reply) == clean(targets[topic])
        print(q, targets[topic], reply, int(match), sep="\t")
        exact += int(match)
        total += 1
    print(f"{exact}/{total}")


if __name__ == "__main__":
    main()
