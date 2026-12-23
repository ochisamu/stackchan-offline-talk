"""Average two checkpoints trained from a common initialization before W8 export."""

import argparse
from pathlib import Path

import torch
from route import RoutedLM, export
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer


def blend(args):
    a, b = [
        load_file(str(folder / "model.safetensors"))
        for folder in (args.base, args.recovery)
    ]
    model = RoutedLM().eval()
    model.load_state_dict({k: torch.lerp(a[k], b[k], 0.5) for k in a})
    tok = Tokenizer.from_file(str(args.tokenizer))
    args.out.mkdir(parents=True, exist_ok=False)
    save_file(model.state_dict(), str(args.out / "model.safetensors"))
    print(export(model, tok, args.out / "model.bin"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "recovery", "tokenizer", "out"):
        p.add_argument(name, type=Path)
    blend(p.parse_args())
