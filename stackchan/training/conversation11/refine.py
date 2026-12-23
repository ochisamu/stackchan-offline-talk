"""Two late recurrent passes on top of the frozen adaptive model."""

import argparse
import itertools
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "conversation10"))
from depth import AdaptiveLM
from follow import examples as previous_examples
from loop import contrasts, dialogue_row, export, rows

__all__ = ["DeepLM", "examples", "export"]


class DeepLM(AdaptiveLM):
    def __init__(self):
        super().__init__()
        self.requires_grad_(False)
        self.step_embed = nn.Parameter(torch.zeros(4, 256))
        self.gates = nn.Parameter(torch.zeros(4, 256))
        for i, width in enumerate([16, 56, 16, 12]):
            if i == 1:
                continue
            down = nn.Linear(256, width, bias=False)
            up = nn.Linear(width, 256, bias=False)
            nn.init.zeros_(up.weight)
            if i == 0:
                self.down[0] = down.requires_grad_(False)
                self.up[0] = up.requires_grad_(False)
            else:
                self.down.append(down)
                self.up.append(up)

    def inherit(self, weights):
        w = dict(weights)
        if torch.count_nonzero(w["up.0.weight"][:, 16:]):
            raise ValueError("First adapter must be rank 16 padded to 56")
        w["down.0.weight"] = w["down.0.weight"][:16]
        w["up.0.weight"] = w["up.0.weight"][:, :16]
        for name in ("step_embed", "gates"):
            w[name] = F.pad(w[name], (0, 0, 0, 2))
        missing, unexpected = self.load_state_dict(w, strict=False)
        assert not unexpected and len(missing) == 4


def examples(rng, extra=False, recovery=False):
    omit = {
        s.split("\t")[-1]
        for p in (
            HERE / "cases.tsv",
            HERE.parent / "conversation10/cases.tsv",
            HERE.parent / "conversation9/held.tsv",
            HERE.parent / "conversation9/dev.tsv",
            HERE.parent / "conversation7/probes.tsv",
            HERE.parent / "conversation7/held.tsv",
        )
        for s in p.read_text().splitlines()
    }
    lines = (HERE / "patterns.tsv").read_text().splitlines()
    if extra:
        lines += (HERE / "extra.tsv").read_text().splitlines()
    if recovery:
        lines += (HERE / "recovery.tsv").read_text().splitlines()
    for line in lines:
        _, answer, parts = line.split("\t")
        for words in itertools.product(*(s.split("|") for s in parts.split())):
            question = rng.choice(
                ["", "", "", "ねえ", "きょうは", "あのね", "ぼく", "なんか"]
            ) + "".join(words).replace("~", "")
            if not question.endswith(("よ", "ね", "だ", "な", "か", "て")):
                question += rng.choice(
                    ["", "", "よ", "ね", "なあ", "んだよ", "んだけど"]
                )
            if question not in omit:
                yield question, answer


def train(args):
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    replay = args.cache / "stackchan-slm-v4/data-4"
    tok = Tokenizer.from_file(str(replay / "tokenizer.json"))
    args.out.mkdir(parents=True, exist_ok=False)
    weights = load_file(str(args.parent / "model.safetensors"))
    teacher = AdaptiveLM().eval().requires_grad_(False).cuda()
    teacher.load_state_dict(weights)
    student = DeepLM()
    student.inherit(weights)
    student.cuda()

    def tensors(x, y):
        x, y = np.asarray(x), np.asarray(y)
        ok = (y[:, 36:] == -100).all(axis=1) & ((x[:, :36] == 2).sum(1) == 1)
        return tuple(
            torch.as_tensor(v[ok, :36], device="cuda", dtype=torch.long) for v in (x, y)
        )

    def pairs(items):
        return tensors(*zip(*(dialogue_row(tok, q, a) for q, a in items)))

    new = pairs(examples(rng, args.extra, args.recovery))
    keep = list(rows(random.Random(445)))
    for flags in [(True, True), (True, True, "all"), (True, True, "all", True)]:
        for items in contrasts(*flags).values():
            keep.extend(rng.choices(items, k=160))
    keep = pairs(keep + list(previous_examples(rng)))
    old = tensors(
        *(np.load(replay / (k + "-train.npy")) for k in ("dialogue", "labels"))
    )
    names = np.load(args.cache / "stackchan-slm-v5/pairs.npz")
    device = tensors(names["x"], names["y"])

    def sample(data, n):
        idx = torch.randint(len(data[0]), (n,), device="cuda")
        return [v[idx] for v in data]

    opt = torch.optim.AdamW(
        [v for v in student.parameters() if v.requires_grad], weight_decay=0, fused=True
    )
    for i in range(1, args.steps + 1):
        opt.param_groups[0]["lr"] = (
            args.lr
            * min(1, i / 25)
            * (0.55 + 0.45 * math.cos(math.pi * i / args.steps))
        )
        x, y = [
            torch.cat(z)
            for z in zip(
                sample(old, 24), sample(device, 8), sample(keep, 32), sample(new, 32)
            )
        ]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ref, _ = teacher(x[:64])
            logits, _ = student(x)
        ce = F.cross_entropy(logits[64:].float().flatten(0, 1), y[64:].flatten())
        mask = (y[:64] != -100).float()
        w = mask * (1 + 3 * (mask.cumsum(1) == 1))
        temp = 1.6
        kl = F.kl_div(
            F.log_softmax(logits[:64].float() / temp, -1),
            F.softmax(ref.float() / temp, -1),
            reduction="none",
        ).sum(-1)
        loss = ce + args.retain * temp**2 * (kl * w).sum() / w.sum()
        loss.backward()
        student.gates.grad[:2].zero_()
        student.step_embed.grad[:2].zero_()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if i in (100, 250, 500, args.steps):
            folder = args.out / str(i)
            folder.mkdir()
            packed = DeepLM().eval()
            packed.load_state_dict(student.state_dict())
            save_file(packed.state_dict(), str(folder / "model.safetensors"))
            print(
                i,
                ce.item(),
                loss.item(),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for f in ("cache", "parent", "out"):
        parser.add_argument(f, type=Path)
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--recovery", action="store_true")
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--retain", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=461)
    train(parser.parse_args())
