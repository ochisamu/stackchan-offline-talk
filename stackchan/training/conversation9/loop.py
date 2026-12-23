"""Train a single recurrent refinement at the turn boundary, with replay."""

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
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tiny_lm"))
sys.path.insert(0, str(HERE.parent / "conversation"))
import train as core
from adapt import contrasts
from export_bpe import export
from prepare_bpe import dialogue_row

core.D, core.H, core.FF, core.V, core.T = 256, 8, 768, 1024, 96


class LoopLM(core.LM):
    """Reuse block 3's query, output, FFN and first-pass KV at SEP."""

    def __init__(self, gain, dropout=0):
        super().__init__(dropout)
        if gain:
            self.gate = torch.nn.Parameter(torch.full((core.D,), float(gain)))
            self.reduce = torch.nn.Linear(core.D, 16, bias=False)
            self.expand = torch.nn.Linear(16, core.D, bias=False)
            torch.nn.init.zeros_(self.expand.weight)

    def forward(self, ids):
        if not hasattr(self, "gate"):
            return super().forward(ids)
        n, length = ids.shape
        d, h = core.D, core.H
        positions = torch.arange(length, device=ids.device)
        x = F.dropout(self.emb(ids) + self.pos(positions), self.dropout, self.training)
        for b in self.blocks[:2]:
            x = b(x)
        b = self.blocks[2]
        q, k, v = b.qkv(b.n1(x)).reshape(n, length, 3, h, d // h).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0
        )
        x = x + F.dropout(b.o(a.transpose(1, 2).reshape(n, length, d)), self.dropout, self.training)
        x = x + F.dropout(b.down(F.relu(b.up(b.n2(x)))), self.dropout, self.training)
        # A single extra query uses the immutable prefix, including first-pass SEP.
        sep = ids.eq(2)
        u = (x * sep.unsqueeze(-1)).sum(1, keepdim=True)
        query = F.linear(b.n1(u), b.qkv.weight[:d]).reshape(n, h, 1, d // h)
        mask = (sep.int().cumsum(1) - sep.int() == 0)[:, None, None, :]
        att = F.scaled_dot_product_attention(query, k, v, attn_mask=mask)
        z = u + b.o(att.reshape(n, 1, d))
        z = z + b.down(F.relu(b.up(b.n2(z))))
        delta = z - u
        correction = self.expand(F.relu(self.reduce(delta)))
        residual = delta * self.gate + correction
        self.replay_drift = residual[:64].float().square().mean()
        x = x + sep.unsqueeze(-1) * residual
        return F.linear(self.norm(self.blocks[3](x)), self.emb.weight)


def rows(rng):
    excluded = {
        r.split("\t")[1] for file in ("dev.tsv", "held.tsv") for r in (HERE / file).read_text().splitlines()
    }
    groups = {}
    for line in (HERE / "patterns.tsv").read_text().splitlines():
        topic, answer, pattern = line.split("\t")
        if topic not in (
            "ill",
            "better",
            "hunger",
            "full",
            "food",
            "eat",
            "not_hungry",
            "hungry",
            "echo",
            "listen",
        ):
            continue
        for words in itertools.product(*(p.split("|") for p in pattern.split())):
            groups.setdefault(topic, []).append(("".join(words).replace("~", ""), answer))
    for items in groups.values():
        for prompt, answer in rng.choices(items, k=640):
            pre = rng.choice(
                [
                    "",
                    "",
                    "",
                    "ねえ",
                    "きょう",
                    "すたっくちゃん",
                    "あのね",
                    "きょうわ",
                    "さっき",
                    "ほんとに",
                    "ちょっと",
                    "ぼく",
                    "なんか",
                ]
            )
            end = rng.choice(["", "", "", "ね", "なあ", "んだ", "よ", "んだけど", "の"])
            if prompt.endswith(("です", "ました")):
                end = ""
            text = pre + prompt + end
            if text not in excluded:
                yield text, answer


def pack(weights, parent, tok, path, loop_scale=0.8, backbone_scale=1.0):
    """Apply the selected residual gains to a training checkpoint before W8 export."""
    state = {}
    for name, tensor in weights.items():
        if name in parent:
            state[name] = parent[name] + (tensor - parent[name]) * backbone_scale
        elif name in ("gate", "expand.weight"):
            state[name] = tensor * loop_scale
        else:
            state[name] = tensor
    model = LoopLM(1).eval()
    model.load_state_dict(state)
    path.mkdir(parents=True, exist_ok=False)
    save_file(model.state_dict(), str(path / "model.safetensors"))
    return export(model, tok, path / "model.bin", loop_gate=model.gate)


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    rng = random.Random(args.seed)
    replay = args.cache / "stackchan-slm-v4/data-4"
    tok = Tokenizer.from_file(str(replay / "tokenizer.json"))
    args.out.mkdir(parents=True, exist_ok=False)
    weights = load_file(str(args.parent / "model.safetensors"))
    teacher = core.LM().eval().requires_grad_(False)
    teacher.load_state_dict(weights)
    student = LoopLM(args.gain, args.dropout)
    student.load_state_dict(weights, strict=False)
    torch.manual_seed(args.seed)
    teacher.cuda()
    student.cuda()

    def tensors(x, y):
        x, y = np.asarray(x), np.asarray(y)
        ok = (y[:, 36:] == -100).all(axis=1) & ((x[:, :36] == 2).sum(1) == 1)
        return tuple(torch.as_tensor(t[ok, :36], device="cuda", dtype=torch.long) for t in (x, y))

    def pairs(items):
        return tensors(*zip(*(dialogue_row(tok, q, a) for q, a in items)))

    new = pairs(rows(rng))
    extra = []
    for flags in [(True, True), (True, True, "all"), (True, True, "all", True)]:
        for items in contrasts(*flags).values():
            extra.extend(rng.choices(items, k=100))
    keep = pairs(extra)
    old = tensors(*(np.load(replay / (k + "-train.npy")) for k in ("dialogue", "labels")))
    device = np.load(args.cache / "stackchan-slm-v5/pairs.npz")
    names = tensors(device["x"], device["y"])
    print("rows", *[len(t[0]) for t in (new, keep, old, names)], flush=True)

    def sample(data, n):
        idx = torch.randint(len(data[0]), (n,), device="cuda")
        return [t[idx] for t in data]

    groups = [
        {
            "params": [
                v
                for k, v in student.named_parameters()
                if k != "gate" and k.startswith(("blocks.0", "blocks.1", "emb", "pos"))
            ],
            "scale": args.early,
        },
        {
            "params": [
                v for k, v in student.named_parameters() if k.startswith(("blocks.2", "blocks.3", "norm"))
            ],
            "scale": 1.0,
        },
    ]
    if args.gain:
        groups.append(
            {
                "params": [student.gate, *student.reduce.parameters(), *student.expand.parameters()],
                "scale": args.adapter_lr / args.lr,
            }
        )
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.025, fused=True)
    for i in range(1, args.steps + 1):
        for group in opt.param_groups:
            group["lr"] = (
                group["scale"] * args.lr * min(1, i / 36) * (0.6 + 0.4 * math.cos(math.pi * i / args.steps))
            )
        x, y = [
            torch.cat(t) for t in zip(sample(old, 36), sample(names, 12), sample(keep, 16), sample(new, 32))
        ]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = student(x)
            ref = teacher(x[:64])
        ce = F.cross_entropy(logits[64:].float().flatten(0, 1), y[64:].flatten())
        target = (y[:64] != -100).float()
        w = target * (1 + 2 * (target.cumsum(1) == 1))
        temp = 1.6
        kl = F.kl_div(
            F.log_softmax(logits[:64].float() / temp, -1),
            F.softmax(ref.float() / temp, -1),
            reduction="none",
        ).sum(-1)
        loss = ce + args.retain * temp**2 * (kl * w).sum() / w.sum()

        if args.gain:
            loss = loss + args.penalty * student.replay_drift
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if i in (120, 240, 400, 640, args.steps):
            path = args.out / str(i)
            path.mkdir()
            model = LoopLM(args.gain).eval()
            model.load_state_dict(student.state_dict())
            save_file(model.state_dict(), str(path / "model.safetensors"))
            export(model, tok, path / "model.bin", loop_gate=getattr(model, "gate", None))
            if args.gain:
                original = core.LM().eval()
                original.load_state_dict(student.state_dict(), strict=False)
                export(original, tok, path / "off.bin")
            print(i, round(ce.item(), 5), round(loss.item(), 5), flush=True)
    if args.gain:
        print(pack(model.state_dict(), weights, tok, args.out / "packed", args.loop_scale))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("cache", "parent", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--loop-scale", type=float, default=0.8)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--early", type=float, default=0.12)
    parser.add_argument("--penalty", type=float, default=0.02)
    parser.add_argument("--adapter-lr", type=float, default=0.005)
    parser.add_argument("--lr", type=float, default=0.000024)
    parser.add_argument("--gain", type=float, default=0.15)
    parser.add_argument("--retain", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=445)
    train(parser.parse_args())
