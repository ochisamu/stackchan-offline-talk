"""Fit three Q4 blocks to the twelve-block teacher, preserving the K151 frontend and first six blocks."""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from train import Model, definitions, export, student


def full_data(path):
    raw = np.memmap(path, mode="r", dtype="u1")
    pos = 0
    out = []
    while pos < len(raw):
        t = int(np.frombuffer(raw, "<i4", 1, pos)[0])
        pos += 4
        a = np.frombuffer(raw, "<f4", 7 * t * 256, pos).reshape(7, t, 256)
        pos += a.nbytes
        out.append(a[[0, 5]])
    return out


def lengths_mask(n, t):
    return torch.arange(t, device=n.device)[None, :] < n[:, None]


@torch.no_grad()
def prep(args, model, nw, nb, w, b):
    Block, net = definitions(args)
    sd = load_file(args.source / "model.safetensors")
    layers = nn.ModuleList()
    for i in range(12):
        block = Block(net, 0.0)
        block.load_state_dict({k: sd[f"blocks.{i}." + k] for k in block.state_dict()})
        layers.append(block)
    layers.eval().cuda()
    prev = student(
        SimpleNamespace(source=args.source, layers=[5], start=0, mode="affine"), model
    )["5"]
    rows = sorted(
        [a for path in args.paths for a in full_data(path)], key=lambda a: a.shape[1]
    )
    print(len(rows), "training clips", flush=True)
    buf = []
    for off in range(0, len(rows), 24):
        batch = rows[off : off + 24]
        n = torch.tensor([a.shape[1] for a in batch], device="cuda")
        x, u = (
            torch.nn.utils.rnn.pad_sequence(
                [torch.from_numpy(a.transpose(1, 0, 2)) for a in batch],
                batch_first=True,
            )
            .cuda()
            .unbind(2)
        )
        v = lengths_mask(n, x.shape[1])
        mask = v[:, None, None, :]
        valid = v[:, :, None]
        x = x.contiguous()
        for layer in layers:
            x = layer(x, mask, valid)
        y = F.layer_norm(x, (256,), nw, nb)
        u = prev(u.contiguous(), mask, valid)
        target = F.linear(y, w, b)
        buf.append((u.half(), y.half(), target.half(), v))
    return buf


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("twelve", type=Path)
    parser.add_argument("name")
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    args.layers = [6, 8, 11]
    args.start = 0
    args.mode = "qat"
    name = args.name
    torch.manual_seed(413)
    torch.set_float32_matmul_precision("high")
    model = Model(args.twelve)

    def get(k):
        return torch.tensor(model.get(k).squeeze(), device="cuda")

    nw, nb, w, b = map(get, ["norm.weight", "norm.bias", "head.weight", "head.bias"])
    buf = prep(args, model, nw, nb, w, b)
    torch.manual_seed(413)
    blocks = student(args, model)
    params = [[], []]
    for k, p in blocks.named_parameters():
        if p.requires_grad:
            params[int(k.endswith(".delta"))].append(p)
    opt = torch.optim.AdamW(
        [{"params": g, "lr": lr} for g, lr in zip(params, [0.002, 0.00034]) if g],
        weight_decay=0.002,
        fused=True,
    )
    steps = 1900
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, [g["lr"] for g in opt.param_groups], steps, pct_start=0.09
    )
    now = time.time()
    order = torch.cat(
        [torch.randperm(len(buf)) for i in range(steps // len(buf) + 1)]
    ).tolist()
    for step in range(1, steps + 1):
        u, y, t, v = buf[order[step - 1]]
        x = u.float()
        x = x + torch.randn_like(x) * 0.014 * x.std(-1, keepdim=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for layer in blocks.values():
                x = layer(x, v[:, None, None, :], v[:, :, None])
        x = F.layer_norm(x.float(), (256,), nw, nb)
        logits = F.linear(x, w, b)
        temp = 1.8
        probs = (t.float() / temp).softmax(-1)
        div = (
            F.kl_div((logits / temp).log_softmax(-1), probs, reduction="none").sum(-1)
            * temp**2
        )
        weight = v * (0.23 + 1.0 - probs[:, :, 0])
        hidden = (x - y).square().sum(-1) / y.float().square().sum(-1).clamp_min(1)
        loss = ((div + 0.8 * hidden) * weight).sum() / weight.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(blocks.parameters(), 2.0)
        opt.step()
        sched.step()
        if step in (1, steps) or step % 200 == 0:
            print(name, step, loss.item(), time.time() - now, flush=True)
        if step in (400, 1000, steps):
            export(blocks, model, list(range(6)) + args.layers, f"{name}-{step}.bin")


if __name__ == "__main__":
    run()
