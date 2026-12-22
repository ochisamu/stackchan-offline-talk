"""Offline block distillation on K151 teacher traces with row-Q4 export."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from student import Model
from torch import nn
from torch.nn import functional as F


def traces(paths, start):
    groups = []
    for path in paths:
        raw = np.memmap(path, mode="r", dtype="u1")
        pos = 0
        while pos < len(raw):
            n = int(np.frombuffer(raw, "<i4", 1, pos)[0])
            assert 1 <= n <= 512
            pos += 4
            a = np.frombuffer(raw, "<f4", 7 * n * 256, pos).reshape(7, n, 256)
            groups.append(a[[start, 6]])
            pos += a.nbytes
    n = [x.shape[1] for x in groups]
    data = np.zeros((len(groups), 2, max(n), 256), dtype="f2")
    for row, group in zip(data, groups):
        row[:, : group.shape[1]] = group
    print("clips, frames, longest", len(n), sum(n), max(n), flush=True)
    return torch.from_numpy(data).cuda(), torch.tensor(n, device="cuda")


class QLinear(nn.Module):
    # Fix quantizer intervals. Train full precision shadow weights, snap
    # the forward pass onto the same 16 levels used in the final image.
    def __init__(self, model, key, mode):
        super().__init__()
        self.key = key
        self.mode = mode
        q, sm = model.data[key + ".weight"]
        self.register_buffer("step", torch.tensor(sm[0, :, None]).clamp_min(1e-9))
        self.register_buffer("lo", torch.tensor(sm[1, :, None]))
        self.register_buffer("q", torch.tensor(q, dtype=torch.float32))
        self.gain = nn.Parameter(torch.ones(len(q), 1))
        self.shift = nn.Parameter(torch.zeros(len(q), 1))
        self.delta = nn.Parameter(torch.zeros_like(self.q), requires_grad=mode == "qat")
        self.bias = nn.Parameter(torch.tensor(model.get(key + ".bias").ravel()))

    def parts(self):
        levels = self.q
        if self.mode == "qat":
            w = self.delta / self.step + self.q
            levels = w + (w.round().clamp(0, 15) - w).detach()
        return (
            levels,
            self.gain * self.step,
            self.gain * self.lo + self.shift * self.step,
        )

    def forward(self, x):
        q, step, lo = self.parts()
        return F.linear(x, q * step + lo, self.bias)

    @torch.no_grad()
    def export(self, model):
        q, step, lo = self.parts()
        model.data[self.key + ".weight"] = (
            q.round().byte().cpu().numpy(),
            torch.cat([step, lo], 1).T.cpu().numpy(),
        )
        model.data[self.key + ".bias"] = (self.bias.cpu().numpy()[:, None], None)


def definitions(args):
    # Load only the pinned upstream module. Its audio functions are never
    # called, since the input comes from the actual K151 frontend.
    import hashlib
    import importlib.util
    import sys
    import types

    path = args.source / "model.py"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "16575231ceb3706c7bb7b8e399bfeb610f6377fde127943ec1de8e997acec162"
    ):
        raise ValueError("unexpected chibi-asr model.py revision")
    pkg = types.ModuleType("asr_teacher")
    pkg.__path__ = []
    pkg.audio = types.ModuleType("asr_teacher.audio")
    sys.modules[pkg.__name__] = pkg
    spec = importlib.util.spec_from_file_location("asr_teacher.model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    Block = module.Block
    net = SimpleNamespace(
        **json.loads((args.source / "config.json").read_text())["network"]
    )
    return Block, net


@torch.no_grad()
def deeper(args, data, lengths, nw, nb, hw, hb):
    from safetensors.torch import load_file

    Block, net = definitions(args)
    sd = load_file(args.source / "model.safetensors")
    layers = nn.ModuleList()
    for i in range(args.start, 12):
        block = Block(net, 0.0)
        block.load_state_dict({k: sd[f"blocks.{i}." + k] for k in block.state_dict()})
        layers.append(block)
    layers.eval().cuda()
    outputs = []
    idx = torch.arange(data.size(2), device="cuda")
    for start in range(0, len(data), 32):
        x = data[start : start + 32, 0].float()
        valid = idx[None, :] < lengths[start : start + 32, None]
        for block in layers:
            x = block(x, valid[:, None, None, :], valid.unsqueeze(-1))
        outputs.append(
            F.linear(F.layer_norm(x, (256,), nw, nb, eps=net.norm_eps), hw, hb).half()
        )
    return torch.cat(outputs)


def student(args, model):
    Block, net = definitions(args)
    blocks = nn.ModuleDict()
    for i in args.layers[args.start :]:
        block = Block(net, 0.0)
        prefix = f"blocks.{i}."
        for k, p in block.named_parameters():
            p.data.copy_(torch.from_numpy(model.get(prefix + k)).reshape_as(p))
        for name, module in list(block.named_modules()):
            if isinstance(module, nn.Linear):
                block.set_submodule(name, QLinear(model, prefix + name, args.mode))
        blocks[str(i)] = block
    return blocks.cuda()


@torch.no_grad()
def export(blocks, model, layers, path):
    for i, block in blocks.items():
        for m in block.modules():
            if isinstance(m, QLinear):
                m.export(model)
        for name, p in block.named_parameters():
            k = "blocks." + i + "." + name
            if k in model.data and model.data[k][1] is None:
                model.data[k] = (p.cpu().numpy().reshape(model.data[k][0].shape), None)
    model.save(path, layers)


def train(args):
    torch.manual_seed(1921)
    torch.set_float32_matmul_precision("high")
    model = Model(args.model)
    blocks = student(args, model)
    data, lengths = traces(args.trace, args.start)

    def tensor(k):
        return torch.from_numpy(model.get(k)).squeeze().cuda()

    nw, nb, hw, hb = map(
        tensor, ("norm.weight", "norm.bias", "head.weight", "head.bias")
    )
    full = deeper(args, data, lengths, nw, nb, hw, hb) if args.mix else None
    groups = [[], []]
    for k, p in blocks.named_parameters():
        if p.requires_grad:
            groups[int(k.endswith(".delta"))].append(p)
    opt = torch.optim.AdamW(
        [{"params": g, "lr": lr} for lr, g in zip((0.002, 0.00028), groups) if g],
        weight_decay=0.002,
        fused=True,
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, [g["lr"] for g in opt.param_groups], args.steps, pct_start=0.08
    )
    now = time.time()
    idx = torch.arange(data.size(2), device="cuda")
    # A query may see all earlier chunks and its entire current chunk.
    if args.chunk:
        chunk_id = idx // args.chunk
        attention = chunk_id[None, :] <= chunk_id[:, None]
        model.config = b"".join(
            (
                f"stream_chunk\t{args.chunk}\n".encode()
                if line.startswith(b"stream_chunk\t")
                else b"stream_left\t0\n"
                if line.startswith(b"stream_left\t")
                else line
            )
            for line in model.config.splitlines(keepends=True)
        )
    for step in range(1, args.steps + 1):
        batch = torch.randint(len(data), (args.batch,), device="cuda")
        x, y = data[batch].float().unbind(1)
        valid = idx[None, :] < lengths[batch, None] - args.crop_tail
        target = F.linear(y, hw, hb)
        mask = valid[:, None, None, :]
        if args.chunk:
            mask = mask & attention
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for block in blocks.values():
                x = block(x, mask, valid.unsqueeze(-1))
        x = F.layer_norm(x.float(), (256,), nw, nb, eps=1.0e-5)
        t = 1.7
        probs = (target / t).softmax(-1)
        if full is not None:
            probs = probs.lerp((full[batch].float() / t).softmax(-1), args.mix)
        pred = F.linear(x, hw, hb)
        kl = F.kl_div((pred / t).log_softmax(-1), probs, reduction="none").sum(-1) * (
            t * t
        )
        wt = valid * (0.18 + 1.0 - probs[:, :, 0])
        hidden = (x - y).square().sum(-1) / y.square().sum(-1).clamp_min(1.0)
        loss = ((kl + args.hidden * hidden) * wt).sum() / wt.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(blocks.parameters(), 2.0)
        opt.step()
        sched.step()
        if step in (1, args.steps) or step % 200 == 0:
            print(args.name, step, loss.item(), time.time() - now, flush=True)
        if step == args.steps or step in args.save:
            export(blocks, model, args.layers, f"{args.name}-{step}.bin")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("name")
    p.add_argument("trace", nargs="+")
    p.add_argument("--layers", default="01234")
    p.add_argument("--start", type=int, default=3)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--save", type=int, nargs="*", default=[400])
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--hidden", type=float, default=2.0)
    p.add_argument(
        "--chunk",
        type=int,
        default=0,
        help="Encoder frames per streaming chunk (0 for full context)",
    )
    p.add_argument(
        "--crop-tail",
        type=int,
        choices=range(11),
        default=0,
        help="Number of right padding frames to exclude from student attention and loss",
    )
    p.add_argument("--mix", type=float, default=0.0)
    p.add_argument("--mode", choices=["qat", "affine"], default="qat")
    args = p.parse_args()
    args.layers = list(map(int, args.layers))
    if not 0 <= args.mix <= 1 or args.steps < 30 or args.start < 0:
        p.error("mix must be in [0,1], steps >= 30 and start >= 0")
    assert args.layers[: args.start] == list(range(args.start)) and args.start < len(
        args.layers
    )
    if args.chunk and (args.start != 0 or not 1 <= args.chunk <= 320):
        p.error(
            "Streaming needs unmasked input traces (--start 0) and chunk size 1..320"
        )
    train(args)
