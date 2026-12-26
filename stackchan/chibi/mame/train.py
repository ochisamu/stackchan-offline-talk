# SPDX-License-Identifier: Apache-2.0
"""Train the hybrid encoder from local, authorized acoustic teacher data."""

import json, math, sys, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

import torch.nn as nn


def unpack(raw):
    l = int.from_bytes(raw[:4], "little")
    info = json.loads(raw[4 : 4 + l])
    j = 4 + l
    ws = {}
    scales = {}
    for name, shape, b, ax in info["t"]:
        n = math.prod(shape)
        ns = n if b == 16 else n // shape[ax]
        x = torch.tensor(np.frombuffer(raw, "<f2", ns, j).astype("f"))
        j += ns * 2
        if b == 16:
            w = x.view(*shape)
        else:
            assert b == 4
            s = shape.copy()
            s[ax] = 1
            scale = x.view(*s)
            scales[name] = scale
            a = np.frombuffer(raw, "u1", n // 2, j)
            j += n // 2
            w = (
                torch.tensor(np.stack([a % 16, a // 16], 1).astype("f")).view(*shape)
                - 7.5
            ) * scale
        ws[name] = w
    assert j == len(raw)
    return info, ws, scales


if len(sys.argv) not in (3, 4) or sys.argv[1] not in (
    "shared",
    "tuned",
    "audio",
    "pos",
):
    raise SystemExit("train.py {shared|tuned|audio|pos} STEPS [PREVIOUS.pt]")
stage = sys.argv[1]
if (stage == "shared") != (len(sys.argv) == 3):
    raise SystemExit("Only the first stage starts without a checkpoint")
acoustic = stage in ("audio", "pos")
positions = stage == "pos"
torch.manual_seed(332)
D = 144
depth = 4
_, w, _ = unpack(Path("best.bin").read_bytes())


class Blocks(nn.Module):
    def __init__(self, n):
        super().__init__()

        def weights(shape):
            return nn.ParameterList(
                [nn.Parameter(torch.empty(*shape)) for _ in range(n)]
            )

        self.dw = weights((144, 1, 7))
        self.w1 = weights((144, 288))
        self.w2 = weights((288, 144))
        self.g = nn.Parameter(torch.ones(4, 144))
        self.b = nn.Parameter(torch.zeros(4, 144))


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1.2e-7)


class Model(nn.Module):
    def __init__(self, independent=False):
        super().__init__()
        self.ind = independent
        self.tok = nn.Parameter(w["tok"][:53] + w["v1"][1])
        self.pit = nn.Parameter(w["pit"])
        self.net = Blocks(4 if independent else 2)
        self.fc = nn.Linear(D, 192)
        self.dur = nn.Linear(D, 2)
        with torch.no_grad():
            self.dur.weight.copy_(w["dur"].T)
            self.dur.bias.copy_(w["durb"])
            for n, p in self.net.named_parameters():
                if n in ("g", "b"):
                    p[:4].copy_(w["enc." + n])
                    continue
                if n[-1] in "2345":
                    n = n[:-1] + str(int(n[-1]) % 2)
                p.copy_(w["enc." + n])
        if positions:
            self.begin = nn.Parameter(torch.zeros(33, 144))
            self.end = nn.Parameter(torch.zeros(33, 144))
            self.phrase = nn.Parameter(torch.zeros(4, 144))
        self.qat = False

    def quant(self, x, dim=-1):
        if not self.qat:
            return x
        xf = x.float()
        scale = xf.detach().abs().amax(dim, keepdim=True).clamp_min(1e-7) / 127.0
        return (xf + (torch.round(xf / scale) * scale - xf).detach()).to(x.dtype)

    def forward(self, u):
        mask = (u > 0)[..., None]
        ip = u >> 2
        x = self.tok[ip] + self.pit[u % 4]
        if positions:
            pos = torch.arange(u.shape[1], device=u.device)[None, :]
            qt = torch.where((ip >= 5) & (ip <= 7), ip - 4, 0).amax(dim=1)
            end = ((u > 0).sum(1, keepdim=True) - 1 - pos).clamp(0, 32)
            x = (
                x
                + self.begin[pos.clamp(max=32)]
                + self.end[end]
                + self.phrase[qt][:, None]
            )
        x = rms(x)
        for l in range(depth):
            j = l if self.ind else l % 2
            r = (rms(x) * self.net.g[l] + self.net.b[l]) * mask
            v = F.conv1d(
                r.transpose(1, 2),
                self.net.dw[j],
                padding=3 * (1 + l // 2),
                dilation=1 + l // 2,
                groups=D,
            ).transpose(1, 2)
            h = F.relu(self.quant(v) @ self.quant(self.net.w1[j], 0))
            x = x + self.quant(h) @ self.quant(self.net.w2[j], 0)
        x = rms(x)
        return F.linear(
            self.quant(x), self.quant(self.fc.weight), self.fc.bias
        ), self.dur(x)


def load_decoder():
    data = Path("9b0000.bin").read_bytes()
    off = 0
    layers = []
    for i, o in [(192, 256), (272, 288), (288, 288), (288, 256), (256, 135), (192, 48)]:

        def take(dtype, n):
            nonlocal off
            a = np.frombuffer(data, dtype, n, off)
            off += a.nbytes
            return torch.tensor(a, device="cuda", dtype=torch.float32)

        y = take("i1", o * i).view(o, i)
        b = take("f", o)
        z = take("f", o)
        layers.append((y * z[:, None], b))
        off = (off + 15) & ~15

    return layers


def train():
    name = sys.argv[1]
    steps = int(sys.argv[2])
    B = 32 if acoustic else 48
    data = np.load("hidden.npz")
    N = int(data["ev"])
    U, counts, ds, hs = [
        torch.from_numpy(data[k]).cuda() for k in ["u", "counts", "ds", "hs"]
    ]
    print("dataset", N, len(U) - N)
    if N < 1 or N >= len(U):
        raise ValueError("Need both training and validation examples")
    s = Model(name != "shared").cuda()
    if len(sys.argv) > 3:
        state = torch.load(sys.argv[3], map_location="cpu", weights_only=True)
        for key in list(state):
            if key.startswith(("net.w", "net.dw")) and key.endswith((".0", ".1")):
                state.setdefault(key[:-1] + str(int(key[-1]) + 2), state[key])
        if positions:
            for k in ("begin", "end", "phrase"):
                state.setdefault(k, torch.zeros_like(s.state_dict()[k]))
        s.load_state_dict(state)
    dec = load_decoder()
    proj = torch.cat([dec[0][0], dec[-1][0]], 0)
    ps = list(s.parameters())
    ema = [p.detach().clone() for p in ps]
    lr = torch.tensor(0.00004, device="cuda")
    g = torch.tensor(0.03, device="cuda")
    opt = torch.optim.AdamW(ps, lr=lr, betas=(0.9, 0.98), capturable=True, fused=True)
    ids = torch.arange(B, device="cuda")
    tr = torch.randint(N, len(U), (steps + 10, B), device="cuda")
    beta = torch.tensor(
        [0.42, 0.20, 3.5, 0.015, 0.95, 5.0]
        if positions
        else [0.42, 0.20, 2.3, 0.008, 0.9, 4.0]
        if acoustic
        else [1.0, 0.6, 1.6, 0.012],
        device="cuda",
    )

    def lif(n, a=0):
        return [1 / (1 + i / 4) if i else 2 for i in range(a, n + a)]

    weights = torch.tensor(
        lif(80) + lif(16, 1) + [0.707] * 2 + lif(32) + [0.5] * 4, device="cuda"
    )
    col = torch.arange(64, device="cuda")[None, :]

    def audio(h, ii, d, phone):
        valid = d > 0
        ones = torch.ones_like(d)
        first = torch.where(valid, col, 0).cummax(1)[0]
        last = torch.where(valid, col, 63).flip(1).cummin(1)[0].flip(1)
        left = F.pad(first[:, :-1], (1, 0))
        right = torch.minimum(
            F.pad(last[:, 1:], (0, 1), value=63), (U[ii] > 0).sum(1, keepdim=True) - 1
        )
        v = F.linear(h, *dec[0])
        left = left.repeat(2, 1)
        right = right.repeat(2, 1)
        off = torch.floor(torch.rand_like(d, dtype=torch.float32) * d)
        x = (off + 0.5) / d.clamp_min(1)
        a = 2 * torch.stack(
            [
                x * 2 - 1,
                4 * x * (1 - x),
                d.float().log1p() - 2,
                1 - off.clamp(max=4) * 0.25,
                1 - (d - 1 - off).clamp(max=4) * 0.25,
                off == 0,
                off == d - 1,
                phone < 8,
                (phone >= 8) & (phone <= 12),
                phone >= 18,
                phone == 1,
                phone == 2,
                phone == 35,
                (x * math.pi).cos(),
                (2 * math.pi * x).sin(),
                (2 * math.pi * x).cos(),
            ],
            -1,
        )
        z = torch.cat(
            [
                v[..., :128],
                v[..., 128:192].gather(1, left[..., None].expand(-1, -1, 64)),
                v[..., 192:].gather(1, right[..., None].expand(-1, -1, 64)),
                a.to(v.dtype).repeat(2, 1, 1),
            ],
            -1,
        )
        for layer in dec[1:4]:
            z = F.gelu(F.linear(z, *layer))
        return F.linear(z, *dec[4])

    def err(ii):
        u = U[ii]
        target = hs[ii].float()
        m = u > 0
        dur = ds[ii]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred, out = s(u)
            diff = (pred.float() - target) * m[..., None]
            projerr = F.linear(diff, proj)
        keep = counts[ii] > 0
        sel = u >> 2
        gate = (sel == 3) | ((sel >= 5) & (sel < 8))
        L = m.sum()
        if not acoustic:
            return torch.stack(
                [
                    (diff.square().mean(-1).sum() / L + 1e-8).sqrt(),
                    (projerr.float().square().mean(-1).sum() / L + 1e-8).sqrt(),
                    ((out[..., 0] - dur[..., 0]).abs() * keep).sum() / keep.sum(),
                    ((out[..., 1] - dur[..., 1]).abs() * (1 + 5 * gate) * m).sum() / L,
                ]
            )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = audio(torch.cat([pred.float(), target], 0), ii, counts[ii], sel)
        a, b = z.float().chunk(2)
        y = a - b
        q = (y[..., 1:] * weights).square()
        errspec = (
            q[..., 0]
            + q[..., 1:98].sum(-1) * 0.5
            + q[..., 98] * 0.5
            + q[..., 99:].sum(-1) * 0.25
            + 1e-6
        ).sqrt()
        errspec = (errspec * keep).sum() / keep.sum()
        errpitch = (y[..., 0].abs() * keep).sum() / keep.sum()
        return torch.stack(
            [
                (diff.square().mean(-1).sum() / L + 1e-8).sqrt(),
                (projerr.float().square().mean(-1).sum() / L + 1e-8).sqrt(),
                ((out[..., 0] - dur[..., 0]).abs() * keep).sum() / keep.sum(),
                ((out[..., 1] - dur[..., 1]).abs() * (1 + 5 * gate) * m).sum() / L,
                errspec,
                errpitch,
            ]
        )

    def optstep():
        opt.zero_grad(set_to_none=True)
        e = err(ids)
        (e * beta).sum().backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        with torch.no_grad():
            for a, b in zip(ema, ps):
                a.lerp_(b, g)

    start = time.time()
    best = 1e6

    @torch.no_grad()
    def check(j):
        nonlocal best

        def swap():
            for a, b in zip(ema, ps):
                t = b.clone()
                b.copy_(a)
                a.copy_(t)

        swap()
        s.qat = True
        ls = torch.stack(
            [
                err(torch.arange(i, min(i + 64, N), device="cuda"))
                for i in range(0, N, 64)
            ]
        ).mean(0)
        score = (ls * beta).sum().item()
        if score < best:
            best = score
            torch.save(s.state_dict(), name + ".tmp")
            os.replace(name + ".tmp", name + ".pt")
        print(
            j,
            round(time.time() - start, 1),
            np.round(ls.cpu().numpy(), 5),
            round(score, 6),
        )
        swap()

    check(0)
    stream = torch.cuda.Stream()
    graphs = []
    for qat in (False, True):
        s.qat = qat
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(4):
                ids.copy_(tr[i])
                optstep()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            optstep()
        graphs.append(graph)
    for j in range(1, steps + 1):
        ids.copy_(tr[j + 4])
        lr.fill_(
            dict(shared=0.0015, tuned=0.00055, audio=0.00040, pos=0.00052)[stage]
            * min(1, (j + 8) / 250)
            * (0.025 + 0.975 * math.cos(0.5 * math.pi * j / steps) ** 2)
        )
        g.fill_(max(0.003, 2 / (j + 30)))
        graphs[int(j > steps * 0.36)].replay()
        if j in (30, 250) or j % 1000 == 0 or j == steps:
            check(j)


if __name__ == "__main__":
    train()
