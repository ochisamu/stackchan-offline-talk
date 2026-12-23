"""Learn to run the late pair only for prompts similar to its training data."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from refine import DeepLM, dialogue_row, examples, export, previous_examples, rows
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F


class RoutedLM(DeepLM):
    def __init__(self):
        super().__init__()
        self.late = nn.Linear(256, 3, bias=False)
        self.readout = nn.Linear(3, 1, bias=False)
        self.register_buffer("cutoff", torch.tensor([-2.0]))

    def late_mask(self, state):
        y = self.readout(F.relu(self.late(F.normalize(state, dim=-1) * 16)))
        return y[:, 0] > self.cutoff


def train(args):
    torch.set_num_threads(3)
    torch.manual_seed(466)
    rng = random.Random(466)
    replay = args.cache / "stackchan-slm-v4/data-4"
    tok = Tokenizer.from_file(str(replay / "tokenizer.json"))
    net = RoutedLM().eval().cuda()
    net.load_state_dict(
        load_file(str(args.models[0] / "model.safetensors")), strict=False
    )

    def prompts(pairs):
        return np.array([dialogue_row(tok, q, a)[0] for q, a in pairs])

    def select(x, n):
        return x[rng.choices(range(len(x)), k=n), :36]

    positive = prompts(list(examples(rng)))
    negative = np.concatenate(
        [
            select(np.load(replay / "dialogue-train.npy"), 9000),
            select(np.load(args.cache / "stackchan-slm-v5/pairs.npz")["x"], 3000),
            select(prompts(list(previous_examples(rng))), 5000),
            select(prompts(list(rows(rng))), 4000),
        ]
    )

    @torch.no_grad()
    def features(x):
        ids = torch.as_tensor(x[:, :36], device="cuda", dtype=torch.long)
        states = []
        for part in ids[(ids == 2).sum(1) == 1].split(384):
            z = net.emb(part) + net.pos(torch.arange(36, device="cuda"))
            for b in net.blocks[:3]:
                z = b(z)
            states.append(F.normalize(z[part == 2], dim=-1) * 16)
        return torch.cat(states)

    pos, neg = map(features, (positive, negative))

    def draw(x):
        return x[torch.randint(len(x), (256,), device="cuda")]

    opt = torch.optim.AdamW([net.late.weight, net.readout.weight], lr=0.012)
    labels = torch.arange(512, device="cuda").lt(256).float()
    for i in range(950):
        batch = torch.cat((draw(pos), draw(neg)))
        logit = net.readout(F.relu(net.late(batch))).flatten()
        loss = F.binary_cross_entropy_with_logits(logit, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    for folder in args.models:
        state = load_file(str(folder / "model.safetensors"))
        net.load_state_dict(state, strict=False)
        net.cpu()
        for threshold in args.thresholds:
            net.cutoff.fill_(threshold)
            out = folder / f"gate{threshold:g}"
            out.mkdir(exist_ok=True)
            save_file(net.state_dict(), str(out / "model.safetensors"))
            print(out, export(net, tok, out / "model.bin"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[-4, -2, 0])
    train(parser.parse_args())
