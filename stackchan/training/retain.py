"""Continue adaptation with the frozen teacher’s next-token distribution on replay prompts."""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from prepare import HERE, LAB, OUTPUT
from tokenizers import Tokenizer

sys.path.insert(0, str(LAB / "tiny_lm"))
import train as core


def train(data, start, teacher_path, out, steps, focus_device):
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(1127)
    torch.set_num_threads(3)
    core.D, core.H, core.FF, core.V, core.T = 256, 8, 768, 1024, 96
    def load_model(path, dropout):
        model = core.LM(dropout).cuda()
        model.load_state_dict(load_file(str(path)))
        return model
    model = load_model(start, .075)
    teacher = load_model(teacher_path, 0).eval().requires_grad_(False)
    x = torch.tensor(np.load(data / "dialogue-train.npy")[:, :-1], device="cuda", dtype=torch.long)
    y = torch.tensor(np.load(data / "labels-train.npy"), device="cuda", dtype=torch.long)
    mix = json.loads((data / "mix.json").read_text())
    n_replay, offset = mix["replay"], mix["teacher_offset"]
    if focus_device:
        tok = Tokenizer.from_file(str(data / "tokenizer.json"))
        wanted = {tuple(tok.encode(line.split("\t")[1]).ids + [3])
                  for line in (HERE / "device.tsv").read_text().splitlines()}
        labels = np.load(data / "labels-train.npy")
        indices = [i for i in range(n_replay, offset) if tuple(labels[i][labels[i] != -100]) in wanted]
        device_rows = torch.tensor(indices, device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=.00008, weight_decay=.04)
    for step in range(1, steps + 1):
        opt.param_groups[0]["lr"] = .00008 * min(1, step / 120) * (.2 + .8 * .5 * (1 + math.cos(math.pi * step / steps)))
        aug = torch.randint(offset, len(x), (32,), device="cuda")
        replay = torch.randint(n_replay, (24,), device="cuda")
        new = torch.randint(n_replay, offset, (24,), device="cuda")
        batch = torch.cat([aug, replay, new])
        if focus_device:
            device = device_rows[torch.randint(len(device_rows), (20,), device="cuda")]
            batch = torch.cat([batch, device])
        xb, yb = x[batch], y[batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb)
            prior = teacher(xb[:56])
        # KL on all response positions plus extra weight on the first position, where
        # unrelated canned replies often diverge. Augmented inputs get only teacher targets.
        mask = yb[:56] != -100
        first = mask & (mask.long().cumsum(1) == 1)
        def imitate(mask):
            t = 1.7
            prior_prob = F.softmax(prior[mask].float() / t, dim=-1)
            current = F.log_softmax(logits[:56][mask].float() / t, dim=-1)
            return F.kl_div(current, prior_prob, reduction="batchmean") * t * t
        loss = F.cross_entropy(logits[32:].float().flatten(0, 1), yb[32:].flatten())
        loss = loss + 1.25 * imitate(mask) + 1.25 * imitate(first)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()
        if step % 700 == 0 or step == steps:
            save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
                      str(out / f"step-{step}.safetensors"))
            print(f"step={step} objective={float(loss.detach()):.4f}", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("start", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=OUTPUT / "data-2")
    parser.add_argument("--teacher", type=Path, default=LAB / ".cache/slm-v3-merge-0.65/model.safetensors")
    parser.add_argument("--focus-device", action="store_true")
    parser.add_argument("--steps", type=int, default=2100)
    args = parser.parse_args()
    train(args.data, args.start, args.teacher,
          args.out, args.steps, args.focus_device)
