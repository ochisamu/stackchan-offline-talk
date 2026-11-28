"""Train paired name corrections and optionally penalize the rejected name's first different token."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from dataset import BASE, HERE, LAB, OUT, V4
import train as core


def span_targets(xs, ys, tokenizer):
    """Map a unique literal name to its first/last prompt tokens, including boundary merges."""
    strings = [tokenizer.id_to_token(i) for i in range(tokenizer.get_vocab_size())]
    result = np.full((len(xs), 2), -100, dtype=np.int16)
    for i, (x, y) in enumerate(zip(xs, ys)):
        sep = int(np.flatnonzero(x == 2)[0])
        words = [strings[t] for t in x[1:sep]]
        question = "".join(words)
        answer = "".join(strings[t] for t in y if t >= 5)
        name = answer.removesuffix("だね")
        begin = question.find(name)
        if begin < 0 or question.find(name, begin + 1) >= 0:
            continue
        end = begin + len(name) - 1
        offset = 0
        for j, word in enumerate(words, start=1):
            if offset <= begin < offset + len(word):
                result[i, 0] = j
            if offset <= end < offset + len(word):
                result[i, 1] = j
            offset += len(word)
    return result


def train(args):
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(9021)
    torch.set_num_threads(4)
    core.D, core.H, core.FF, core.V, core.T = 256, 8, 768, 1024, 96

    def network(path, dropout):
        model = core.LM(dropout).cuda()
        model.load_state_dict(load_file(str(path)))
        return model

    model = network(args.start, 0.06)
    teacher = network(BASE / "model.safetensors", 0).eval().requires_grad_(False)
    replay = V4 / "data-4"

    def tensor(array):
        return torch.as_tensor(array, dtype=torch.long, device="cuda")

    y_host = np.load(replay / "labels-train.npy")
    # Only sample complete replay examples within the working length.
    length = 71
    keep = (y_host[:, length:] == -100).all(axis=1)
    prior_x = tensor(np.load(replay / "dialogue-train.npy")[:, :length])
    prior_y = tensor(y_host[:, :length])
    mix = json.loads((replay / "mix.json").read_text())
    rownum = np.arange(len(keep))
    augmented = tensor(np.flatnonzero(keep & (rownum >= mix["teacher_offset"])))
    everyday = tensor(np.flatnonzero(keep & (rownum < mix["replay"])))
    learned = tensor(np.flatnonzero(keep & (rownum >= mix["replay"]) & (rownum < mix["teacher_offset"])))
    tok = Tokenizer.from_file(str(replay / "tokenizer.json"))
    wanted = {
        tuple(tok.encode(line.split("\t")[1]).ids + [3])
        for line in (HERE.parent / "device.tsv").read_text().splitlines()
    }
    device = tensor(
        [
            i
            for i in range(mix["replay"], mix["teacher_offset"])
            if keep[i] and tuple(y_host[i][y_host[i] != -100]) in wanted
        ]
    )
    pairs = np.load(args.pairs)
    names, targets, pos, foil = (tensor(pairs[k]) for k in ("x", "y", "position", "foil"))

    def sample(rows, n):
        return rows[torch.randint(len(rows), (n,), device="cuda")]

    def kl(pred, teacher_logits):
        t = 1.6
        return (
            F.kl_div(
                F.log_softmax(pred.float() / t, -1),
                F.softmax(teacher_logits.float() / t, -1),
                reduction="batchmean",
            )
            * t
            * t
        )

    params = list(model.parameters())
    if args.span:
        pointer = torch.nn.Linear(core.D, core.D * 2, bias=False).cuda()
        spans = tensor(span_targets(pairs["x"], pairs["y"], tok))
        params += list(pointer.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.025)
    stats = []
    for step in range(1, args.steps + 1):
        # Neighboring rows keep both assignments of the same two names in the batch.
        pair_ids = torch.randint(len(names) // 2, (24,), device="cuda") * 2
        ni = torch.stack((pair_ids, pair_ids + 1), dim=-1).flatten()
        ri = torch.cat((sample(augmented, 20), sample(everyday, 20), sample(learned, 12), sample(device, 12)))
        ry = prior_y[ri]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            inputs = torch.cat((prior_x[ri], names[ni]))
            if args.span:
                logits, hidden = model(inputs, return_hidden=True)
                nh = hidden[len(ri) :]
                sep = (names[ni] == 2).long().argmax(1)
                query = pointer(nh[torch.arange(len(ni), device="cuda"), sep]).reshape(len(ni), 2, core.D)
                span_logits = nh.matmul(query.transpose(1, 2)) / math.sqrt(core.D)
            else:
                logits = model(inputs)
            soft = teacher(prior_x[ri])
        valid = ry != -100
        first = valid & (valid.long().cumsum(1) == 1)
        retention = kl(logits[: len(ri)][valid], soft[valid]) + kl(logits[: len(ri)][first], soft[first])
        nl = logits[len(ri) :]
        task = F.cross_entropy(nl.float().flatten(0, 1), targets[ni].flatten())
        replay_loss = F.cross_entropy(logits[20 : len(ri)].float().flatten(0, 1), ry[20:].flatten())
        loss = task + 0.6 * replay_loss + args.anchor * retention
        if args.span:
            positions = torch.arange(length, device="cuda")[None, :]
            invalid = (positions == 0) | (positions >= sep[:, None])
            scores = span_logits.float().masked_fill(invalid[:, :, None], -1e4)
            loss = loss + args.span * F.cross_entropy(
                scores.transpose(1, 2).reshape(-1, length), spans[ni].flatten()
            )
        if args.ul:
            selected = nl[torch.arange(len(ni), device="cuda"), pos[ni]].float()
            # -log(1 - p_wrong) via logsumexp avoids saturated gradients near p_wrong=1.
            all_norm = selected.logsumexp(-1)
            alt_norm = selected.scatter(1, foil[ni, None], float("-inf")).logsumexp(-1)
            loss = loss + args.ul * (all_norm - alt_norm).mean()
        opt.param_groups[0]["lr"] = (
            args.lr * min(step / 120, 1) * (0.20 + 0.80 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1)
        opt.step()
        if step % args.interval == 0 or step == args.steps:
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
                str(args.out / f"step-{step}.safetensors"),
            )
            event = dict(step=step, ce=round(task.item(), 4), retention=round(retention.item(), 4))
            stats.append(event)
            print(event, flush=True)
    (args.out / "settings.json").write_text(
        json.dumps(dict(args=vars(args), stats=stats), default=str, indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--pairs", type=Path, default=OUT / "pairs.npz")
    p.add_argument("--start", type=Path, default=BASE / "model.safetensors")
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--interval", type=int, default=800)
    p.add_argument("--lr", type=float, default=0.00012)
    p.add_argument("--span", type=float, default=0.0)
    p.add_argument("--ul", type=float, default=0.0)
    p.add_argument("--anchor", type=float, default=1.0)
    train(p.parse_args())
