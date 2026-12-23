"""Adapt the turn-boundary loop to changes of state, negation and paraphrases."""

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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "conversation9"))
from depth import AdaptiveLM, core
from loop import LoopLM, contrasts, dialogue_row, export, rows


def examples(rng):
    omit = {
        s.split("\t")[-1]
        for f in (
            HERE / "cases.tsv",
            HERE.parent / "conversation9/dev.tsv",
            HERE.parent / "conversation9/held.tsv",
            HERE.parent / "conversation7/held.tsv",
            HERE.parent / "conversation7/probes.tsv",
        )
        for s in f.read_text().splitlines()
    }
    common = [
        "",
        "",
        "ねえ",
        "あのね",
        "すたっくちゃん",
        "ちょっと",
        "なんだか",
        "さっきから",
        "きょうは",
        "きょうわ",
        "ぼく",
    ]
    pre = {
        "ill": [
            "あさから",
            "きのうより",
            "ずっと",
            "また",
            "けさから",
            "だいぶ",
            "さっきより",
            "きのうから",
        ],
        "better": ["やすんだら", "ねたら", "きのうは", "さっきまで", "きのうわ"],
        "hunger": ["おひるから", "あさから", "もう", "いまは", "いっぱいあるいて", "しごとで"],
        "full": ["ごはんを", "おやつを", "きょうはもう", "おひるを"],
    }
    dialog = [
        "ねるまえに",
        "ねむいけど",
        "ねるまえにちょっと",
        "もうおそいけど",
        "つかれたけど",
        "つかれてるから",
        "ごはんのまえに",
        "しごとがおわったら",
        "あしたはやいけど",
        "おふろにはいるまで",
        "ごめんね",
        "いろいろあって",
        "さびしいから",
        "いそがしいから",
        "つかれたから",
        "いまは",
        "ぼくは",
        "こんどにするから",
    ]
    groups = {}
    for line in (HERE / "patterns.tsv").read_text().splitlines():
        topic, answer, parts = line.split("\t")
        for words in itertools.product(*(s.split("|") for s in parts.split())):
            groups.setdefault(topic, []).append(("".join(words).replace("~", ""), answer))
    for topic, items in groups.items():
        for text, answer in rng.choices(items, k=960):
            prefix = rng.choice(common + pre.get(topic, dialog))
            end = (
                ""
                if text.endswith(("です", "よ", "な", "だ", "ね", "さ", "いで", "して"))
                else rng.choice(["", "", "", "なあ", "よ", "ね", "んだ", "んだよ", "んだけど"])
            )
            q = prefix + text + end
            if q not in omit:
                yield q, answer


def train(args):
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    replay = args.cache / "stackchan-slm-v4/data-4"
    tok = Tokenizer.from_file(str(replay / "tokenizer.json"))
    args.out.mkdir(parents=True, exist_ok=False)
    weights = load_file(str(args.parent / "model.safetensors"))
    teacher = LoopLM(1).eval().cuda()
    teacher.load_state_dict(weights)
    plain = core.LM().eval().requires_grad_(False).cuda()
    plain.load_state_dict(weights, strict=False)
    student = AdaptiveLM()
    student.from_parent(weights)
    student.cuda()
    teacher.requires_grad_(False)

    def tensors(x, y):
        x, y = np.asarray(x), np.asarray(y)
        ok = (y[:, 36:] == -100).all(axis=1) & ((x[:, :36] == 2).sum(1) == 1)
        return tuple(torch.as_tensor(v[ok, :36], device="cuda", dtype=torch.long) for v in (x, y))

    def pairs(items):
        return tensors(*zip(*(dialogue_row(tok, q, a) for q, a in items)))

    new = pairs(examples(rng))
    keep = list(rows(random.Random(445)))
    for flags in [(True, True), (True, True, "all"), (True, True, "all", True)]:
        for items in contrasts(*flags).values():
            keep.extend(rng.choices(items, k=160))
    keep = pairs(keep)
    old = tensors(*(np.load(replay / (k + "-train.npy")) for k in ("dialogue", "labels")))
    names = np.load(args.cache / "stackchan-slm-v5/pairs.npz")
    device = tensors(names["x"], names["y"])

    def sample(data, n):
        idx = torch.randint(len(data[0]), (n,), device="cuda")
        return [v[idx] for v in data]

    groups = []
    for prefix, lr in [
        (("blocks.0", "blocks.1", "pos", "emb"), args.lr * 0.15),
        (("blocks.2", "blocks.3", "norm"), args.lr),
        (("gates", "down", "up", "step_embed"), args.adapter),
        (("router", "exit_scores"), 0.003),
    ]:
        groups.append(
            {"params": [v for k, v in student.named_parameters() if k.startswith(prefix)], "peak": lr}
        )
    opt = torch.optim.AdamW(groups, weight_decay=0.025, fused=True)
    for i in range(1, args.steps + 1):
        for group in opt.param_groups:
            group["lr"] = (
                group["peak"] * min(1, i / 25) * (0.55 + 0.45 * math.cos(math.pi * i / args.steps))
            )
        x, y = [
            torch.cat(z)
            for z in zip(sample(old, 30), sample(device, 10), sample(keep, 24), sample(new, 32))
        ]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ref = teacher(x[:64])
            base = plain(x[:64])
            sep = (x[:64] == 2).long().argmax(1)
            idx = torch.arange(64, device="cuda")
            first = ref[idx, sep].float()
            cheap = base[idx, sep].float()
            # Divergence on the first generated distribution is a soft label for
            # the first refinement. New contrast pairs train the second one.
            gap = (first.softmax(-1) - cheap.softmax(-1)).abs().sum(1)
            need = (gap * 4).clamp(0, 1)
            depth = torch.cat([(need > torch.rand_like(need)).long(), torch.full((32,), 2, device="cuda")])
            # Teach late passes the old behavior as well, even when the router
            # would normally exit early. This limits damage from a routing error.
            replay_choice = torch.rand(64, device="cuda")
            depth[:64] = torch.where(replay_choice < args.deep, 2, depth[:64])
            logits, scores = student(x, depth)
        lbl = torch.stack(
            [torch.cat([need, need.new_ones(32)]), torch.cat([need.new_zeros(64), need.new_ones(32)])], 1
        )
        route = F.binary_cross_entropy_with_logits(scores.float(), lbl)
        ce = F.cross_entropy(logits[64:].float().flatten(0, 1), y[64:].flatten())
        target = (y[:64] != -100).float()
        w = target * (1 + 3 * (target.cumsum(1) == 1))
        temp = 1.6
        kl = F.kl_div(
            F.log_softmax(logits[:64].float() / temp, -1),
            F.softmax(ref.float() / temp, -1),
            reduction="none",
        ).sum(-1)
        loss = route + ce + args.retain * temp**2 * (kl * w).sum() / w.sum()
        loss.backward()
        if args.lock:
            # Freeze first-pass projections. The shared gate tensor still
            # receives AdamW decay on the masked first row.
            student.gates.grad[0].zero_()
            student.step_embed.grad[0].zero_()
            for layer in (student.up[0], student.down[0]):
                layer.weight.grad = None
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if i in (100, 240, 400, args.steps):
            folder = args.out / str(i)
            folder.mkdir()
            packed = AdaptiveLM().eval()
            packed.load_state_dict(student.state_dict())
            save_file(packed.state_dict(), str(folder / "model.safetensors"))
            export(packed, tok, folder / "model.bin")
            print(i, round(ce.item(), 4), round(loss.item(), 4), flush=True)

    # Apply calibration once, after training. Leave raw checkpoints intact.
    out = args.out / "packed"
    out.mkdir()
    packed.thresholds[:] = torch.tensor([-4.5, 1.5])
    with torch.no_grad():
        packed.gates[1].mul_(0.65)
        packed.up[1].weight.mul_(0.65)
    save_file(packed.state_dict(), str(out / "model.safetensors"))
    print(export(packed, tok, out / "model.bin"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for f in ("cache", "parent", "out"):
        parser.add_argument(f, type=Path)
    parser.add_argument("--steps", type=int, default=850)
    parser.add_argument("--lock", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--deep", type=float, default=0.65)
    parser.add_argument("--lr", type=float, default=0.0)
    parser.add_argument("--adapter", type=float, default=0.005)
    parser.add_argument("--retain", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=451)
    train(parser.parse_args())
