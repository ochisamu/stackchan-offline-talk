"""Adapt only the two tied input/output embeddings for evening greetings."""
from pathlib import Path
import argparse
import sys
import hashlib

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tiny_lm'))
from prepare_bpe import dialogue_row
from export_bpe import export
import train as core


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('parent', type=Path)
    parser.add_argument('tokenizer', type=str)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if hashlib.sha256((args.parent / 'model.bin').read_bytes()).hexdigest() != '38e334e6c2f868812f37035156ccb68729c72a7955aadea813ff4b686950c260':
        parser.error('expected the conversation7 checkpoint')
    torch.manual_seed(43)
    torch.set_num_threads(3)
    core.D, core.H, core.FF, core.V, core.T = 256, 8, 768, 1024, 96
    model = core.LM().eval().requires_grad_(False)
    model.load_state_dict(load_file(str(args.parent / 'model.safetensors')))
    tok = Tokenizer.from_file(args.tokenizer)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    rows = [dialogue_row(tok, prefix + greeting, answer)
            for prefix in ('', '', '', 'ねえ', 'すたっくちゃん', 'やあ', 'あのね')
            for greeting, answer in [('こんばんわ', 'こんばんわ。きょおもおつかれさま'),
                                     ('こんばんは', 'こんばんわ。きょおもおつかれさま'),
                                     ('こんにちわ', 'こんにちわ。きょおもよろしくね'),
                                     ('こんにちは', 'こんにちわ。きょおもよろしくね'),
                                     ('おはよお', 'おはよお。きょおもよろしくね')]]
    x, y = [torch.tensor(r, device=device)[:, :32] for r in zip(*rows)]
    assert all(all(i == -100 for i in labels[32:]) for _, labels in rows)
    emb = model.emb.weight.requires_grad_(True)
    mask = torch.zeros_like(emb)
    mask[[tok.token_to_id(t) for t in ('こんばん', 'こんばんわ')]] = 1
    opt = torch.optim.Adam([emb], lr=.003)
    for _ in range(120):
        opt.zero_grad()
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        loss.backward()
        emb.grad.mul_(mask)
        opt.step()
    args.out.mkdir(parents=True, exist_ok=True)
    save_file(model.state_dict(), str(args.out / 'model.safetensors'))
    print(export(model, tok, args.out / 'model.bin'))


if __name__ == '__main__':
    main()
