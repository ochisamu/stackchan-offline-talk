"""Fit a 4-bit residual for the original six-layer model's kana projection."""

import argparse
import hashlib
import io
import itertools
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from build_long_kana import normalize, readings

ROWS = np.r_[12:36, 37:82, 83:85]
MANIFEST = "b3f4ff5ed42393454a8ea42da8c5ab740134b02152bc4955672154535fa20df1"


def prepare(train, validation, output):
    import pyarrow.parquet as pq
    import soundfile as sf
    from scipy.signal import lfilter

    def texts(path):
        return set(pq.read_table(path, columns=["raw_transcription"]).column(0).to_pylist())

    def digest(text):
        return hashlib.sha256(text.encode()).hexdigest()

    keys = [t for t in sorted(texts(train) - texts(validation)) if digest(t)[0] != "0"]
    labels = dict(zip(keys, readings(train, validation), strict=True))
    output.mkdir(parents=True, exist_ok=False)
    seen = set()
    rows = []
    for batch in pq.ParquetFile(train).iter_batches(batch_size=16):
        for sample in batch.to_pylist():
            key = sample["raw_transcription"]
            if key not in labels or key in seen:
                continue
            x, sr = sf.read(io.BytesIO(sample["audio"]["bytes"]), dtype="float32")
            if sr != 16000:
                raise ValueError(sr)
            if not 48000 <= len(x) <= 184000:
                continue
            x -= x.mean()
            peak = np.std(x[:len(x)//320*320].reshape(-1, 320), axis=1).max()
            gain = min(20, .10/peak, .90/np.abs(x).max())
            x = np.clip(lfilter([1, -1], [1, -.95], x)*gain, -.95, .95)
            name = f"t{len(seen):04d}.f32"
            np.pad(x, (0, -len(x) % 320)).astype("<f4").tofile(output / name)
            rows.append(f"{name}\t{labels[key]}\t{digest(key)}\n")
            seen.add(key)
    manifest = "".join(rows).encode()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError("Unexpected training split or G2P version")
    (output / "ref").write_bytes(manifest)


def targets(label, logits, vocab, ids):
    # Keep the head's spelling of matching sounds, including long vowels.
    ref = normalize(label)
    best = "".join(vocab[k] for k, _ in itertools.groupby(logits.argmax(1))
                   if k not in (0, 1, 86))
    target = list(label)
    for i, ch in enumerate(label):
        if ch == "ー":
            target[i] = {"お": "う", "え": "い"}.get(ref[i], ref[i])
    for op in Levenshtein.opcodes(normalize(best), ref):
        if op.tag == "equal":
            target[op.dest_start:op.dest_end] = best[op.src_start:op.src_end]
    return [ids[c] for c in target]


def load(config, manifest, traces):
    vocab = json.loads(config.read_text())["kana_tokens"]
    vocab = [chr(ord(c)-96) if "ァ" <= c <= "ヶ" else c for c in vocab]
    ids = {c: i for i, c in enumerate(vocab)}
    if len(ids) != 87 or [vocab[i] for i in (12,36,82,85)] != list("かっをー"):
        raise ValueError("Unexpected kana vocabulary")
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != MANIFEST:
        raise ValueError("Unexpected label manifest")
    enc, logits, labels = [], [], []
    with traces.open("rb") as f:
        for row in manifest.read_text().splitlines():
            frames, = struct.unpack("<i", f.read(4))
            if not 1 <= frames <= 320:
                raise ValueError("Unexpected trace length")
            z = np.fromfile(f, "<f4", frames*87).reshape(frames, 87)
            enc.append(np.fromfile(f, "<f4", frames*256).reshape(frames, 256))
            logits.append(z)
            labels.append(targets(row.split("\t")[1], z, vocab, ids))
        if f.read(1):
            raise ValueError("Trailing trace rows")
    return enc, logits, labels


def train(enc, logits, labels, *, initial=None):
    def pad(rows):
        return torch.nn.utils.rnn.pad_sequence(
            [torch.as_tensor(row) for row in rows], batch_first=True
        ).cuda()

    torch.set_num_threads(1)
    x, base, y = pad(enc), pad(logits), pad(labels).int()
    nt = torch.tensor(list(map(len, enc)))
    ny = torch.tensor(list(map(len, labels)))
    valid = torch.arange(x.size(1), device="cuda")[None, :] < nt.cuda()[:, None]
    room = initial is not None
    torch.manual_seed(301 if room else 3001)
    if room:
        delta = torch.tensor(initial, device="cuda", requires_grad=True)
        # Only the rows that ship in the firmware participate in the second fit.
        mask = torch.zeros(87, 1, device="cuda")
        mask[ROWS] = 1.
    else:
        delta = torch.zeros(87, 256, device="cuda", requires_grad=True)
    opt = torch.optim.AdamW([delta], lr=.003 if room else .0025)
    prior = .05 if room else .2
    teacher = (base / 2).softmax(-1)
    snapshots = []
    for epoch in range(4):
        for subset in torch.randperm(len(enc)).split(32):
            idx = subset.cuda()
            z = base[idx] + F.linear(x[idx], delta * mask if room else delta)
            kl = F.kl_div((z/2).log_softmax(-1), teacher[idx], reduction="none")
            kl = (kl.sum(2) * valid[idx]).sum(1) * 4
            ce = F.ctc_loss(z.log_softmax(-1).transpose(0, 1).contiguous(),
                            y[idx], nt[subset], ny[subset], reduction="none", zero_infinity=True)
            loss = ((ce + prior*kl) / ny[subset].cuda()).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([delta], 1.)
            opt.step()
        if epoch:
            snapshots.append(delta.detach().cpu().numpy())
    return np.mean(snapshots, axis=0)


def export(delta):
    d = delta[ROWS]
    scales = np.maximum(np.abs(d).max(axis=1)/7, 1.e-9)
    q = np.rint(d/scales[:, None]).astype("i1")
    if not np.isfinite(d).all() or np.abs(q).max() > 7:
        raise ValueError("Invalid head adjustment")
    p = (q+7).astype("u1")
    packed = (p[:, ::2] | (p[:, 1::2] << 4)).flatten()
    print("// FLEURS ja_jp train, CC BY 4.0. See ../distill/README.md.")
    print("// Generated by distill/adapt_head.py for the paired 6-layer encoder.")
    for name, ty, n, data in (
        ("delta_scales", "float", 6, [f"{x:.9g}f" for x in scales*.5]),
        ("delta_packed", "uint8_t", 20, list(map(str, packed))),
    ):
        print(f"constexpr {ty} {name}[] = {{")
        for i in range(0, len(data), n):
            print("    " + ", ".join(data[i:i+n]) + ",")
        print("};")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    fit = sub.add_parser("train")
    for key in ("train", "validation", "output"):
        prep.add_argument(key, type=Path)
    for key in ("config", "manifest", "traces"):
        fit.add_argument(key, type=Path)
    fit.add_argument("--room-traces", type=Path,
                     help="paired augmented traces in the same order as the clean input")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.train, args.validation, args.output)
    else:
        enc, logits, labels = load(args.config, args.manifest, args.traces)
        if args.room_traces:
            augmented, noisy_logits, _ = load(args.config, args.manifest, args.room_traces)
            if list(map(len, enc)) != list(map(len, augmented)):
                raise ValueError("Clean and augmented frame counts differ")
        delta = train(enc, logits, labels)
        if args.room_traces:
            # Keep the clean spelling targets. Export halves the sum, giving
            # equal weight to the deployed clean adjustment and the room fit.
            clean = delta * .5
            delta = clean + train(augmented, noisy_logits, labels, initial=clean)
        export(delta)
