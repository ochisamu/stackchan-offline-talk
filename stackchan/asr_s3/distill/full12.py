"""Quantize the original twelve encoder blocks for K151. No student or alternate path."""

import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np
from extend import split
from safetensors.numpy import load_file
from share import read, write
from student import Model


def fit(w):
    # Alternating least squares with a separate affine scale per output channel.
    mu = w.mean(1, keepdims=True)
    step = w.std(1, keepdims=True) * 0.586
    lo = mu - step * 3.5
    for _ in range(7):
        q = ((w - lo) / np.maximum(step, 1e-10)).round().clip(0, 7)
        qm = q.mean(1, keepdims=True)
        step = ((q - qm) * w).sum(1, keepdims=True) / np.maximum(
            ((q - qm) ** 2).sum(1, keepdims=True), 1e-10
        )
        lo = mu - step * qm
    return q.astype("u1"), np.vstack([step.T, lo.T])


def pack3(q):
    # A tile of 128 unsigned weights is stored in three 16-byte vectors.
    a, b, c, d, e, f, g, h = q.reshape(-1, 8, 16).transpose(1, 0, 2)
    x = a | (b << 3) | ((g & 3) << 6)
    y = c | (d << 3) | ((h & 3) << 6)
    z = e | (f << 3) | ((g & 4) << 4) | ((h & 4) << 5)
    check = np.stack(
        [
            x & 7,
            (x >> 3) & 7,
            y & 7,
            (y >> 3) & 7,
            z & 7,
            (z >> 3) & 7,
            (x >> 6) | ((z >> 4) & 4),
            (y >> 6) | ((z >> 5) & 4),
        ],
        axis=1,
    )
    if check.tobytes() != q.tobytes():
        raise ValueError("Q3 round trip")
    return np.stack([x, y, z], axis=1).tobytes()


def build(source, twelve, out):
    if (
        hashlib.sha256(twelve.read_bytes()).hexdigest()
        != "9df5753ee9681698281c6a697d23c4a817dafc1201b41eb8eff57b749355b4b9"
    ):
        raise ValueError("expected the original 12-layer K151 Q4 conversion")
    raw = source / "model.safetensors"
    if (
        hashlib.sha256(raw.read_bytes()).hexdigest()
        != "6378aa24c831f9c434f64a1d6a0872f0bc737d952b0146788dac3ce676b6557e"
    ):
        raise ValueError("unexpected chibi-asr checkpoint")
    weights = load_file(raw)
    m = Model(twelve)
    for k, (v, scale) in m.data.items():
        if scale is not None and k.startswith("blocks."):
            m.data[k] = fit(weights[k])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rows.bin"
        m.save(path, list(range(12)))
        tensors, cfg = read(path)
    for k, (dims, blob, scale, g) in tensors.items():
        if dims[0] == 4 and k.startswith("blocks."):
            if dims[-1] not in (256, 1024):
                raise ValueError(k)
            tensors[k] = ((3, *dims[1:]), pack3(m.data[k][0]), scale, g)
    out.mkdir(exist_ok=True, parents=True)
    joined = out / "host-only.bin"
    write(tensors, cfg + b"\nrow_bits\t3\n", joined, 0x800000)
    split(joined, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("twelve", type=Path)
    p.add_argument("out", type=Path)
    build(**vars(p.parse_args()))
