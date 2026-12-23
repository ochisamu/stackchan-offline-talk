"""Simulate indoor reflections and the measured two-mic noise floor."""

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve, firwin2, lfilter

# Median spectral density in broad bands measured on the paired unit.
EDGES = np.array([31, 93, 187, 312, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 7000, 8000])
DB = np.array(
    [0.0, -3.3, -4.1, -5.9, -10.2, -12.8, -12.7, -13.1, -15.4, -17.8, -16.9, -15.0, -18.8, -15.2]
)


def simulate(x, rng, strong=False):
    if not x.size or x.size % 320 or not np.isfinite(x).all() or not x.std():
        raise ValueError("Expected nonconstant 16 kHz audio padded to 20 ms frames")
    # Undo the DC blocker used in the clean set, then apply it once to the mix.
    x = lfilter([1.0, -0.95], [1.0, -1.0], x)
    x -= np.mean(x)
    rt = rng.uniform(0.18, 0.58) if not strong else rng.uniform(0.48, 0.76)
    t = np.arange(int(16000 * rt)) / 16000
    tail = rng.standard_normal(len(t)) * np.exp(-6.91 * t / rt)
    tail[:400] = 0
    tail = lfilter([0.35], [1.0, -0.65], tail)
    tail *= rng.uniform(0.12, 0.42) / np.linalg.norm(tail)
    for _ in range(6):
        j = rng.integers(45, 800)
        tail[j] += rng.choice([-1.0, 1.0]) * rng.uniform(0.09, 0.38) * np.exp(-4 * t[j] / rt)
    tail[0] = 1.0
    x = fftconvolve(x, tail)[: len(x)]
    freq = np.r_[0, (EDGES[:-1] + EDGES[1:]) / 2, 8000]
    db = DB + rng.normal(0, 2, len(DB))
    noise_filter = firwin2(257, freq, 10 ** (np.r_[db[0], db, db[-1]] / 20), fs=16000)
    noise = lfilter(noise_filter, [1.0], rng.standard_normal(len(x)))
    snr = rng.uniform(11.0, 26.0) if not strong else rng.uniform(9.0, 16.0)
    x = x / x.std() * (82.5 * 10 ** (snr / 20)) + noise / noise.std() * 82.5
    x = np.clip(np.rint(x), -32768, 32767)
    x -= np.mean(x[:32000]).round()
    gain = min(
        20 / 32768.0, 0.10 / np.std(x.reshape(-1, 320), axis=1).max(), 0.90 / np.abs(x).max()
    )
    return np.clip(lfilter([1.0, -1.0], [1.0, -0.95], x) * gain, -0.95, 0.95).astype("<f4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=31227)
    parser.add_argument("--strong", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = (args.source / "ref").read_text().splitlines()
    for i, row in enumerate(rows):
        name = row.split()[0]
        if not name.endswith(".f32") or Path(name).name != name:
            raise ValueError("Expected a local .f32 filename")
        x = np.fromfile(args.source / name, dtype="<f4")
        y = simulate(x, np.random.default_rng(args.seed + i), args.strong)
        y.tofile(args.output / name)
    (args.output / "ref").write_text("\n".join(rows) + "\n")
