import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pyopenjtalk
from scipy.signal import lfilter, resample_poly


def texts(file):
    return set(pq.read_table(file, columns=["raw_transcription"]).column(0).to_pylist())


def reading(text):
    return "".join(
        chr(ord(c) - 96) if c != "ー" else c
        for c in pyopenjtalk.g2p(text, kana=True)
        if "ァ" <= c <= "ヶ" or c == "ー"
    )


if __name__ == "__main__":
    train = texts(sys.argv[1]) - texts(sys.argv[2])
    lines = sorted(
        t for t in train if not hashlib.sha256(t.encode()).hexdigest().startswith("0")
    )
    Path("audio").mkdir(exist_ok=True)
    rng = np.random.default_rng(1713)
    for i, line in enumerate(map(reading, lines[:850])):
        n = rng.integers(6, 20)
        off = rng.integers(max(1, len(line) - n))
        text = line[off : off + n].lstrip("っーゃゅょぁぃぅぇぉ")
        if not text:
            continue
        y, sr = pyopenjtalk.tts(
            text, speed=rng.uniform(0.83, 1.29), half_tone=rng.uniform(-5, 4)
        )
        x = resample_poly(y.astype("f4") / 32768, 16000, sr)
        if len(x) < 400:
            continue
        x = np.pad(x * (0.05 / max(1e-5, x.std())), (12800, 12800))
        for delay in rng.integers(90, 610, size=4):
            x[delay:] += rng.uniform(-0.24, 0.24) * x[:-delay]
        noise = lfilter([1], [1, -0.73], rng.normal(size=len(x)))
        x += rng.uniform(0, 0.004) * noise / noise.std()
        r = subprocess.run(
            [sys.argv[3]],
            input=x.astype("f4").tobytes(),
            capture_output=True,
            check=True,
        )
        Path(f"audio/s{i:04}.f32").write_bytes(r.stdout)
