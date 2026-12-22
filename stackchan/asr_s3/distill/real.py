"""Make fixed training crops from the Japanese FLEURS train split."""

import argparse
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import lfilter

parser = argparse.ArgumentParser()
parser.add_argument("parquet", type=Path)
parser.add_argument(
    "--long",
    action="store_true",
    help="Extract 512 longer training examples in a separate directory",
)
args = parser.parse_args()
p = args.parquet
with p.open("rb") as f:
    assert (
        hashlib.file_digest(f, "sha256").hexdigest()
        == "74c0f2455b71cac7a9aaa4474f93df1d773d545d9f9ef56fc21dc30a8c42ea52"
    )
rng = np.random.default_rng(2205)
Path("audio").mkdir(exist_ok=True)
i = 0
for batch in pq.ParquetFile(p).iter_batches(batch_size=12):
    for row in batch.to_pylist():
        x, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        assert sr == 16000
        if len(x) < 16000:
            continue
        width = (
            int(rng.integers(240, 390) if args.long else rng.integers(70, 187)) * 320
        )
        start = rng.integers(max(1, len(x) - width + 1))
        x = x[start : start + width].copy()
        x -= x.mean()
        if x.std() < 0.0001:
            continue
        g = min(
            20,
            0.10 / np.std(x[: len(x) // 320 * 320].reshape(-1, 320), axis=1).max(),
            0.90 / np.abs(x).max(),
        )
        np.clip(lfilter([1, -1], [1, -0.95], x) * g, -0.95, 0.95).astype(
            "float32"
        ).tofile(f"audio/r{i:04}.f32")
        i += 1
        if args.long and i == 512:
            sys.exit(0)
print(i)
