"""Rebuild the two Japanese reading tests from the pinned validation split."""

import hashlib
import io
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import lfilter
from synthetic import reading

p = Path(sys.argv[1])
with p.open("rb") as f:
    assert (
        hashlib.file_digest(f, "sha256").hexdigest()
        == "4636065a2eb7d1bb07007d3193092eb1856cf101360831c61d6dfa611e579071"
    )
# Indices within the 1–15 second recordings. Match the original short-file
# assignment even when another speaker reads the same validation sentence.
short = set(
    map(
        int,
        [
            "3",
            "8",
            "9",
            "17",
            "38",
            "49",
            "52",
            "78",
            "79",
            "81",
            "88",
            "96",
            "99",
            "116",
            "126",
            "136",
            "166",
            "174",
            "192",
            "194",
            "199",
            "203",
            "11",
            "19",
            "24",
            "53",
            "61",
            "73",
            "77",
            "90",
            "97",
            "98",
            "107",
            "108",
            "113",
            "115",
            "119",
            "143",
            "149",
            "187",
            "191",
            "193",
        ],
    )
)
rows = []
for batch in pq.ParquetFile(p).iter_batches(batch_size=12):
    for row in batch.to_pylist():
        x, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        assert sr == 16000
        if 16000 <= len(x) <= 240000:
            rows.append((row["raw_transcription"], x))
seen = {rows[i][0] for i in short}
Path("validation").mkdir(exist_ok=True)
with open("short.tsv", "w") as a, open("long.tsv", "w") as b:
    for i, (text, x) in enumerate(rows):
        if i not in short:
            if text in seen or not 160000 < len(x) <= 188800:
                continue
            seen.add(text)
        x -= x.mean()
        g = min(
            20,
            0.10 / np.std(x[: len(x) // 320 * 320].reshape(-1, 320), axis=1).max(),
            0.90 / np.abs(x).max(),
        )
        name = f"validation/v{i:03}.f32"
        pcm = np.clip(lfilter([1, -1], [1, -0.95], x) * g, -0.95, 0.95).astype(
            "float32"
        )
        # The first 20 benchmark files were stored as 16-bit PCM.
        if i in {
            11,
            19,
            24,
            53,
            61,
            73,
            77,
            90,
            97,
            98,
            107,
            108,
            113,
            115,
            119,
            143,
            149,
            187,
            191,
            193,
        }:
            pcm = np.rint(pcm * 32768).astype("<i2").astype("f4") / 32768.0
        pcm.tofile(name)
        print(name, reading(text), sep="\t", file=a if i in short else b)
