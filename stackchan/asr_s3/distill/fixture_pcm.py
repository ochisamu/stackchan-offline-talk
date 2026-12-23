"""Convert a K151 test recording without losing a sample. Use with the nine- or twelve-layer app."""

import struct
import sys
from pathlib import Path


def convert(data):
    (n,) = struct.unpack_from("<I", data)
    if not 16000 <= n <= 80000 or len(data) != 4 + n * 4:
        raise ValueError("expected a 1–5 s K151 float32 test recording")
    samples = struct.unpack_from(f"<{n}f", data, 4)
    pcm = [round(x * 32768) for x in samples]
    if (
        any(x < -32768 or x > 32767 for x in pcm)
        or struct.pack(f"<{n}f", *(x / 32768 for x in pcm)) != data[4:]
    ):
        raise ValueError("test recording cannot be stored losslessly in PCM16")
    return struct.pack(f"<I{n}h", n | 0x80000000, *pcm)


if __name__ == "__main__":
    Path(sys.argv[2]).write_bytes(convert(Path(sys.argv[1]).read_bytes()))
