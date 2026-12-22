"""Pin an explicitly supplied local streaming student for the K151 firmware."""

import struct
import sys
import zlib
from pathlib import Path

raw = Path(sys.argv[1]).read_bytes()
b = raw[32:]
crc = zlib.crc32(b)
if not 64 < len(b) <= 0x5A0000 - 32 or struct.unpack_from("<4s4I", raw) != (
    b"CHB1",
    0,
    len(b),
    len(b),
    crc,
):
    raise ValueError("invalid size or payload checksum")
magic, version, n, toc, offset, size, total = struct.unpack_from("<4s6I", b)
if (
    (magic, version, total) != (b"CHAS", 2, len(b))
    or offset + size > total
    or toc + 96 * n > offset
):
    raise ValueError("invalid CHAS directory")
cfg = dict(
    line.split("\t", 1)
    for line in b[offset : offset + size].decode().splitlines()
    if "\t" in line
)
if not (
    cfg["stream_left"] == "0"
    and 12 <= int(cfg["stream_chunk"]) <= 64
    and 1 <= int(cfg["encoder_layers"]) <= 6
    and cfg["d"] == "256"
    and cfg["heads"] == "4"
    and cfg["kernel"] == "15"
    and cfg["pad"] == "0.4"
):
    raise ValueError("expected a chunk-trained K151 Conformer")
print(f"K151_KD_BYTES={len(b)};K151_KD_CRC=0x{crc:08x}u")
