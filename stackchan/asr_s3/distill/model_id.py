"""Pin an explicitly supplied local streaming student for the K151 firmware."""

import struct
import sys
import zlib
from pathlib import Path

raw = Path(sys.argv[1]).read_bytes()
b = raw[32:]
crc = zlib.crc32(b)
if not 64 < len(b) <= 0x800000 - 32 or struct.unpack_from("<4s4I", raw) != (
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
if cfg.get("row_bits") == "3":
    matrices = 0
    for i in range(n):
        name, kind, r, k, nr, nk, start, scale, group = struct.unpack_from(
            "<64s8I", b, toc + i * 96
        )
        if kind == 0:
            continue
        enc = name.startswith(b"blocks.")
        if (
            kind != (3 if enc else 4)
            or (r, k) != (nr, nk)
            or k != group
            or k not in ((256, 1024) if enc else (1152, 2432))
            or not r
            or r % 16
            or start % 16
            or start + r * k * kind // 8 > offset
            or scale + r * (12 if b".down." in name else 8) > offset
        ):
            raise ValueError("invalid K151 packed matrix")
        matrices += int(enc)
    if (
        cfg.get("encoder_layers") != "12"
        or cfg.get("stream_left") == "0"
        or matrices != 96
        or len(raw) <= 0x5A0000
    ):
        raise ValueError("expected a full-context 12-layer encoder")
    print(
        f"K151_DEEP_ASR=1;K151_FULL_Q3=1;K151_KD_BYTES={len(b)};K151_KD_CRC=0x{crc:08x}u"
    )
    sys.exit(0)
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
depth = int(cfg.get("full_layers", "6"))
if depth not in (6, 9) or (len(raw) > 0x5A0000) != (depth == 9):
    raise ValueError("unrecognized K151 model layout")
if depth == 9:
    names = {b[toc + 96 * i : toc + 96 * i + 64].split(b"\0", 1)[0] for i in range(n)}
    for i in range(depth):
        if f"full.blocks.{i}.ff2.down.weight".encode() not in names:
            raise ValueError("incomplete K151 full encoder")
if depth == 9:
    print("K151_DEEP_ASR=1;", end="")
print(f"K151_KD_BYTES={len(b)};K151_KD_CRC=0x{crc:08x}u")
