"""Combine a row-affine student and its unmodified teacher, interning shared matrices."""

import hashlib
import struct
import sys
import zlib
from pathlib import Path


def read(path):
    raw = Path(path).read_bytes()
    data = raw[32:]
    if struct.unpack_from("<5I", raw) != (
        0x31424843,
        0,
        len(data),
        len(data),
        zlib.crc32(data),
    ):
        raise ValueError("invalid K151 model")
    magic, version, n, base, offset, size, total = struct.unpack_from("<7I", data)
    if (magic, version, total) != (0x53414843, 2, len(data)):
        raise ValueError("invalid CHAS")
    tensors = {}
    for i in range(n):
        name, kind, r, k, nr, nk, p, q, g = struct.unpack_from(
            "<64s8I", data, base + 96 * i
        )
        name = name.rstrip(b"\0").decode()
        if kind not in (0, 3, 4):
            raise ValueError("only F32, row Q3 and row Q4")
        a = data[p : p + (nr * nk * (kind or 32) // 8)]
        b = (
            data[q : q + nr * (12 if name.endswith(".down.weight") else 8)]
            if q
            else b""
        )
        tensors[name] = ((kind, r, k, nr, nk), a, b, g)
    return tensors, data[offset : offset + size]


def pack(teacher, student, out):
    if (
        hashlib.sha256(Path(teacher).read_bytes()).hexdigest()
        != "ed87092c961208a2eaef6548c14c86899c148aea440377a4261cb7e1dc524e5c"
    ):
        raise ValueError("expected the original K151 6-layer weights")
    ref, _ = read(teacher)
    data, cfg = read(student)
    if b"stream_left\t0\n" not in cfg:
        raise ValueError("expected streaming student")
    for k, v in ref.items():
        if not k.startswith("blocks.") and data.get(k) != v:
            raise ValueError("teacher and student disagree on frontend or CTC")
        data["full." + k] = v
    write(data, cfg, out, 0x5A0000)


def write(data, cfg, out, limit):
    count = len(data)
    buf = bytearray(64 + count * 96)
    locations = {}

    def intern(blob):
        if not blob:
            return 0
        if blob not in locations:
            locations[blob] = len(buf)
            buf.extend(blob)
            buf.extend(bytes(-len(buf) % 16))
        return locations[blob]

    for i, (name, (dims, a, b, g)) in enumerate(data.items()):
        if len(name.encode()) >= 64:
            raise ValueError("tensor key too long")
        struct.pack_into(
            "<64s8I", buf, 64 + i * 96, name.encode(), *dims, intern(a), intern(b), g
        )
    pos = intern(cfg)
    struct.pack_into("<7I", buf, 0, 0x53414843, 2, count, 64, pos, len(cfg), len(buf))
    raw = (
        struct.pack("<5I12x", 0x31424843, 0, len(buf), len(buf), zlib.crc32(buf)) + buf
    )
    if len(raw) > limit:
        raise ValueError(f"{len(raw)} bytes exceed the ASR flash layout")
    Path(out).write_bytes(raw)
    if read(out) != (data, cfg):
        raise ValueError("round-trip failure")
    print(out, len(raw), hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    pack(*sys.argv[1:])
