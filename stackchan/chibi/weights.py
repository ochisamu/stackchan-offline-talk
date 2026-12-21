"""Minimal GGUF reader and Q4_1 to K151 packed Q3 converter."""

import hashlib
import struct
from urllib.request import urlopen


def fetch(path, url, digest):
    if not path.exists():
        with urlopen(url, timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Download mismatch: {url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"File mismatch: {path}")
    return data


def parse(data):
    from io import BytesIO

    f = BytesIO(data)

    def read(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

    def string():
        return f.read(read("Q")).decode()

    def field(t):
        if t == 8:
            return string()
        if t == 9:
            typ = read("I")
            return [field(typ) for _ in range(read("Q"))]
        return read(
            {
                0: "B",
                1: "b",
                2: "H",
                3: "h",
                4: "I",
                5: "i",
                6: "f",
                7: "?",
                10: "Q",
                11: "q",
                12: "d",
            }[t]
        )

    if f.read(4) != b"GGUF":
        raise ValueError("Expected GGUF")
    if read("I") != 3:
        raise ValueError("Expected GGUF v3")
    nt = read("Q")
    nm = read("Q")
    meta = {string(): field(read("I")) for i in range(nm)}
    tensors = []
    for i in range(nt):
        name = string()
        shape = [read("Q") for _ in range(read("I"))]
        typ = read("I")
        offset = read("Q")
        tensors.append((offset, typ, name, shape))
    align = meta.get("general.alignment", 32)
    base = (f.tell() + align - 1) // align * align
    tensors.sort()
    size = f.seek(0, 2)
    return (
        meta,
        base,
        [
            (
                x[0] + base,
                (tensors[i + 1][0] if i + 1 < len(tensors) else size - base) - x[0],
                *x[1:],
            )
            for i, x in enumerate(tensors)
        ],
    )


def pack(data, start, n):
    # Keep extrema per tensor in fp16 and quantize each block's scale and bias to uint8.
    def quantize(x, low, high):
        if low == high:
            return 0
        return max(0, min(255, round(255 * (x - low) / (high - low))))

    rows = []
    for j in range(start, start + 20 * (n // 32), 20):
        scale, bias = struct.unpack_from("<ee", data, j)
        scale = struct.unpack("<e", struct.pack("<e", scale * 15 / 7))[0]
        rows.append((scale, bias))
    lo, hi = [min(x) for x in zip(*rows)], [max(x) for x in zip(*rows)]
    result = bytearray(struct.pack("<4e", *lo, *hi))
    for i, (scale, bias) in enumerate(rows):
        k = quantize(scale, lo[0], hi[0])
        decoded = lo[0] + (hi[0] - lo[0]) * k / 255
        l = quantize(bias + 3.5 * (scale - decoded), lo[1], hi[1])
        result += bytes((k, l))
        j = start + i * 20
        block = data[j + 4 : j + 20]
        for shift in (0, 4):
            codes = [(((v >> shift) & 15) * 7 + 7) // 15 for v in block]
            result += sum(v << (3 * i) for i, v in enumerate(codes)).to_bytes(
                6, "little"
            )
    return bytes(result)
