"""Round-trip the K151 row-Q4 teacher while keeping untouched tensors byte-identical."""

import struct
import zlib
from pathlib import Path

import numpy as np


class Model:
    def __init__(self, path):
        raw = Path(path).read_bytes()
        magic, flags, size, stored, crc = struct.unpack_from("<5I", raw)
        buf = raw[32:]
        if (magic, flags, size, stored, crc) != (
            0x31424843,
            0,
            len(buf),
            len(buf),
            zlib.crc32(buf),
        ):
            raise ValueError("expected an uncompressed K151 CHB1 model")
        self.magic, self.version, n, toc, off, length, total = struct.unpack_from(
            "<7I", buf
        )
        self.config = buf[off : off + length]
        assert self.version == 2 and total == len(buf)
        self.data = {}
        for i in range(n):
            name, kind, r, k, nr, nk, start, scales, group = struct.unpack_from(
                "<64s8I", buf, toc + i * 96
            )
            name = name.rstrip(b"\0").decode()
            assert (r, k) == (nr, nk) and kind in (0, 4)
            if kind == 4:
                assert group == nk
                packed = np.frombuffer(buf, "u1", nr * nk // 2, start).reshape(r, -1, 4)
                q = np.concatenate((packed & 15, packed >> 4), axis=-1).reshape(r, k)
                sm = np.frombuffer(buf, "<f4", nr * 2, scales).reshape(2, r)
                self.data[name] = (q, sm)
            else:
                self.data[name] = (
                    np.frombuffer(buf, "<f4", r * k, start).reshape(r, k),
                    None,
                )

    def get(self, name):
        v, sm = self.data[name]
        if sm is None:
            return v.copy()
        return v * sm[0, :, None] + sm[1, :, None]

    def save(self, path, layers):
        source = int(
            dict(
                line.split(b"\t", 1)
                for line in self.config.splitlines()
                if b"\t" in line
            )[b"encoder_layers"]
        )
        assert (
            0 < len(layers) <= source
            and sorted(set(layers)) == list(layers)
            and min(layers) >= 0
            and max(layers) < source
        )
        cfg = self.config.replace(
            f"encoder_layers\t{source}\n".encode(),
            f"encoder_layers\t{len(layers)}\n".encode(),
        )
        entries = {}
        for name, value in self.data.items():
            if name.startswith("blocks."):
                _, index, suffix = name.split(".", 2)
                if int(index) not in layers:
                    continue
                name = f"blocks.{layers.index(int(index))}.{suffix}"
            entries[name] = value
        b = bytearray(64 + 96 * len(entries))

        def append(raw):
            offset = len(b)
            b.extend(raw)
            b.extend(bytes(-len(b) % 16))
            return offset

        for i, (name, (v, sm)) in enumerate(entries.items()):
            r, k = v.shape
            if sm is None:
                start = append(v.astype("<f4").tobytes())
                tag, scales, group = 0, 0, 0
            else:
                a = v.reshape(r, -1, 8)
                start = append((a[:, :, :4] | (a[:, :, 4:] << 4)).tobytes())
                if name.endswith(".down.weight"):
                    sums = np.add.accumulate(
                        v * sm[0, :, None] + sm[1, :, None], axis=1, dtype=np.float32
                    )[:, -1]
                    sm = np.vstack((sm, sums))
                tag, scales, group = 4, append(sm.astype("<f4").tobytes()), k
            struct.pack_into(
                "<64s8I",
                b,
                64 + 96 * i,
                name.encode(),
                tag,
                r,
                k,
                r,
                k,
                start,
                scales,
                group,
            )
        pos = append(cfg)
        struct.pack_into(
            "<7I",
            b,
            0,
            self.magic,
            self.version,
            len(entries),
            64,
            pos,
            len(cfg),
            len(b),
        )
        Path(path).write_bytes(
            struct.pack("<5I12x", 0x31424843, 0, len(b), len(b), zlib.crc32(b)) + b
        )


if __name__ == "__main__":
    import sys

    Model(sys.argv[1]).save(sys.argv[3], list(map(int, sys.argv[2])))
