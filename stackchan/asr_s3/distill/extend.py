"""Append the distilled blocks without replacing any existing 4/6-layer weights."""

import hashlib
import sys
from pathlib import Path

from share import read, write

# Physical flash runs in virtual page order. Never write the joined image directly.
RUNS = [(0x410000, 90), (0xEA0000, 22), (0xA50000, 12), (0x3E0000, 3), (0xE00000, 1)]


def pack(base, tail, directory):
    if (
        hashlib.sha256(base.read_bytes()).hexdigest()
        != "a497aca3c3dd45753a24de6e4938467c2e13cec428c3743e93afeb7bfeeca012"
    ):
        raise ValueError("expected K151 v0.6.0 duo20.bin")
    data, cfg = read(base)
    ref, config = read(tail)
    if b"encoder_layers\t9\n" not in config:
        raise ValueError("expected nine layers")
    for k, v in ref.items():
        if k.startswith(("blocks.6.", "blocks.7.", "blocks.8.")):
            data["full." + k] = v
        elif data.get("full." + k) != v:
            raise ValueError("base changed: " + k)
    directory.mkdir(parents=True, exist_ok=True)
    joined = directory / "host-only.bin"
    write(data, cfg + b"\nfull_layers\t9\n", joined, 0x800000)
    split(joined, directory)


def split(joined, directory):
    raw = joined.read_bytes()
    for addr, pages in RUNS:
        if not raw:
            break
        n = pages * 65536
        (directory / f"{addr:06x}.bin").write_bytes(raw[:n])
        raw = raw[n:]
    assert not raw


if __name__ == "__main__":
    pack(*map(Path, sys.argv[1:]))
