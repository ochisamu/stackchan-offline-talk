# SPDX-License-Identifier: Apache-2.0
"""Export only the four-block encoder. The decoder remains in its own region."""

from pathlib import Path
import argparse
import torch
import zlib


def pack(state):
    data = bytearray()

    def add(x):
        data.extend(bytes(-len(data) % 16))
        data.extend(x.contiguous().numpy().tobytes())

    def fp(name, shape):
        x = state[name]
        if x.shape != shape:
            raise ValueError(f"{name}: expected {shape}, got {x.shape}")
        add(x.float())

    def dense(x, shape, bias=None):
        if x.shape != shape or (bias is not None and bias.shape != (shape[1],)):
            raise ValueError(f"Unexpected projection for {shape}")
        gain = x.abs().amax(0).clamp_min(1e-7) / 127
        add((x / gain).round().to(torch.int8).T)
        add(bias.float() if bias is not None else torch.zeros(shape[1]))
        add(gain.float())

    for x in state.values():
        if not torch.isfinite(x).all():
            raise ValueError("Non-finite weight")
    fp("tok", (53, 144))
    fp("pit", (4, 144))
    fp("dur.weight", (2, 144))
    fp("dur.bias", (2,))
    fp("net.g", (4, 144))
    fp("net.b", (4, 144))
    for i in range(4):
        k = state[f"net.dw.{i}"]
        if k.shape != (144, 1, 7):
            raise ValueError("Unexpected depthwise kernel")
        add(k[:, 0].T.float())
        dense(state[f"net.w1.{i}"], (144, 288))
        dense(state[f"net.w2.{i}"], (288, 144))
    fp("begin", (33, 144))
    fp("end", (33, 144))
    fp("phrase", (4, 144))
    dense(state["fc.weight"].T, (144, 192), state["fc.bias"])
    if len(data) != 469840:
        raise ValueError("Mismatch with layout.inc")
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    data = pack(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    with args.output.open("xb") as f:
        f.write(data)
    print(len(data), "bytes, CRC32", zlib.crc32(data))
