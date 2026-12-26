# SPDX-License-Identifier: Apache-2.0
"""Read the teacher stream and reserve a disjoint validation set."""

import sys
import random
import numpy as np


def read_exact(n):
    data = sys.stdin.buffer.read(n)
    if len(data) != n:
        raise ValueError("Incomplete teacher record")
    return data


examples = {}
while header := sys.stdin.buffer.read(4):
    n = int.from_bytes(header, "little")
    if len(header) != 4 or not 0 < n <= 96:
        raise ValueError("Invalid phone count")
    phone = bytes.fromhex(read_exact(2 * n).decode("ascii"))
    counts = np.frombuffer(read_exact(4 * n), "<i4")
    duration = np.frombuffer(read_exact(8 * n), "<f4").reshape(n, 2)
    hidden = np.frombuffer(read_exact(768 * n), "<f4").reshape(n, 192)
    if n <= 64 and len(phone) == n and phone[0] == 4 and phone[-1] == 8:
        examples[phone] = (counts, duration, hidden.astype("f2"))
keys = list(examples)
random.Random(71).shuffle(keys)
N = len(keys)
if N < 2:
    raise SystemExit("Need at least two distinct, valid teacher examples")
ev = min(512, max(1, N // 50))
u = np.zeros((N, 64), "i")
counts = np.zeros_like(u)
ds = np.zeros((*u.shape, 2), "f")
hs = np.zeros((*u.shape, 192), "f2")
for i, phone in enumerate(keys):
    n = len(phone)
    u[i, :n] = np.frombuffer(phone, "u1")
    counts[i, :n], ds[i, :n], hs[i, :n] = examples[phone]
print("validation", ev, "training", N - ev)
np.savez("hidden.npz", u=u, counts=counts, ds=ds, hs=hs, ev=ev)
