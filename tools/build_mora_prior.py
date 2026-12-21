"""Build Ralomi's short-context score table from Google FLEURS ja_jp.

Uses only training transcripts, once per unique sentence. The validation
transcripts are used solely to exclude shared sentences. See licenses/FLEURS.md.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from math import exp, log
from pathlib import Path
import re

import pyarrow.parquet as pq
import pyopenjtalk

ROOT = Path(__file__).resolve().parents[1]
HASHES = {
    "train": "74c0f2455b71cac7a9aaa4474f93df1d773d545d9f9ef56fc21dc30a8c42ea52",
    "validation": "4636065a2eb7d1bb07007d3193092eb1856cf101360831c61d6dfa611e579071",
}


def transcripts(path, split):
    digest = sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != HASHES[split]:
        raise ValueError(f"Unexpected {split} data")
    return set(pq.read_table(path, columns=["raw_transcription"]).column(0).to_pylist())


def reading(text):
    kana = pyopenjtalk.g2p(text, kana=True)
    return "".join(chr(ord(c) - 96) if c != "ー" else c for c in kana if "ァ" <= c <= "ヶ" or c == "ー")


def encode(text, ids):
    while text:
        n = 2 if len(text) >= 2 and text[:2] in ids else 1
        yield ids[text[:n]]
        text = text[n:]


def weight(score, scale):
    value = round(scale * exp(score))
    assert 0 < value < 256
    return value


def table(lines):
    vocab = ROOT / ".cache/ralomi/esp32s3/firmware/main/vocabulary.inc"
    ids = {t: i for i, t in enumerate(re.findall(r'"([^"]+)"', vocab.read_text()))}
    assert len(ids) == 157 and ids["<blank>"] == 0
    uni, bi, tri = Counter(), defaultdict(Counter), defaultdict(Counter)
    for line in lines:
        a = b = 0
        for c in encode(line, ids):
            uni[c] += 1
            bi[b][c] += 1
            tri[a, b][c] += 1
            a, b = b, c

    size = len(ids)
    total = sum(uni.values()) + 5 * size
    prob = [(uni[i] + 5) / total for i in range(size)]
    totals = [sum(bi[i].values()) for i in range(size)]

    def conditional(a, b):
        return (bi[a][b] + 30 * prob[b]) / (totals[a] + 30)

    contexts, edges = [], []
    for a in range(size):
        for b in range(size):
            # A pair (a,b) indexes both the bigram a->b and the history
            # (a,b)->c. Unseen continuations use one common backoff factor.
            counts = tri[a, b]
            denom = sum(counts.values()) + 20
            pmi = log(conditional(a, b) / prob[b])
            bigram = weight(0.36 + 0.16 * min(3, max(-3, pmi)), 64)
            backoff = weight(0.36 * max(-3, log(20 / denom)), 32)
            contexts.append((len(edges), bigram, backoff))
            for c, freq in sorted(counts.items()):
                delta = log((freq / conditional(b, c) + 20) / denom)
                edges.append((c, weight(0.36 * min(4, max(-3, delta)), 32)))
    assert len(edges) < 65536
    contexts.append((len(edges), 0, 0))
    return contexts, edges


def compact(contexts):
    # Keep all observed continuations in their original order. Histories
    # with no continuations and identical weights share a slot per row.
    offsets, indices, packed = [], [], []
    size = 157
    for start in range(0, size * size, size):
        offsets.append(len(packed))
        empty = {}
        for i in range(start, start + size):
            pos, bi, back = contexts[i]
            key = bi, back
            if pos == contexts[i + 1][0]:
                if key in empty:
                    indices.append(empty[key])
                    continue
                empty[key] = len(packed) - offsets[-1]
            indices.append(len(packed) - offsets[-1])
            packed.append(contexts[i])
    packed.append(contexts[-1])
    assert len(packed) < 65536 and max(indices) < 256
    return offsets, indices, packed


def write_indices(f, name, values):
    print(f"inline constexpr {name}[] = {{", file=f)
    for i in range(0, len(values), 32):
        print("    " + ",".join(map(str, values[i:i+32])) + ",", file=f)
    print("};", file=f)


def write_array(f, name, rows):
    print(f"inline constexpr {name}[] = {{", file=f)
    for i in range(0, len(rows), 10):
        print("    " + "".join("{" + ",".join(map(str, row)) + "}," for row in rows[i:i+10]), file=f)
    print("};", file=f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "ralomi/mora_prior.inc")
    args = parser.parse_args()
    texts = transcripts(args.train, "train") - transcripts(args.validation, "validation")
    # Reserve a deterministic development set, including every recording of a sentence.
    lines = [reading(s) for s in sorted(texts) if not sha256(s.encode()).hexdigest().startswith("0")]
    contexts, edges = table(lines)
    with args.output.open("w") as f:
        print("// Generated by tools/build_mora_prior.py from Google FLEURS ja_jp (CC BY 4.0).", file=f)
        print("// See licenses/FLEURS.md for attribution and preprocessing.", file=f)
        offsets, indices, packed = compact(contexts)
        write_indices(f, "uint16_t offsets", offsets)
        write_indices(f, "uint8_t slots", indices)
        write_array(f, "Context contexts", packed)
        write_array(f, "Edge edges", edges)
    print(len(lines), "sentences,", len(edges), "observed continuations")


if __name__ == "__main__":
    main()
