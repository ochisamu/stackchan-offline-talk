"""Compare smoke.cpp outputs with path<TAB>kana TSV (same path order)."""

import sys
from pathlib import Path


def normal(s):
    out = ""
    for c in s:
        if c in "？_":
            continue
        if "ァ" <= c <= "ヶ":
            c = chr(ord(c) - 96)
        if c == "を":
            c = "お"
        if c == "ー" and out:
            for v, head in zip(
                "あいうえお",
                [
                    "ぁあかがさざただなはばぱまゃやらわ",
                    "ぃいきぎしじちぢにひびぴみり",
                    "ぅうくぐすずつづぬふぶぷむゅゆるゔ",
                    "ぇえけげせぜてでねへべぺめれ",
                    "ぉおこごそぞとどのほぼぽもょよろ",
                ],
            ):
                if out[-1] in head:
                    c = v
        if out and out[-1] in "ぉおこごそぞとどのほぼぽもょよろ" and c == "う":
            c = "お"
        if out and out[-1] in "ぇえけげせぜてでねへべぺめれ" and c == "い":
            c = "え"
        out += c
    return out


def dist(a, b):
    prev = list(range(len(a) + 1))
    for i, y in enumerate(b):
        row = [i + 1]
        for j, x in enumerate(a):
            row.append(min(prev[j] + (x != y), prev[j + 1] + 1, row[-1] + 1))
        prev = row
    return prev[-1]


def rows(path):
    for line in Path(path).read_text().splitlines():
        name, text = line.split("\t", 1)
        yield name, normal(text)


def compare(ref, output):
    errors = []
    total = 0
    for (name, a), (actual, b) in zip(rows(ref), rows(output), strict=True):
        if name != actual:
            raise ValueError(f"{name} != {actual}")
        errors.append(dist(a, b))
        total += len(a)
    print(
        f"{output}: exact={errors.count(0)}/{len(errors)} CER={sum(errors)}/{total} ({100 * sum(errors) / total:.2f}%)"
    )


if __name__ == "__main__":
    for output in sys.argv[2:]:
        compare(sys.argv[1], output)
