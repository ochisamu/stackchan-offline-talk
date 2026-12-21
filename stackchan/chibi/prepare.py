"""Keep chibi-tts INT4 intact. Pack the kana/accent subset of chibi-yomi to Q3."""

import argparse
import hashlib
import json
import math
import re
import struct
import zlib
from pathlib import Path

from weight_tables import cpp_tables
from weights import fetch, pack, parse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--voice", choices=["mio", "kohaku"], default="mio")
args = parser.parse_args()

root = Path(__file__).resolve().parents[2]
cache = root / ".cache/chibi-q3-20261220"
out = root / ".cache/chibi-lab"
out.mkdir(exist_ok=True, parents=True)

# Free sectors in the K151 layout, after each existing image.
regions = [
    (0x210000, 0x410000),
    (0x833000, 0x910000),
    (0x9B0000, 0xA10000),
    (0xA60000, 0xB10000),
    (0xE00000, 0x1000000),
]
buffers = [bytearray() for _ in regions]
items = []
extra = (root / "stackchan/voice/kohaku/phrases.tsv").read_text()
extra += "今日はいい天気だね。明日何時名前元気朝昼夜雨雪晴東京日本電池残量好き嫌色赤黄色音声合成会話世界"
for model in ["yomi", "tts"]:
    if model == "tts":
        if args.voice == "mio":
            data = fetch(
                cache / "tts.gguf",
                "https://huggingface.co/simulacra-inc/chibi-tts/resolve/f1d97065f3bd87586e2af41aef24e9acc8569c95/chibi-runtime/chibi-tts-int4.gguf",
                "1679d028b8a70e3fe5838b1b96be94ec3f97dd375dfd7122b038b9cdd1004fe2",
            )
        else:
            data = (out / "kohaku-int4.gguf").read_bytes()
        if args.voice == "kohaku" and (
            hashlib.sha256(data).hexdigest()
            != "d6f301ab1946a27b10ad4c98473b5621621d5734b95c8940bf932c2823c94ba1"
        ):
            raise ValueError("Expected locally trained Kohaku INT4")
    else:
        data = fetch(
            cache / "yomi.gguf",
            "https://huggingface.co/simulacra-inc/chibi-yomi/resolve/d76d99c3c193db5bdd3086cb1723e80fb70749fd/chibi-runtime/chibi-yomi-int4.gguf",
            "a3257c28c7c8666c9918bcd59e9865098d94382af58bb515198816bade85a873",
        )
    meta, _, tensors = parse(data)
    if model == "yomi":
        chars = meta["chibi-yomi.chars"]
        keep = [
            i
            for i, c in enumerate(chars)
            if len(c) == 1
            and (c in extra or ord(c) < 128 or "ぁ" <= c <= "ヿ" or c in "。、！？")
        ]

        moras = meta["chibi-yomi.moras"]
    else:
        voice = meta["chibi-tts.voices"].index(args.voice)
        phones = meta["chibi-tts.input.symbols"]
    for offset, size, kind, name, dims in tensors:
        n = math.prod(dims)
        if model == "tts":
            # Q4_1 scale and offset, packed nibbles and all FP32 vectors as trained.
            if kind not in (0, 3):
                raise ValueError(name)
            buf = data[offset : offset + (20 * (n // 32) if kind == 3 else n * 4)]
            kind = 4 if kind == 3 else 32
        elif name.startswith(("slot.", "slot_encoder.", "expand.", "out.", "norm.")):
            continue
        elif kind == 3:
            buf = pack(data, offset, n)
            if name == "embed.0.weight":
                buf = buf[:8] + b"".join(
                    buf[8 + i * 42 : 8 + (i + 1) * 42] for i in keep
                )
            if name in ("pos.weight", "accent.pos.weight"):
                limit = 32 if name == "pos.weight" else 96
                buf = buf[: 8 + limit * 112]
        else:
            assert kind == 0
            buf = b"".join(
                struct.pack("<e", x)
                for (x,) in struct.iter_unpack("<f", data[offset : offset + 4 * n])
            )
        items.append(
            (model[0] + name, buf, kind, dims[0], dims[-1] if len(dims) > 1 else 1)
        )


print(
    "Total", sum(len(x[1]) for x in items), "available", sum(b - a for a, b in regions)
)
entries = []
for name, buf, kind, width, rows in sorted(items, key=lambda x: -len(x[1])):
    choices = [
        (end - start - len(buffers[i]), i)
        for i, (start, end) in enumerate(regions)
        if end - start - len(buffers[i]) >= len(buf)
    ]
    _, i = min(choices)
    entries.append((name, i, len(buffers[i]), width, rows, kind))
    buffers[i] += buf
    buffers[i] += b"\0" * (-len(buf) % 4)
entries.sort()
header = [
    "static const Tensor tensors[] = {",
    ",\n".join(
        f'{{"{name}",{region},{offset},{width},{rows},{kind}}}'
        for name, region, offset, width, rows, kind in entries
    ),
    "};",
    "static const Region regions[] = {",
]
for (start, end), buf in zip(regions, buffers):
    print(hex(start), len(buf), end - start - len(buf))
    assert len(buf) <= end - start
    (out / f"{start:x}.bin").write_bytes(buf)
    header.append(f"{{{start:#x},{len(buf)},{zlib.crc32(buf):#x}}},")
header.append("};")


def strings(name, values):
    header.append(
        "static const char* const "
        + name
        + "[] = {"
        + ",".join(json.dumps(c, ensure_ascii=False) for c in values)
        + "};"
    )


strings("alphabet", [chars[i] for i in keep])
header.append(f"static constexpr int speakerIndex = {voice};")
# A little headroom avoids a late gain ramp on strong syllables in mio.
header.append(f"static constexpr float peakFloor = {1.125 if args.voice == 'mio' else 1.0}f;")
strings("moras", moras)
strings("phones", phones)
# Convert the Apache-2.0 upstream mora dictionary to compact phone IDs.
src = fetch(
    out / "crates/yomi/src/layer1.rs",
    "https://raw.githubusercontent.com/simulacra-inc/chibi-runtime/2f92f5b1e471a8f871525d7263858e7fcabace5b/crates/yomi/src/layer1.rs",
    "c7375c6c707349db673ef37efc91b13d5ef133a5152646994a8ff20ae283ac32",
).decode()
table = dict(re.findall(r"""['"]([ァ-ヺ]+)['"] => "([a-zA-Z ]+)""", src))
for c, onset in re.findall(r"'(.)' => Some\(\"(\w+)\"\)", src):
    for small, v in zip("ャュョェ", "auoe"):
        table[c + small] = onset + " " + v
header.append("static const int moraPhones[][2] = {")
for m in moras:
    pair = [phones.index(x) for x in table.get(m, "").split()]
    onset, vowel = ([0, 0] + pair)[-2:]
    header.append(f"{{{onset},{vowel}}},")
header.append("};")
# Emit both together so table offsets cannot outlive their tensor layout.
header.extend(["#ifdef ESP_PLATFORM", cpp_tables(entries, buffers), "#endif"])
(out / "chibi_layout.inc").write_text("\n".join(header) + "\n")
print("characters", len(keep), "unmapped", [m for m in moras if m not in table][:20])

# Keep the public build independent of any prior sanoTTS voice in flash.
(out / "chibi_profile.hpp").write_text(
    "#pragma once\n"
    f'#define CHIBI_PROFILE "{args.voice.upper()}"\n'
    f'#define CHIBI_VOICE "{args.voice}"\n'
    f"constexpr bool enableSano = {str(args.voice == 'kohaku').lower()};\n"
)
