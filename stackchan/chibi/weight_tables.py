"""Derive per-row extrema and exact S3 mixed-kernel weights, never speech samples."""

import struct
from io import StringIO

F32 = struct.Struct("<f")
HALF2 = struct.Struct("<ee")


def fp(value):
    return F32.unpack(F32.pack(value))[0]


# Only these INT4 matrices are unpacked on every streamed output chunk.
STREAMED = {
    "tacoustic_stack.blocks.4.attention.out.weight",
    "tacoustic_stack.blocks.4.expand.weight",
    "tacoustic_stack.blocks.4.project.weight",
}


def prepare(tensors, regions):
    peaks = []
    packed = bytearray()
    index = []
    for name, region, offset, width, rows, kind in tensors:
        if (
            kind not in (3, 4)
            or width % 32
            or width > 1024
            or rows > 1024
            or name == "ypos.weight"
            or ".embed.weight" in name
            or ".pos.weight" in name
        ):
            index.append((-1, -1))
            continue
        cache = kind == 4 and name in STREAMED
        index.append((len(peaks), len(packed) if cache else -1))
        data = regions[region]
        if kind == 3:
            a, b, high_a, high_b = struct.unpack_from("<4e", data, offset)
            da, db = fp(fp(high_a - a) / 255), fp(fp(high_b - b) / 255)
            offset += 8
        for _ in range(rows):
            peak = fp(1e-10)
            row = []
            for _ in range(width // 32):
                if kind == 3:
                    scale = fp(a + da * data[offset])
                    bias = fp(b + db * data[offset + 1])
                    codes = int.from_bytes(data[offset + 2:offset + 14], "little")
                    values = [(codes >> shift) & 7 for shift in range(0, 96, 3)]
                    offset += 14
                else:
                    scale, bias = HALF2.unpack_from(data, offset)
                    codes = data[offset + 4:offset + 20]
                    values = [v & 15 for v in codes] + [v >> 4 for v in codes]
                    offset += 20
                # The extremum is at one of the two occupied endpoints.
                peak = max(
                    peak,
                    abs(fp(bias + scale * min(values))),
                    abs(fp(bias + scale * max(values))),
                )
                if cache:
                    row.extend(fp(bias + scale * v) for v in values)
            peaks.append(peak)
            if cache:
                # Match limitFor<int8_t> and the S3 round.s (ties to even).
                factor = fp(127 / peak)
                packed.extend(round(fp(v * factor)) & 255 for v in row)
    return peaks, packed, index


def cpp_tables(tensors, regions):
    peaks, packed, index = prepare(tensors, regions)
    if not peaks:
        raise ValueError("Missing weight tables")
    print("Weight tables", len(peaks), "row peaks,", len(packed), "INT8 weights")
    # Distilled builds have no streamed INT4 rows. Avoid an empty C++ array.
    if not packed:
        packed.append(0)
    with StringIO() as out:
        out.write("struct TableRow { int peak, weights; };\nstatic constexpr TableRow tables[] = {\n")
        for p, w in index:
            out.write(f"{{{p},{w}}},\n")
        out.write("};\nstatic_assert(std::size(tables) == std::size(tensors));\n")
        out.write("alignas(64) static const float peaksFlash[] = {\n")
        for i in range(0, len(peaks), 16):
            out.write(",".join(x.hex() + "f" for x in peaks[i:i + 16]) + ",\n")
        out.write("};\nalignas(64) static const int8_t packedFlash[] = {\n")
        for i in range(0, len(packed), 64):
            out.write(",".join(str(v if v < 128 else v - 256) for v in packed[i:i + 64]) + ",\n")
        out.write("};\n")
        return out.getvalue()
