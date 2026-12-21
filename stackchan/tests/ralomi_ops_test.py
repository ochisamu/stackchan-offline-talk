"""Check the StackChan ESP-DL manifest against the pinned, unencrypted Ralomi model."""
from collections import Counter
from pathlib import Path
import re
import struct

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / ".cache/ralomi/esp32s3/ralomi_w16a16_stream100.espdl"
MANIFEST = ROOT / "stackchan/main/ralomi.compile_req.yml"


def read_graph(data):
    # EDL2 has a 16-byte header. Follow FlatBuffer offsets rather than
    # searching for names in arbitrary weight bytes. Field numbers are from
    # espressif/esp-dl 3.3.13, fbs_loader/espdl.fbs.
    if data[:8] != b"EDL2\0\0\0\0":
        raise ValueError("Expected an unencrypted EDL2 model")

    def u32(pos):
        return struct.unpack_from("<I", data, pos)[0]

    def indirect(pos):
        return pos + u32(pos)

    def field(table, index):
        vtable = table - struct.unpack_from("<i", data, table)[0]
        offset = struct.unpack_from("<H", data, vtable + 4 + 2 * index)[0]
        if not offset:
            raise ValueError("Missing required FlatBuffer field")
        return indirect(table + offset)

    def name(pos):
        return data[pos + 4:pos + 4 + u32(pos)].decode("ascii")

    def names(pos):
        return [name(indirect(pos + 4 + 4 * i)) for i in range(u32(pos))]

    graph = field(indirect(16), 7)  # Model.graph
    nodes = field(graph, 0)  # Graph.node
    ops = []
    for i in range(u32(nodes)):
        node = indirect(nodes + 4 + 4 * i)
        op = field(node, 3)  # Node.op_type
        ops.append((name(op), names(field(node, 0)), names(field(node, 1))))

    # The four Slice constants are scalar integers stored in Tensor.raw_data.
    params = field(graph, 2)
    offsets = {}
    for i in range(u32(params)):
        tensor = indirect(params + 4 + 4 * i)
        offsets[name(field(tensor, 6))] = tensor

    def scalar(key):
        raw = field(offsets[key], 8)
        return struct.unpack_from("<i", data, raw + 4)[0]

    return ops, scalar


def test_stream_plan():
    ops, scalar = read_graph(MODEL.read_bytes())
    kinds = [kind for kind, _, _ in ops]
    assert len(ops) == 293 and kinds.count("MatMul") == 26
    assert kinds.count("LayerNormalization") == 9
    assert kinds[:3] == ["Slice", "Reshape", "MatMul"]
    assert ops[0][1][0] == "log_mel_features"
    assert list(map(scalar, ops[0][1][1:])) == [0, 100, 1, 1]
    assert ops[1][1][0] == ops[0][2][0] and ops[2][1][0] == ops[1][2][0]
    assert ops[284][2] == ["logits"]
    assert kinds.count("Concat") == 8
    uses = Counter(x for _, inputs, _ in ops for x in inputs)
    for block in range(8):
        source = f"/blocks.{block}/Concat_output_0"
        start = next(i for i, (kind, args, _) in enumerate(ops)
                     if kind == "Slice" and args[0] == source)
        # The original history remains live until the trailing state copies.
        kind, args, out = ops[285 + block]
        assert kind == "Slice" and args[0] == source and out == [f"next_state_{block}"]
        assert list(map(scalar, args[1:])) == [25, 33, 1, 1]
        joins = [inputs for kind, inputs, outputs in ops
                 if kind == "Concat" and outputs == [source]]
        assert len(joins) == 1 and joins[0][0] == f"state_{block}" and len(joins[0]) == 2
        assert kinds[start:start + 24] == ["Slice"] * 8 + ["Mul"] * 8 + ["Add"] * 8
        for j in range(8):
            _, args, sliced = ops[start + j]
            _, mul, product = ops[start + 8 + j]
            _, add, result = ops[start + 16 + j]
            assert args[0] == source
            assert list(map(scalar, args[1:])) == [7 - j, 32 - j, 1, 1]
            assert mul[0] == sliced[0] and add[1] == product[0]
            assert uses[sliced[0]] == uses[product[0]] == 1
            if j:
                assert add[0] == ops[start + 16 + j - 1][2][0]
            if j < 7:
                assert uses[result[0]] == 1
    print("8 history blocks match the streaming plan")


def test_manifest():
    ops, _ = read_graph(MODEL.read_bytes())
    counts = Counter(kind for kind, _, _ in ops)
    section = MANIFEST.read_text().split("\nops:\n")[1].split("\nkernels:")[0]
    declared = set(re.findall(r"^  - (\w+)$", section, re.M))
    assert counts and set(counts) == declared, (counts, declared)
    print(f"{sum(counts.values())} nodes, {len(counts)} operator types match the manifest")


if __name__ == "__main__":
    test_manifest()
    test_stream_plan()
