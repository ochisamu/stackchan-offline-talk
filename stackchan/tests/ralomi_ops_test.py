"""Check the StackChan ESP-DL manifest against the pinned, unencrypted Ralomi model."""
from collections import Counter
from pathlib import Path
import re
import struct

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / ".cache/ralomi/esp32s3/ralomi_w16a16_stream100.espdl"
MANIFEST = ROOT / "stackchan/main/ralomi.compile_req.yml"


def graph_ops(data):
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

    graph = field(indirect(16), 7)  # Model.graph
    nodes = field(graph, 0)  # Graph.node
    for i in range(u32(nodes)):
        node = indirect(nodes + 4 + 4 * i)
        op = field(node, 3)  # Node.op_type
        yield data[op + 4:op + 4 + u32(op)].decode("ascii")


def test_manifest():
    counts = Counter(graph_ops(MODEL.read_bytes()))
    section = MANIFEST.read_text().split("\nops:\n")[1].split("\nkernels:")[0]
    declared = set(re.findall(r"^  - (\w+)$", section, re.M))
    assert counts and set(counts) == declared, (counts, declared)
    print(f"{sum(counts.values())} nodes, {len(counts)} operator types match the manifest")


if __name__ == "__main__":
    test_manifest()
