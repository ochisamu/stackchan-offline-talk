"""Small synthetic rows for the build-time Kohaku tables."""

import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chibi"))
from weight_tables import fp, prepare


def q3(scale, bias, values):
    bits = sum(v << (i * 3) for i, v in enumerate(values))
    return bytes([scale, bias]) + bits.to_bytes(12, "little")


class WeightTablesTest(unittest.TestCase):
    def test_q3_real_endpoints_and_row_offsets(self):
        # Two blocks per row. Include a row whose values are all negative.
        data = struct.pack("<4e", 0, -8, 1, -4)
        data += q3(255, 0, [5] * 31 + [2]) + q3(0, 255, [0] * 32)
        data += q3(255, 255, [6] * 32) + q3(255, 255, [1] * 32)
        peaks, packed, index = prepare([("ylinear", 0, 0, 64, 2, 3)], [data])
        # The S3 multiplies the rounded FP32 step by 255 and adds
        # the offset in one instruction. The result is one ulp below 3.
        self.assertEqual(peaks, [6, float.fromhex("0x1.7ffffep+1")])
        self.assertEqual(index, [(0, -1)])
        self.assertEqual(packed, b"")

    def test_q4_nibble_order_rounding_and_skips(self):
        one = struct.pack("<ee", 1, -2) + bytes([0x31, 0x40] * 8)
        zero = bytes(20)
        tensors = [
            ("ypos.weight", 0, 0, 32, 1, 3),
            ("other", 1, 1, 32, 1, 4),
            ("tacoustic_stack.blocks.4.attention.qkv.weight", 1, 1, 32, 1, 4),
            ("tacoustic_stack.blocks.4.expand.weight", 1, 1, 32, 2, 4),
            ("bias", 0, 0, 32, 1, 32),
            ("tacoustic_stack.blocks.4.project.weight", 1, 21, 32, 1, 4),
        ]
        peaks, packed, index = prepare(tensors, [b"", b"X" + one + zero])
        self.assertEqual(index, [(-1, -1), (0, -1), (1, -1), (2, 0), (-1, -1), (4, 64)])
        self.assertEqual(peaks, [2, 2, 2, fp(1e-10), fp(1e-10)])
        expected = [-64, -127] * 8 + [64, 127] * 8 + [0] * 64
        self.assertEqual(packed, struct.pack("<96b", *expected))


if __name__ == "__main__":
    unittest.main()
