"""Check the packed register lookup on all four-code inputs."""
from pathlib import Path
import re
import struct
import unittest


def permute(table, sel):
    # PTX prmt.b32 in its default mode. A high bit selects sign extension.
    def pick(j):
        v = table[j & 7]
        return v if j < 8 else 255 * (v >> 7)
    return bytes(pick((sel >> bit) & 15) for bit in (0, 4, 8, 12))


class Nf4Packing(unittest.TestCase):
    def test_four_codes(self):
        source = (Path(__file__).resolve().parents[1] / "kernels" / "tensor.cuh").read_text()
        literals = re.findall(r"n2_pick_bytes\(0x([0-9a-f]{8})u,0x([0-9a-f]{8})u,", source)
        lo, sign, hi = [struct.pack("<II", int(a, 16), int(b, 16)) for a, b in literals]

        positive = [0.12841796875, 0.387939453125, 0.65673828125, 0.9423828125,
                    1.255859375, 1.6181640625, 2.068359375, 2.732421875]
        original = [struct.pack("<e", v) for v in [-v for v in reversed(positive)] + positive]
        for word in range(65536):
            codes = word ^ (((~word >> 3) & 0x1111) * 7)
            indices = codes & 0x7777
            flip = permute(sign, codes)
            upper = bytes(h ^ ((v << 1) & 0x80) for v, h in zip(flip, permute(hi, indices)))
            combined = permute(lo, indices) + upper
            decoded = permute(combined, 0x5140) + permute(combined, 0x7362)
            expected = b"".join(original[(word >> s) & 15] for s in (0, 4, 8, 12))
            self.assertEqual(decoded, expected, hex(word))
