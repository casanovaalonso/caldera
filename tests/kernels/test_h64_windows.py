"""Exercise the production table permutation and all word boundaries on CPU."""
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"cmake"))
import trellis_h64_table as table


class Windows(unittest.TestCase):
    def test_six_symbols_in_reverse_order(self):
        for raw in range(4096):
            expected = 0
            for i in range(6):
                expected = expected * 4 + ((raw >> (2*i)) & 3)
            self.assertEqual(table.reverse_pairs(raw), expected)

    def test_all_eight_words_wrap_inside_the_same_block(self):
        random_source = random.Random(79)
        for i in range(256):
            data = random_source.randbytes(16)
            words = struct.unpack("<8H", data)
            for j in range(64):
                group = j//8
                window = (words[group-1] >> 6) | (words[group] << 10)
                raw = (window >> (2*(j%8))) & 4095
                state = 0
                for pos in range(j-5, j+1):
                    symbol = (data[(pos % 64)//4] >> (2*(pos%4))) & 3
                    state = 4*state + symbol
                self.assertEqual(table.reverse_pairs(raw), state)

    def test_reject_unpinned_table_before_generation(self):
        payload = struct.pack("<4096f", *(float(i) for i in range(4096)))
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/"source.bin"
            src.write_bytes(payload)
            dest = Path(tmp)/"levels.inc"
            with self.assertRaises(ValueError):
                table.generate(src, dest)
            self.assertFalse(dest.exists())
            self.assertFalse((Path(tmp)/"trellis_h64_windows.inc").exists())


if __name__ == "__main__":
    unittest.main()
