"""CPU references for the actual type-46/type-39 Mistral5 transport layouts."""

import math
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mistral5_formats as M  # noqa: E402
import model_sections as S  # noqa: E402


def e4m3(code):
    exponent, mantissa = (code >> 3) & 15, code & 7
    magnitude = (mantissa * 2. ** -9 if exponent == 0
                 else (1 + mantissa / 8) * 2. ** (exponent - 7))
    return -magnitude if code & 128 else magnitude


def read_mxfp8(blob, rows, cols):
    """Scalar decoding of artifact/dequant.hpp's dequantize_mxfp8 layout."""
    result = np.empty((rows, cols), dtype=np.float64)
    for row in range(rows):
        for col in range(cols):
            block, offset = divmod(col, 128)
            start = (row * (cols // 128) + block) * 132
            exponent = blob[start + offset // 32] - 127
            result[row, col] = math.ldexp(e4m3(blob[start + 4 + offset]), exponent)
    return result


def nearest(value):
    magnitude = abs(float(value))
    code = min(range(127), key=lambda c: (abs(magnitude - e4m3(c)), c & 1, c))
    return code | (128 if value < 0 and code else 0)


class MistralFormatsTests(unittest.TestCase):
    def test_native_mxfp8_rows_use_four_scales_then_codes_and_preserve_given_scales(self):
        values = np.zeros((16, 128), dtype=np.float32)
        values[:, 0] = 2. ** -10
        values[:, 31] = 181
        scales = np.tile(np.array([1., 2, 4, 8], "f"), (16, 1))
        actual = M.encode_mxfp8(values, scales)
        self.assertEqual(len(actual), 16 * 132)
        self.assertEqual(list(actual[:4]), [127, 128, 129, 130])
        # Source scale=1 loses this subnormal tie; reselecting scale=.5
        # would retain it, changing the checkpoint's fake-quantized function.
        self.assertEqual(actual[4], 0)
        inferred = M.encode_mxfp8(values)
        self.assertEqual(inferred[0], 126)
        self.assertEqual(inferred[4], 1)
        decoded = read_mxfp8(actual, *values.shape)
        self.assertEqual(decoded[0, 0], 0)
        self.assertEqual(decoded[0, 31], 176)

    def test_e4m3_nearest_ties_to_even_saturation_and_signed_zero_convention(self):
        values = np.zeros((16, 128), dtype="f")
        values[:, :9] = [1.0625, 1.1875, -1.0625, -1.1875, 448, -448, 1000, -1000, -0.]
        actual = M.encode_mxfp8(values, np.ones((16, 4), dtype="f"))
        self.assertEqual(list(actual[4:13]), [0x38, 0x3a, 0xb8, 0xba, 0x7e, 0xfe, 0x7e, 0xfe, 0])

    def test_random_given_scales_match_independent_scalar_rounding_and_row_chunks(self):
        rng = np.random.default_rng(591)
        values = (rng.normal(size=(16, 256)) * 27).astype("f")
        exponents = rng.integers(-3, 5, size=(16, 8))
        scales = np.ldexp(np.ones((16, 8), dtype="f"), exponents)
        actual = M.encode_mxfp8(values, scales)
        expected = np.empty(values.shape, dtype=np.float64)
        for row in range(16):
            for col in range(256):
                scale = float(scales[row, col // 32])
                expected[row, col] = e4m3(nearest(float(values[row, col]) / scale)) * scale
        np.testing.assert_array_equal(read_mxfp8(actual, 16, 256), expected)
        self.assertEqual(actual, b"".join(M.encode_mxfp8(values[r:r + 1], scales[r:r + 1]) for r in range(16)))
        self.assertEqual(M.encode_mxfp8(values), b"".join(M.encode_mxfp8(values[r:r + 1]) for r in range(16)))

    def test_inferred_scale_boundaries_zero_groups_and_native_dense_width(self):
        values = np.zeros((16, 3072), dtype="f")
        values[:, 0] = 448
        values[:, 32] = np.nextafter(np.float32(448), np.float32(np.inf))
        values[:, 64] = 224
        raw = M.encode_mxfp8(values)
        self.assertEqual(len(raw), 16 * (3072 // 128) * 132)
        self.assertEqual(list(raw[:4]), [127, 128, 126, 0])
        decoded = read_mxfp8(raw, 16, 3072)
        self.assertTrue(np.isfinite(decoded).all())
        self.assertEqual(np.count_nonzero(decoded), 16 * 3)

    def test_dense_shape_dtype_nonfinite_and_non_ue8m0_scales_rejected(self):
        for values in (np.zeros((16, 127), "f"), np.zeros((0, 128), "f"),
                       np.zeros((16, 128), "d"), np.full((16, 128), np.nan, "f"),
                       np.full((16, 128), np.inf, "f")):
            with self.assertRaises(S.ConvertError):
                M.encode_mxfp8(values)
        values = np.ones((16, 128), "f")
        for scales in (np.ones((16, 3), "f"), np.ones((16, 4), "d"),
                       np.zeros((16, 4), "f"), np.full((16, 4), -1, "f"),
                       np.full((16, 4), 3, "f"), np.full((16, 4), np.nan, "f"),
                       np.full((16, 4), 2. ** -128, "f")):
            with self.assertRaises(S.ConvertError):
                M.encode_mxfp8(values, scales)

    def test_mxfp4_all_nibbles_scales_and_source_immutability(self):
        nibbles = (np.arange(2 * 768).reshape(2, 768) % 16).astype("u1")
        source = nibbles[:, ::2] | (nibbles[:, 1::2] << 4)
        scales = np.arange(2 * 24, dtype="u1").reshape(2, 24) + 108
        before, scale_before = source.copy(), scales.copy()
        source.setflags(write=False)
        scales.setflags(write=False)
        packed = M.repack_mxfp4(source, scales)
        self.assertEqual(len(packed), 2 * (768 // 32) * 17)
        restored = np.empty_like(nibbles)
        for row in range(2):
            for block in range(24):
                at = (row * 24 + block) * 17
                self.assertEqual(packed[at], int(scales[row, block]))
                for col in range(32):
                    byte = packed[at + 1 + col % 16]
                    restored[row, 32 * block + col] = (byte >> (4 if col >= 16 else 0)) & 15
        np.testing.assert_array_equal(restored, nibbles)
        np.testing.assert_array_equal(source, before)
        np.testing.assert_array_equal(scales, scale_before)
        self.assertTrue((restored == 8).any())  # negative-zero E2M1 bit pattern is retained

    def test_mxfp4_native_reader_scalar_values_and_up_down_concatenation(self):
        rng = np.random.default_rng(384)
        source = rng.integers(0, 256, size=(16, 32), dtype="u1")
        scales = rng.integers(110, 125, size=(16, 2), dtype="u1")
        up = M.repack_mxfp4(source, scales)
        down = M.repack_mxfp4(source[::-1], scales[::-1])
        pair = up + down
        self.assertEqual(len(pair), 2 * 16 * 2 * 17)
        lut = [0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6]
        for row in range(16):
            for col in range(64):
                native_nibble = (int(source[row, col // 2]) >> (4 if col % 2 else 0)) & 15
                expected = math.ldexp(lut[native_nibble], int(scales[row, col // 32]) - 127)
                start = (row * 2 + col // 32) * 17
                byte = up[start + 1 + col % 16]
                ggml_nibble = (byte >> (4 if col % 32 >= 16 else 0)) & 15
                # The native reader doubles its E2M1 table and halves UE8M0.
                actual = math.ldexp(2 * lut[ggml_nibble], int(up[start]) - 128)
                self.assertEqual(actual, expected)

    def test_mxfp4_invalid_dtype_shape_and_nan_scale_rejected(self):
        for weight, scales in ((np.zeros((1, 15), "u1"), np.zeros((1, 1), "u1")),
                               (np.zeros((1, 16), "i1"), np.zeros((1, 1), "u1")),
                               (np.zeros((1, 16), "u1"), np.zeros((1, 2), "u1")),
                               (np.zeros((1, 16), "u1"), np.full((1, 1), 255, "u1"))):
            with self.assertRaises(S.ConvertError):
                M.repack_mxfp4(weight, scales)
        # UE8M0 byte 0 is a valid 2^-127 scale, not a NaN/zero placeholder.
        self.assertEqual(M.repack_mxfp4(np.zeros((1, 16), "u1"), np.zeros((1, 1), "u1")), bytes(17))


if __name__ == "__main__":
    unittest.main()
