"""Verify the frozen little-endian FP32 codebook before compiling either reader."""
import hashlib
import struct
import sys
from pathlib import Path


def reverse_pairs(raw):
    """Convert six chronological packed symbols to the encoder's state."""
    state = 0
    for _ in range(6):
        state = (state << 2) | (raw & 3)
        raw >>= 2
    return state


def write_table(destination, values):
    text = "".join(f"{value.hex()}f,\n" for value in values)
    if not destination.exists() or destination.read_text() != text:
        destination.write_text(text, encoding="ascii")


def check_split_bounds(values):
    """Bound all signed partial sums of a valid 64-state path. Allowing open paths is conservative."""
    unit = 1 << 35
    levels = [int(abs(value) * unit) for value in values]
    if not all((unit >> 12) < n < 4 * unit and n == abs(v) * unit for n, v in zip(levels, values)):
        raise ValueError("H64 levels outside the exact split grid")
    best = levels
    for _ in range(63):
        # Four choices of next symbol. The oldest symbol falls out of the 12-bit state.
        suffix = [max(best[i:i + 4]) for i in range(0, 4096, 4)]
        best = [n + suffix[i & 1023] for i, n in enumerate(levels)]
    # A mantissa below two, then FP32 product rounding and high-part rounding.
    high = 2 * max(best) + 64 * ((unit >> 22) + (unit >> 17))
    if high >= 256 * unit or 64 * (unit >> 17) > 1 << 24:
        raise ValueError("H64 butterfly can exceed the exact FP32 range")


def generate(source, destination):
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f":
        raise ValueError("wrong circular H64 codebook, expected the pinned 4096 FP32 levels")
    values = struct.unpack("<4096f", data)
    check_split_bounds(values)
    write_table(destination, values)
    write_table(destination.with_name("trellis_h64_windows.inc"),
                (values[reverse_pairs(i)] for i in range(4096)))


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
