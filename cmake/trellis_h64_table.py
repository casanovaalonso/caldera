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


def generate(source, destination):
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f":
        raise ValueError("wrong circular H64 codebook, expected the pinned 4096 FP32 levels")
    values = struct.unpack("<4096f", data)
    write_table(destination, values)
    write_table(destination.with_name("trellis_h64_windows.inc"),
                (values[reverse_pairs(i)] for i in range(4096)))


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
