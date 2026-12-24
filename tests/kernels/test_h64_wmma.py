"""CPU model of the gfx12 H64 fragment layout. Run with the BASALT_H64_TABLE path.

Checks symbol order and diagonal selection against a serial FP64 dot. FP32
rounding after a K=16 dot is a model, not an emulation of WMMA arithmetic.
"""
import hashlib
import random
import struct
import sys
from pathlib import Path


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def split(x):
    hi = struct.unpack("<e", struct.pack("<e", x))[0]
    lo = struct.unpack("<e", struct.pack("<e", (x - hi) * 2048))[0]
    return hi, lo


def reverse_pairs(w):
    return sum(((w >> (2 * i)) & 3) << (10 - 2 * i) for i in range(6))


def block(data, x, levels, table, seen):
    symbols = [(data[i // 4] >> (2 * (i % 4))) & 3 for i in range(64)]
    states = [sum(symbols[(i - j) % 64] << (2 * j) for j in range(6)) for i in range(64)]
    expected = sum(z * levels[k] for k, z in zip(states, x))
    words = struct.unpack("<4I", data)
    tails = [(words[i] >> 16) | (words[i + 2] & 0xffff0000) for i in (0, 1)]
    offsets = [(lane & 2) * 16 + (lane & 1) * 8 + (lane >> 4) * 16 for lane in range(32)]
    peak = [max(map(abs, x[o:o + 8])) for o in offsets]
    for mask in (1, 2, 16):
        peak = [max(p, peak[i ^ mask]) for i, p in enumerate(peak)]
    assert min(peak) == max(peak) == max(map(abs, x))
    exponent = struct.unpack("<I", struct.pack("<f", peak[0]))[0] >> 23
    boost = 2.0 ** (140 - max(14, exponent))
    a = [[split(z * boost)[(lane >> 2) & 1] for z in x[o:o + 8]]
         for lane, o in enumerate(offsets)]
    major = cross = minor = 0.0
    for s in range(4):
        b = []
        for half in (0, 1):
            word = words[half + (s & 2)]
            peer = tails[1 - half]
            prev = peer if half else ((peer >> 16) | (peer << 16)) & 0xffffffff
            before = word if s & 1 else prev >> (16 if s >= 2 else 0)
            current = word >> 16 if s & 1 else word
            window = ((before & 0xffff) | ((current & 0xffff) << 16)) >> 6
            for i in range(8):
                raw = (window >> (i * 2)) & 4095
                assert reverse_pairs(raw) == states[offsets[half * 16 + s] + i]
                seen.add(raw)
                b.append(split(table[raw]))

        def dot(r, j):
            return f32(sum(z * w[j] for z, w in zip(a[r] + a[r + 16], b)))

        major = f32(major + dot(s, 0))
        cross = f32(cross + f32(dot(s + 4, 0) + dot(s, 1)))
        minor = f32(minor + dot(s + 4, 1))
    return f32(f32(minor / 2048 + cross) / 2048 + major) / boost, expected


def verify(path):
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f"
    levels = struct.unpack("<4096f", data)
    table = [levels[reverse_pairs(i)] for i in range(4096)]
    rng = random.Random(9347)
    for width in (512, 2048):
        seen = set()
        errors = []
        for amplitude in (1, 0, 1e-14, 1e8):
            for _ in range(32):
                result = ref = 0.0
                for _ in range(width // 64):
                    x = [f32(amplitude * rng.uniform(-1, 1)) for _ in range(64)]
                    value, expected = block(rng.randbytes(16), x, levels, table, seen)
                    scale = split(rng.uniform(.01, .04))[0]
                    result = f32(result + f32(scale * value))
                    ref += scale * expected
                assert abs(result - ref) <= 2e-6 * (amplitude + abs(ref))
                if amplitude == 1:
                    errors.append(abs(result - ref))
        assert len(seen) == 4096
        print(f"CPU model width={width} windows={len(seen)} unit_input_max_abs={max(errors):.9g}")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
