"""Optional NumPy check of generated H64 levels and single-token projection errors."""
import argparse
import hashlib
from pathlib import Path

import numpy as np


EXPERT_BYTES = 3 * 2048 * 512 // 64 * 18
H = np.array([[(-1.) ** ((i & j).bit_count()) / 8 for j in range(64)] for i in range(64)])


def table(path):
    values = np.array([float.fromhex(s.removesuffix("f,")) for s in path.read_text().splitlines()], "<f4")
    if values.shape != (4096,) or not np.isfinite(values).all():
        raise ValueError(f"Invalid table {path}")
    return values


def coefficients(blocks, lookup, windows, seen):
    codes = blocks[:, 2:].copy()
    symbols = ((codes[:, :, None] >> np.arange(0, 8, 2, dtype="<u2")) & 3).reshape(-1, 64)
    states = sum(np.roll(symbols, age, axis=1) << (2 * age) for age in range(6))
    seen[states] = True
    words = codes.view("<u2").astype("<u4")
    bits = (np.roll(words, 1, axis=1) >> 6) | (words << 10)
    indices = ((bits[:, :, None] >> np.arange(0, 16, 2, dtype="<u4")) & 4095).reshape(-1, 64)
    scales = blocks[:, :2].copy().view("<f2").astype("<f4")
    if not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("Invalid scale")
    expected = lookup[states] * scales
    actual = windows[indices] * scales
    np.testing.assert_array_equal(expected.view("<u4"), actual.view("<u4"))
    return expected


def project(blocks, x, tables, seen, pairs):
    width = x.size
    coeff = coefficients(blocks, *tables, seen).reshape(-1, width)
    k = np.arange(1, width + 1, dtype="<u4")
    signs = np.where(((k * 2654435761) ^ (k * k * 2246822519)) >> 31, -1., 1.)
    # Use the explicit Walsh matrix, independent of the HIP butterfly order.
    dense = (coeff.reshape(len(coeff), -1, 64) @ H).transpose(0, 2, 1).reshape(-1, width)
    control = ((dense * signs).astype("<f4").astype("<f8") @ x.astype("<f8")).astype("<f4")
    rotated = ((x * signs).reshape(64, -1).T @ H.T).ravel().astype("<f4")
    trial = coeff @ rotated
    if not np.isfinite([control, trial]).all():
        raise ValueError("Nonfinite projection")
    pairs.append((control, trial))
    return control


def replay(root, generated, layers):
    tables = table(generated / "trellis_h64_levels.inc"), table(generated / "trellis_h64_windows.inc")
    if hashlib.sha256(tables[0].tobytes()).hexdigest() != "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f":
        raise ValueError("Unexpected H64 codebook")
    seen = np.zeros(4096, bool)
    pairs = []
    for layer in layers:
        stem = f"layer-{layer:02}"
        bank = root / "banks" / (stem + ".bin")
        capture = root / "capture" / (stem + ".bf16")
        ids = root / "capture" / (stem + ".ids")
        x = (np.fromfile(capture, "<u2", 2048).astype("<u4") << 16).view("<f4")
        routes = np.fromfile(ids, "<u2", 8)
        if (bank.stat().st_size != 256 * EXPERT_BYTES or x.size != 2048 or not np.isfinite(x).all()
                or len(set(routes)) != 8 or routes.max() >= 256):
            raise ValueError(f"Unexpected bank, activation or routes at {stem}")
        for expert in routes.tolist():
            gate, up, down = np.fromfile(bank, "u1", EXPERT_BYTES, offset=expert * EXPERT_BYTES).reshape(3, -1, 18)
            g = project(gate, x, tables, seen, pairs)
            u = project(up, x, tables, seen, pairs)
            # Isolate the down projection by feeding both paths the same control SwiGLU.
            project(down, g / (1 + np.exp(-g)) * u, tables, seen, pairs)
    a, b = [np.concatenate(v) for v in zip(*pairs)]
    err = a.astype("<f8") - b
    print("states", seen.sum(), "bit_exact_coefficients", len(pairs) * 2048 * 512)
    print("outputs", a.size, "bit_diffs", np.count_nonzero(a.view("<u4") != b.view("<u4")),
          "relative_l2", np.linalg.norm(err) / np.linalg.norm(a.astype("<f8")), "max_abs", np.max(abs(err)))
    np.testing.assert_allclose(b, a, rtol=2e-6, atol=2e-6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("generated", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[3, 18, 33])
    args = parser.parse_args()
    replay(args.data, args.generated, args.layers)
