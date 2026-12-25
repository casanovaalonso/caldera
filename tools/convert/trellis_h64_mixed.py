#!/usr/bin/env python3
"""Assemble mixed-down Qwen4 H64 packs from an immutable uniform H64 base.

--source contains manifest.json and layer-NN.bin: raw Q4 down matrices in
ascending premium expert ID order. Optional gu-NN.bin holds gate|up Q4 matrices
for full_ids (a subset of premium IDs). No encoding or GPU work is performed.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trellis_h64 as H  # noqa: E402

FORMAT = "trellis-h64-mixed-down-v1"
TABLE_SHA256 = H.TABLE_SHA256
BASE_BYTES = 25322475195
BASE_SHA256 = "26538914d9144684534b92e4fcd90d4316690e596d0ac90277bbbb3e4eb734f3"
LAYERS, EXPERTS, HIDDEN, FF = 40, 256, 2048, 512
H64_MATRIX_BYTES = 294912
Q4_MATRIX_BYTES = 557056
Q4_HEADER = b"\x00\x00H64Q4D" + bytes(8)
Q4_GATE_HEADER = b"\x00\x00H64Q4G" + bytes(8)
Q4_UP_HEADER = b"\x00\x00H64Q4U" + bytes(8)
H64_BLOB_BYTES = 3 * H64_MATRIX_BYTES
MIXED_BLOB_BYTES = 2 * H64_MATRIX_BYTES + len(Q4_HEADER) + Q4_MATRIX_BYTES
FULL_BLOB_BYTES = 3 * (len(Q4_HEADER) + Q4_MATRIX_BYTES)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(16 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(source: Path, premium: int | None = None) -> dict:
    data = json.loads((source / "manifest.json").read_bytes(), object_pairs_hook=H._unique_object)
    if not isinstance(data, dict) or data.get("format") != FORMAT or data.get("table_sha256") != TABLE_SHA256:
        raise ValueError(f"expected {FORMAT} and its pinned table_sha256")
    count = data.get("premium")
    if type(count) is not int or not 1 <= count < EXPERTS:
        raise ValueError(f"premium must be an integer in 1..{EXPERTS - 1}")
    if premium is not None and count != premium:
        raise ValueError("manifest premium does not match --premium")
    full = data.get("full", 0)
    if type(full) is not int or not 0 <= full <= count:
        raise ValueError("full must be an integer in 0..premium")
    layers = data.get("layers")
    if not isinstance(layers, dict) or set(layers) != {str(i) for i in range(LAYERS)}:
        raise ValueError("missing or unexpected layer IDs in manifest")
    for key, entry in layers.items():
        if not isinstance(entry, dict):
            raise ValueError(f"invalid manifest layer {key}")
        ids, digest = entry.get("ids"), entry.get("sha256")
        if (not isinstance(ids, list) or len(ids) != count
                or any(type(e) is not int or not 0 <= e < EXPERTS for e in ids)
                or ids != sorted(set(ids))):
            raise ValueError(f"layer {key}: expected {count} unique ascending expert IDs")
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"layer {key}: invalid SHA-256")
        full_ids = entry.get("full_ids", [])
        if (not isinstance(full_ids, list) or len(full_ids) != full
                or any(type(e) is not int for e in full_ids)
                or full_ids != sorted(set(full_ids)) or not set(full_ids) <= set(ids)):
            raise ValueError(f"layer {key}: expected {full} unique ascending full_ids subset of ids")
        if full:
            gu_digest = entry.get("gu_sha256")
            if not isinstance(gu_digest, str) or not re.fullmatch("[0-9a-f]{64}", gu_digest):
                raise ValueError(f"layer {key}: invalid GU SHA-256")
            gu_path = source / f"gu-{int(key):02d}.bin"
            if gu_path.stat().st_size != full * 2 * Q4_MATRIX_BYTES:
                raise ValueError(f"{gu_path}: expected {full * 2 * Q4_MATRIX_BYTES} bytes")
        path = source / f"layer-{int(key):02d}.bin"
        if path.stat().st_size != count * Q4_MATRIX_BYTES:
            raise ValueError(f"{path}: expected {count * Q4_MATRIX_BYTES} bytes")
    return data


def layer_bytes(premium: int, full: int = 0) -> int:
    return ((EXPERTS - premium) * H64_BLOB_BYTES
            + (premium - full) * MIXED_BLOB_BYTES + full * FULL_BLOB_BYTES)


def layout_text(manifest: dict) -> bytes:
    full = manifest.get("full", 0)
    stride = layer_bytes(manifest["premium"], full)
    maximum = FULL_BLOB_BYTES if full else MIXED_BLOB_BYTES
    rows = [f"# experts v8: layer gu_type d_type offset max_blob_bytes up_type "
            f"(n_expert {EXPERTS}, total {LAYERS * stride})",
            f"# format {FORMAT} table_sha256 {TABLE_SHA256}"]
    for layer in range(LAYERS):
        rows.append(f"{layer} 224 224 {layer * stride} {maximum} 224")
        premium_ids = set(manifest["layers"][str(layer)]["ids"])
        full_ids = set(manifest["layers"][str(layer)].get("full_ids", []))
        for expert in range(EXPERTS):
            gu = 225 if expert in full_ids else 224
            down = 225 if expert in premium_ids else 224
            size = MIXED_BLOB_BYTES if down == 225 else H64_BLOB_BYTES
            if gu == 225:
                size = FULL_BLOB_BYTES
            rows.append(f"e {layer} {expert} {gu} {down} {gu} {size}")
    return ("\n".join(rows) + "\n").encode()


def check_base(base: Path):
    if base.stat().st_size != BASE_BYTES:
        raise ValueError(f"{base}: expected pinned base size {BASE_BYTES}")
    if _sha256(base) != BASE_SHA256:
        raise ValueError(f"{base}: pinned base SHA-256 mismatch")
    mf = H.ModelFile(str(base))
    for name in ("meta", "experts.layout", "experts", "dense", "dense.index", "gguf", "hc_fp8",
                 "head_i8", "dense_i8", "tokenizer/tokenizer.json", "tokenizer/token_type.json",
                 "tokenizer/vocab.json", "tokenizer/merges.txt"):
        if name not in mf.sections or not mf.section(name)[1]:
            raise ValueError(f"{base}: missing {name}")
    for name in ("meta", "experts.layout"):
        if not mf.verify(name):
            raise ValueError(f"{base}: {name} SHA-256 mismatch")
    expected_size = LAYERS * EXPERTS * H64_BLOB_BYTES
    rows = [f"# experts v7: layer gu_type d_type offset blob_bytes up_type "
            f"(n_expert {EXPERTS}, total {expected_size})",
            f"# format {H.FORMAT} table_sha256 {TABLE_SHA256}"]
    rows.extend(f"{i} 224 224 {i * EXPERTS * H64_BLOB_BYTES} {H64_BLOB_BYTES} 224"
                for i in range(LAYERS))
    if mf.section("experts")[1] != expected_size or mf.read("experts.layout") != ("\n".join(rows) + "\n").encode():
        raise ValueError("expected uniform circular H64 v7 base layout")
    meta = json.loads(mf.read("meta"), object_pairs_hook=H._unique_object)
    if not isinstance(meta, dict):
        raise ValueError("expected base metadata object")
    kv = meta.get("gguf_kv")
    geometry = {"general.architecture": "qwen4exp", "qwen4exp.block_count": LAYERS,
                "qwen4exp.expert_count": EXPERTS, "qwen4exp.embedding_length": HIDDEN,
                "qwen4exp.expert_feed_forward_length": FF}
    if not isinstance(kv, dict) or any(kv.get(k) != v for k, v in geometry.items()):
        raise ValueError("expected Qwen4-35B-A3B geometry")
    tensors = meta.get("tensors")
    if not isinstance(tensors, dict) or not {"token_embd.weight", "per_layer_token_embd.weight"} <= tensors.keys():
        raise ValueError("missing Qwen4 embedding tensors")
    return mf, meta


def expert_chunks(base: Path, source: Path, mf, manifest: dict):
    """One sequential base read; retained gate/up and nonpremium blobs are exact."""
    with base.open("rb") as original:
        original.seek(mf.section("experts")[0])
        base_digest = hashlib.sha256()
        for layer in range(LAYERS):
            entry = manifest["layers"][str(layer)]
            premium_ids = set(entry["ids"])
            full_ids = set(entry.get("full_ids", []))
            gu_digest = hashlib.sha256()
            digest = hashlib.sha256()
            path = source / f"layer-{layer:02d}.bin"
            gu_path = source / f"gu-{layer:02d}.bin"
            with path.open("rb") as q4, (gu_path.open("rb") if full_ids else nullcontext()) as gu:
                for expert in range(EXPERTS):
                    blob = original.read(H64_BLOB_BYTES)
                    if len(blob) != H64_BLOB_BYTES:
                        raise ValueError("base experts: short read")
                    base_digest.update(blob)
                    if expert in premium_ids:
                        down = q4.read(Q4_MATRIX_BYTES)
                        if len(down) != Q4_MATRIX_BYTES:
                            raise ValueError(f"{path}: incomplete expert {expert}")
                        digest.update(down)
                        if expert in full_ids:
                            gate_up = gu.read(2 * Q4_MATRIX_BYTES)
                            if len(gate_up) != 2 * Q4_MATRIX_BYTES:
                                raise ValueError(f"{gu_path}: incomplete expert {expert}")
                            gu_digest.update(gate_up)
                            yield (Q4_GATE_HEADER + gate_up[:Q4_MATRIX_BYTES]
                                   + Q4_UP_HEADER + gate_up[Q4_MATRIX_BYTES:] + Q4_HEADER + down)
                        else:
                            yield blob[:2 * H64_MATRIX_BYTES] + Q4_HEADER + down
                    else:
                        yield blob
                if gu is not None and gu.read(1):
                    raise ValueError(f"{gu_path}: trailing bytes")
                if q4.read(1):
                    raise ValueError(f"{path}: trailing bytes")
            if full_ids and gu_digest.hexdigest() != entry["gu_sha256"]:
                raise ValueError(f"{gu_path}: SHA-256 mismatch")
            if digest.hexdigest() != entry["sha256"]:
                raise ValueError(f"{path}: SHA-256 mismatch")
        if base_digest.digest() != mf.sections["experts"][2]:
            raise ValueError("base experts SHA-256 mismatch")


def build_pack(base: Path, source: Path, out: Path, premium: int | None = None) -> None:
    if out.exists():
        raise FileExistsError(out)
    manifest = read_manifest(source, premium)
    mf, meta = check_base(base)
    full = manifest.get("full", 0)
    size = LAYERS * layer_bytes(manifest["premium"], full)
    meta.pop("stq", None)
    meta["name"] = meta["gguf_kv"]["general.name"] = "Qwen4-H64-Mixed-Down"
    meta.setdefault("checkpoint", {})["experts"] = {
        "format": FORMAT, "table_sha256": TABLE_SHA256,
        "base_sha256": BASE_SHA256, "premium": manifest["premium"],
        "full": full, "down_only": manifest["premium"] - full,
        "h64": EXPERTS - manifest["premium"],
        "gate_types": [224, 225] if full else [224],
        "up_types": [224, 225] if full else [224], "down_types": [224, 225],
        "experts_bytes": size, "experts_gib": round(size / (1024**3), 3),
        "bits_per_weight": (size * 8) / (LAYERS * EXPERTS * HIDDEN * FF * 3),
        "layers": manifest["layers"],
    }
    partial, writer = H.S.stage_pack(out)
    try:
        writer.add_bytes("experts.layout", layout_text(manifest))
        if writer.add_chunks("experts", expert_chunks(base, source, mf, manifest)) != size:
            raise ValueError("incorrect mixed H64 section length")
        for name, (offset, length, digest) in mf.sections.items():
            if name in ("meta", "experts.layout", "experts"):
                continue
            writer.add_file(name, str(base), offset, length)
            if writer.entries[-1][3] != digest:
                raise ValueError(f"{base}: {name} SHA-256 mismatch")
        writer.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
        writer.close()
    except BaseException:
        writer.f.close()
        partial.unlink(missing_ok=True)
        raise
    H.S.publish_pack(partial, out, force=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--premium", type=int, help="require this many premium experts per layer (1..255)")
    args = parser.parse_args()
    try:
        if args.premium is not None and not 1 <= args.premium <= 255:
            raise ValueError("--premium must be in 1..255")
        build_pack(args.base, args.source, args.out, args.premium)
        print(f"Wrote {args.out}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
