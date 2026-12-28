#!/usr/bin/env python3
"""Splice pre-encoded circular H64 routed experts into a Qwen4-35B-A3B STQ pack.

--source DIR holds manifest.json with format, table_sha256, base_header_sha256 and layers (decimal
layer ID -> SHA-256 of layer-NN.bin). Each file holds 256 experts in the
base router's order, each gate | up | down in row order, without padding.
The encoder is responsible for router alignment and circular state. Neither
can be recovered from the symbols. --check-layer needs just the selected layer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_sections as S  # noqa: E402
from model_file import HEADER_BYTES, ModelFile  # noqa: E402
from stq_pack import PAIR1_TYPE_BASE, PAIR1_N_MIN, PAIR1_N_MAX, pair1_blob_bytes  # noqa: E402

FORMAT = "trellis-h64-circular-v1"
TABLE_SHA256 = "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f"
TYPE = 224
LAYERS, EXPERTS, HIDDEN, FF = 40, 256, 2048, 512
BLOCK_BYTES = 18
BLOB_BYTES = 3 * HIDDEN * FF // 64 * BLOCK_BYTES


def layout_text(layer_count: int | None = None) -> bytes:
    if layer_count is None:
        layer_count = LAYERS
    stride = EXPERTS * BLOB_BYTES
    header = (f"# experts v7: layer gu_type d_type offset blob_bytes up_type "
              f"(n_expert {EXPERTS}, total {layer_count * stride})\n"
              f"# format {FORMAT} table_sha256 {TABLE_SHA256}\n")
    return (header + "".join(f"{i} {TYPE} {TYPE} {i * stride} {BLOB_BYTES} {TYPE}\n"
                             for i in range(layer_count))).encode()


def receipt_json(raw: bytes):
    """Reject duplicate keys, non-standard constants and overflowing exponents."""
    def finite(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError(f"non-finite JSON number: {token}")
        return value

    return json.loads(raw, object_pairs_hook=_unique_object, parse_float=finite, parse_constant=finite)


def _unique_object(items: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_manifest(source: Path, check_layer: int | None = None, base: Path | None = None) -> dict[str, str]:
    data = receipt_json((source / "manifest.json").read_bytes())
    if not isinstance(data, dict) or data.get("format") != FORMAT or data.get("table_sha256") != TABLE_SHA256:
        raise ValueError(f"expected {FORMAT} and its pinned table_sha256")
    expected = data.get("base_header_sha256")
    if not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("missing or invalid base_header_sha256")
    if base is not None:
        # The section directory binds the expected dense routers and all preserved sections.
        with base.open("rb") as f:
            if hashlib.sha256(f.read(HEADER_BYTES)).hexdigest() != expected:
                raise ValueError("base header does not match the expert manifest")
    layers = data.get("layers")
    valid = {str(i) for i in range(LAYERS)}
    required = valid if check_layer is None else {str(check_layer)}
    if not isinstance(layers, dict) or not required <= layers.keys() <= valid:
        raise ValueError("missing or unexpected layer IDs in manifest")
    for key, digest in layers.items():
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"invalid SHA-256 for layer {key}")
    return layers


def layer_chunks(source: Path, layer: int, expected: str):
    path = source / f"layer-{layer:02d}.bin"
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for expert in range(EXPERTS):
            blob = f.read(BLOB_BYTES)
            if len(blob) != BLOB_BYTES:
                raise ValueError(f"{path}: incomplete expert {expert}")
            # Conservative FP16 prefill limit: 8 * max(abs(level)) * 2474 < 65504.
            scales = np.frombuffer(blob, dtype="<u2")[::BLOCK_BYTES // 2]
            invalid = (scales == 0) | (scales > 0x68d5)
            if invalid.any():
                raise ValueError(f"{path}: expert {expert} block {invalid.argmax()}: invalid FP16 scale")
            digest.update(blob)
            yield blob
        if f.read(1):
            raise ValueError(f"{path}: trailing bytes")
    if digest.hexdigest() != expected:
        raise ValueError(f"{path}: SHA-256 mismatch")


def check_pair1(gate: int, down: int, up: int, blob: int) -> None:
    ng, nd = (PAIR1_N_MIN + 2 * (t - PAIR1_TYPE_BASE) for t in (gate, down))
    if (gate != up or min(ng, nd) < PAIR1_N_MIN or max(ng, nd) > PAIR1_N_MAX
            or blob != pair1_blob_bytes(HIDDEN, FF, ng, nd)):
        raise ValueError(f"bad STQ PAIR1 types or size: {gate} {down} {up} {blob}")


def check_stq(layout: bytes, size: int) -> None:
    """v8 associates entries by layer and expert ID, independent of line order."""
    header, *rows = layout.decode().splitlines()
    if not header.startswith("# experts v8:") or f"(n_expert {EXPERTS}, total {size})" not in header:
        raise ValueError("expected STQ v8 expert layout")
    layers = {}
    sizes = [dict() for _ in range(LAYERS)]
    for row in rows:
        if not row or row.startswith("#"):
            continue
        fields = row.split()
        if fields[0] == "e":
            i, e, gate, down, up, blob = map(int, fields[1:])
            if not (0 <= i < LAYERS and 0 <= e < EXPERTS) or e in sizes[i]:
                raise ValueError(f"invalid or duplicate STQ expert {i}/{e}")
            sizes[i][e] = blob
        else:
            i, gate, down, off, blob, up = map(int, fields)
            if not 0 <= i < LAYERS or i in layers:
                raise ValueError(f"invalid or duplicate STQ layer {i}")
            layers[i] = off, blob
        check_pair1(gate, down, up, blob)
    offset = 0
    for i, experts in enumerate(sizes):
        if i not in layers or layers[i][0] != offset:
            raise ValueError(f"bad STQ layer {i} or offset")
        maximum = layers[i][1]
        if experts and (len(experts) != EXPERTS or max(experts.values()) != maximum):
            raise ValueError(f"bad STQ layer {i} expert count or maximum blob size")
        offset += sum(experts.values()) if experts else maximum * EXPERTS
    if offset != size:
        raise ValueError("STQ layout disagrees with experts section")


def build_pack(base: Path, source: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError(out)
    layers = read_manifest(source, base=base)
    mf = ModelFile(str(base))
    for name in ("meta", "experts.layout", "experts", "dense", "dense.index", "gguf", "hc_fp8",
                 "head_i8", "dense_i8", "tokenizer/tokenizer.json", "tokenizer/token_type.json",
                 "tokenizer/vocab.json", "tokenizer/merges.txt"):
        if name not in mf.sections or not mf.section(name)[1]:
            raise ValueError(f"{base}: missing {name}")
    for name in ("meta", "experts.layout"):
        if not mf.verify(name):
            raise ValueError(f"{base}: {name} SHA-256 mismatch")
    meta = receipt_json(mf.read("meta"))
    if not isinstance(meta, dict):
        raise ValueError("expected base metadata object")
    tensors = meta.get("tensors")
    if not isinstance(tensors, dict) or not {"token_embd.weight", "per_layer_token_embd.weight"} <= tensors.keys():
        raise ValueError("missing Qwen4 embedding tensors")
    kv = meta.get("gguf_kv") or {}
    geometry = {"general.architecture": "qwen4exp", "qwen4exp.block_count": LAYERS,
                "qwen4exp.expert_count": EXPERTS, "qwen4exp.embedding_length": HIDDEN,
                "qwen4exp.expert_feed_forward_length": FF}
    if any(kv.get(k) != v for k, v in geometry.items()):
        raise ValueError(f"{base}: expected Qwen4-35B-A3B geometry")
    check_stq(mf.read("experts.layout"), mf.section("experts")[1])
    meta.pop("stq", None)
    meta["name"] = kv["general.name"] = "Qwen4-35B-A3B Trellis H64 2.25bpw"
    meta.setdefault("checkpoint", {})["experts"] = {
        "format": FORMAT, "table_sha256": TABLE_SHA256, "type_id": TYPE,
        "bits_per_weight": 2.25, "layer_sha256": layers,
    }

    partial, w = S.stage_pack(out)
    try:
        w.add_bytes("experts.layout", layout_text())
        written = w.add_chunks("experts", (b for i in range(LAYERS) for b in layer_chunks(source, i, layers[str(i)])))
        if written != LAYERS * EXPERTS * BLOB_BYTES:
            raise ValueError("incorrect H64 section length")
        for name, (offset, size, digest) in mf.sections.items():
            if name in ("meta", "experts.layout", "experts"):
                continue
            w.add_file(name, str(base), offset, size)
            if w.entries[-1][3] != digest:
                raise ValueError(f"{base}: {name} SHA-256 mismatch")
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
        w.close()
    except BaseException:
        w.f.close()
        partial.unlink(missing_ok=True)
        raise
    S.publish_pack(partial, out, force=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--check-layer", type=int)
    ap.add_argument("--base", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    try:
        if args.check_layer is not None:
            if args.base or args.out:
                ap.error("--check-layer takes only --source")
            i = args.check_layer
            layers = read_manifest(args.source, i)
            size = sum(map(len, layer_chunks(args.source, i, layers[str(i)])))
            print(f"Layer {i}: verified {size} bytes, scales and SHA-256")
        else:
            if not args.base or not args.out:
                ap.error("specify --base and --out to build a pack, or --check-layer ID")
            build_pack(args.base, args.source, args.out)
            print(f"Wrote {args.out}")
    except (OSError, ValueError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
