#!/usr/bin/env python3
"""Splice Pumita's raw H64/Q4 routed matrices into a matching Qwen4 base pack.

Reuses Caldera's atomic pack writer and private H64/Q4 wire formats. The
base supplies dense tensors, router order, tokenizer and optional sections.
No quantization, downloads or device work is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath

import numpy as np

import trellis_h64 as H
import trellis_h64_mixed as M

FORMAT = "pumita-moe-v1"
# The STQ3 header binds all preserved section hashes, including dense weights and tokenizer.
BASE_HEADER_SHA256 = "e4a5e833d00a5ab76a8179b61ea30707bae0999deb68bd9b3a9ca4d1a17d2700"
ROLES = ("gate", "up", "down")
TIERS = {("h64", "h64", "h64"), ("h64", "h64", "q4"), ("q4", "q4", "q4")}
HEADERS = dict(gate=M.Q4_GATE_HEADER, up=M.Q4_UP_HEADER, down=M.Q4_HEADER)
REQUIRED = ("meta", "experts.layout", "experts", "dense", "dense.index", "gguf", "hc_fp8",
            "head_i8", "dense_i8", "tokenizer/tokenizer.json", "tokenizer/token_type.json",
            "tokenizer/vocab.json", "tokenizer/merges.txt")


def matrix_path(source: Path, entry: dict) -> Path:
    rel = entry.get("path")
    if not isinstance(rel, str) or not rel or "\\" in rel or ":" in rel:
        raise ValueError("matrix path must be relative POSIX")
    parts = PurePosixPath(rel)
    if parts.is_absolute() or any(p in ("", ".", "..") for p in rel.split("/")):
        raise ValueError("matrix path must be relative POSIX without traversal")
    path = (source / rel).resolve()
    if not path.is_relative_to(source.resolve()):
        raise ValueError("matrix path escapes source")
    return path


def read_manifest(source: Path) -> dict:
    data = H.receipt_json((source / "manifest.json").read_bytes())
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(f"expected {FORMAT}")
    if data.get("table_sha256") != H.TABLE_SHA256:
        raise ValueError("source codebook does not match the H64 table")
    spec = data.get("spec")
    keys = ("layers", "experts", "width", "mid", "top_k")
    if (not isinstance(spec, dict) or any(type(spec.get(k)) is not int or spec[k] <= 0 for k in keys)
            or spec["top_k"] > spec["experts"]):
        raise ValueError("invalid MoE spec")
    if (spec["width"], spec["mid"]) != (H.HIDDEN, H.FF):
        raise ValueError(f"Caldera H64 requires width={H.HIDDEN}, mid={H.FF}")
    experts = data.get("experts")
    if not isinstance(experts, list) or len(experts) != spec["layers"] * spec["experts"]:
        raise ValueError("incomplete expert manifest")
    mixed_layers = set()
    for index, expert in enumerate(experts):
        layer, eid = divmod(index, spec["experts"])
        if (not isinstance(expert, dict) or type(expert.get("layer")) is not int
                or type(expert.get("expert")) is not int
                or (expert["layer"], expert["expert"]) != (layer, eid)):
            raise ValueError("experts must be complete and in layer-major router order")
        matrices = expert.get("matrices")
        if not isinstance(matrices, dict) or set(matrices) != set(ROLES):
            raise ValueError("expected gate, up and down matrices")
        codecs = []
        for role in ROLES:
            matrix = matrices[role]
            if not isinstance(matrix, dict) or matrix.get("codec") not in ("h64", "q4"):
                raise ValueError("unsupported matrix codec")
            codecs.append(matrix["codec"])
            expected = M.H64_MATRIX_BYTES if matrix["codec"] == "h64" else M.Q4_MATRIX_BYTES
            if type(matrix.get("bytes")) is not int or matrix["bytes"] != expected:
                raise ValueError(f"{layer}/{eid}/{role}: expected {expected} raw bytes")
            digest = matrix.get("sha256")
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("invalid matrix SHA-256")
            if matrix_path(source, matrix).stat().st_size != expected:
                raise ValueError(f"{layer}/{eid}/{role}: matrix size mismatch")
        if tuple(codecs) not in TIERS:
            raise ValueError("Caldera supports H64, Q4 down-only, or full Q4 expert tiers")
        if "q4" in codecs:
            mixed_layers.add(layer)
    if mixed_layers and (spec["experts"] != H.EXPERTS or len(mixed_layers) != spec["layers"]):
        raise ValueError(f"Caldera mixed v8 requires {H.EXPERTS} experts and Q4 in every layer")
    return data


def check_base(base: Path, spec: dict):
    mf = H.ModelFile(str(base))
    for name in REQUIRED:
        if name not in mf.sections or not mf.section(name)[1]:
            raise ValueError(f"{base}: missing {name}")
    if not mf.verify("meta"):
        raise ValueError("base meta SHA-256 mismatch")
    meta = H.receipt_json(mf.read("meta"))
    if not isinstance(meta, dict):
        raise ValueError("expected base metadata object")
    kv = meta.get("gguf_kv")
    expected = {"general.architecture": "qwen4exp", "qwen4exp.block_count": spec["layers"],
                "qwen4exp.expert_count": spec["experts"], "qwen4exp.embedding_length": spec["width"],
                "qwen4exp.expert_feed_forward_length": spec["mid"],
                "qwen4exp.expert_used_count": spec["top_k"]}
    if not isinstance(kv, dict) or any(type(kv.get(k)) is not type(v) or kv.get(k) != v for k, v in expected.items()):
        raise ValueError("base Qwen4 geometry/router top_k does not match Pumita spec")
    tensors = meta.get("tensors")
    if not isinstance(tensors, dict) or not {"token_embd.weight", "per_layer_token_embd.weight"} <= tensors.keys():
        raise ValueError("missing Qwen4 embedding tensors")
    return mf, meta


def check_router(base: Path, mf, spec: dict, expected: str) -> None:
    """Bind router row order to the concatenated original BF16 tensors.

    The native dense index stores these as kind 4, with source offsets into
    `dense`. Hash layer 0 through layers-1, excluding alignment/padding bytes.
    """
    if not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("invalid router_sha256")
    if not mf.verify("dense.index"):
        raise ValueError("base dense.index SHA-256 mismatch")
    lines = mf.read("dense.index").decode("utf-8").splitlines()
    if not lines or lines[0] != "# dense index v3":
        raise ValueError("router pin requires dense index v3")
    routers = {}
    for line in lines[1:]:
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        match = re.fullmatch(r"blk\.(\d+)\.ffn_gate_inp\.weight", fields[0])
        if match is None:
            continue
        layer = int(match[1])
        if layer in routers or not 0 <= layer < spec["layers"] or len(fields) != 19:
            raise ValueError("invalid or duplicate base router index row")
        if fields[1:3] != ["0", "4"]:
            raise ValueError("router pin requires original BF16 dense tensors")
        offset, size, _, destination, width, experts = map(int, fields[3:9])
        dense_offset, dense_bytes = mf.section("dense")
        if ((width, experts) != (spec["width"], spec["experts"])
                or size != 2 * width * experts or destination != size
                or offset < 0 or offset + size > dense_bytes):
            raise ValueError("invalid base router tensor geometry or range")
        routers[layer] = dense_offset + offset, size
    if set(routers) != set(range(spec["layers"])):
        raise ValueError("missing BF16 router tensor in base dense index")
    digest = hashlib.sha256()
    with base.open("rb") as stream:
        for layer in range(spec["layers"]):
            offset, size = routers[layer]
            stream.seek(offset)
            raw = stream.read(size)
            if len(raw) != size:
                raise ValueError("incomplete BF16 base router tensor")
            digest.update(raw)
    if digest.hexdigest() != expected:
        raise ValueError("base router SHA-256 does not match Pumita router order")


def layout_text(manifest: dict) -> bytes:
    spec, experts = manifest["spec"], manifest["experts"]
    mixed = any(e["matrices"]["down"]["codec"] == "q4" for e in experts)
    sizes = [sum(m["bytes"] + (16 if m["codec"] == "q4" else 0)
                 for m in e["matrices"].values()) for e in experts]
    version, field = (8, "max_blob_bytes") if mixed else (7, "blob_bytes")
    marker = M.FORMAT if mixed else H.FORMAT
    lines = [f"# experts v{version}: layer gu_type d_type offset {field} up_type "
             f"(n_expert {spec['experts']}, total {sum(sizes)})",
             f"# format {marker} table_sha256 {H.TABLE_SHA256}"]
    offset = 0
    for layer in range(spec["layers"]):
        start = layer * spec["experts"]
        layer_sizes = sizes[start:start + spec["experts"]]
        lines.append(f"{layer} 224 224 {offset} {max(layer_sizes)} 224")
        if mixed:
            for eid in range(spec["experts"]):
                m = experts[start + eid]["matrices"]
                g, u, d = (224 if m[r]["codec"] == "h64" else 225 for r in ROLES)
                lines.append(f"e {layer} {eid} {g} {d} {u} {sizes[start + eid]}")
        offset += sum(layer_sizes)
    return ("\n".join(lines) + "\n").encode()


def expert_chunks(source: Path, manifest: dict):
    for expert in manifest["experts"]:
        for role in ROLES:
            matrix = expert["matrices"][role]
            path = matrix_path(source, matrix)
            raw = path.read_bytes()
            if len(raw) != matrix["bytes"] or hashlib.sha256(raw).hexdigest() != matrix["sha256"]:
                raise ValueError(f"{path}: matrix size or SHA-256 mismatch")
            h64 = matrix["codec"] == "h64"
            stride, ceiling = (18, 0x68d5) if h64 else (34, 0x6fff)
            scales = np.frombuffer(raw, dtype="<u2")[::stride // 2]
            if ((scales == 0) | (scales > ceiling)).any():
                raise ValueError(f"{path}: invalid or unsafe FP16 scale")
            yield raw if h64 else HEADERS[role] + raw


def publication_receipt(source: Path, manifest: dict) -> dict:
    """Use the installed producer's verifier, then enforce this reader's Qwen4 pins."""
    try:
        from pumita.adapters import qwen4
        from pumita.adapters.qwen4 import _shards
        from pumita.core import ModelSpec
        from pumita.pipeline import verify_export
        from pumita.storage import fingerprint, read
    except ImportError as exc:
        raise ValueError("publication requires the matching Pumita package") from exc
    try:
        if ModelSpec(**manifest["spec"]) != qwen4.SPEC or manifest.get("router_sha256") != _shards.ROUTER_SHA256:
            raise ValueError("publication requires the pinned Qwen4 geometry and router")
        run = read(source / "run.json")
        if fingerprint(run) != manifest["fingerprint"] or verify_export(source, publishable=True) != manifest:
            raise ValueError("publication receipts disagree with the manifest")
        stats = run["calibration"]
        checkpoint = fingerprint(stats["provenance"]["checkpoint"])
        if checkpoint != _shards.CHECKPOINT_SHA256 or not stats["identity"].startswith("qwen4-bf16:"):
            raise ValueError("publication requires the pinned Qwen4 BF16 checkpoint and captures")
        enc = run["encoder_provenance"]
        codecs = {m["codec"] for e in manifest["experts"] for m in e["matrices"].values()}
        libraries = {"h64": "trellis_tiled.dll", "q4": "qwen_mixed_probe.dll"}
        if set(enc["artifacts"]) != {"hip-runtime", *(libraries[c] for c in codecs)}:
            raise ValueError("publication encoder artifacts disagree with the selected codecs")
        return dict(checkpoint_sha256=checkpoint, capture_identity=stats["identity"],
                    encoder_provenance=enc, block_format=run["block_format"], run_sha256=manifest["fingerprint"])
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError(f"invalid or incompatible Pumita publication receipt: {exc}") from exc


def build_pack(base: Path, source: Path, out: Path, table: Path, *, publishable=False) -> None:
    if out.exists():
        raise FileExistsError(out)
    if table.stat().st_size != 4096 * 4 or M._sha256(table) != H.TABLE_SHA256:
        raise ValueError("expected pinned 4096-level FP32LE H64 table")
    manifest_hash = M._sha256(source / "manifest.json")
    manifest = read_manifest(source)
    usage = manifest.get("usage", "experimental")
    if publishable and usage != "publishable":
        raise ValueError("publication requires a publishable manifest")
    if not publishable and usage != "experimental":
        raise ValueError("expected an experimental source or explicit --publishable")
    with base.open("rb") as stream:
        base_header_sha256 = hashlib.sha256(stream.read(H.HEADER_BYTES)).hexdigest()
    if publishable and base_header_sha256 != BASE_HEADER_SHA256:
        raise ValueError("publication requires the pinned STQ3 base header")
    provenance = publication_receipt(source, manifest) if publishable else {}
    mf, meta = check_base(base, manifest["spec"])
    if "router_sha256" in manifest:
        check_router(base, mf, manifest["spec"], manifest["router_sha256"])
    meta.pop("stq", None)
    meta["name"] = meta["gguf_kv"]["general.name"] = "Pumita MoE"
    meta.setdefault("checkpoint", {})["experts"] = {
        "format": FORMAT, "table_sha256": H.TABLE_SHA256,
        "base_header_sha256": base_header_sha256,
        "manifest_sha256": manifest_hash, "spec": manifest["spec"], "usage": usage, **provenance,
    }
    if "router_sha256" in manifest:
        meta["checkpoint"]["experts"]["router_sha256"] = manifest["router_sha256"]
    partial, writer = H.S.stage_pack(out)
    try:
        writer.add_bytes("experts.layout", layout_text(manifest))
        writer.add_chunks("experts", expert_chunks(source, manifest))
        for name, (offset, size, digest) in mf.sections.items():
            if name in ("meta", "experts.layout", "experts"):
                continue
            writer.add_file(name, str(base), offset, size)
            if writer.entries[-1][3] != digest:
                raise ValueError(f"{base}: {name} SHA-256 mismatch")
        if manifest_hash != M._sha256(source / "manifest.json"):
            raise ValueError("manifest changed during export")
        writer.add_bytes("meta", json.dumps(meta, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode())
        writer.close()
    except BaseException:
        writer.f.close()
        partial.unlink(missing_ok=True)
        raise
    H.S.publish_pack(partial, out, force=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publishable", action="store_true", help="Require a verified Qwen4 publication receipt")
    for name in ("base", "source", "out", "table"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        build_pack(args.base, args.source, args.out, args.table, publishable=args.publishable)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(args.out)


if __name__ == "__main__":
    main()
