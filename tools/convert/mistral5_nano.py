#!/usr/bin/env python3
"""Build a text-only Mistral5 Nano pack from native source and Pumita H64 experts.

Dense tensors follow the Mistral5 reader's names and row order. Source MXFP8
sidecars are retained; unscaled dense matrices are newly rounded to MXFP8.
The original MTP experts are losslessly repacked as MXFP4. No device is used.
Requires the installed Pumita package, NumPy and the pinned local checkpoint.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

import numpy as np

import model_sections as S
from model_file import Stream, TENSOR_ALIGN
from pumita.adapters.mistral5_nano import Mistral5NanoAdapter, SPEC
from pumita.adapters.mistral5_nano import _release as release
from pumita.pipeline import verify_export
from pumita.storage import canonical, digest, fingerprint, read

from mistral5_formats import encode_mxfp8, repack_mxfp4
from pumita_moe import matrix_path

TABLE_SHA256 = "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f"
H64, MXFP4, MXFP8, BF16, F32 = 224, 39, 46, 30, 0
ROLES = ("up", "down")


def blocks(pattern):
    """The physical sublayer IDs used by pack.cpp, including consumed E slots."""
    result, i = [], 0
    while i < len(pattern):
        kind = pattern[i]
        if kind not in "M*-":
            raise ValueError(f"Invalid Mistral5 layer pattern at {i}")
        moe = kind != "-" and pattern[i + 1:i + 2] == "E"
        result.append((i, kind, moe))
        i += 2 if moe else 1
    return result


@dataclass(frozen=True)
class Tensor:
    name: str
    type_id: int
    parts: tuple[tuple[str, tuple[int, ...]], ...]
    padding: int = 0

    @property
    def shape(self):
        shape = self.parts[0][1]
        return (sum(s[0] for _, s in self.parts) + self.padding, *shape[1:])

    @property
    def size(self):
        rows, *tail = self.shape
        cols = int(np.prod(tail)) if tail else 1
        if self.type_id == MXFP8:
            return rows * (cols // 128) * 132
        return rows * cols * (2 if self.type_id == BF16 else 4)


def dense_plan(params):
    """Declare all source names/shapes before reading any tensor payload."""
    E, V, F = params["dim"], params["vocab_size"], params["hidden_dim"]
    moe, gdp, dsa = params["moe"], params["gdp"], params["dsa"]
    N, LT, FF = moe["num_experts"], moe["expert_latent_dim"], moe["expert_hidden_dim"]
    H, K, Q, D = gdp["n_v_heads"], gdp["num_householder"], params["n_heads"], params["head_dim"]
    out = []

    def add(name, typ, *parts, padding=0):
        out.append(Tensor(name, typ, tuple(parts), padding))

    def one(name, typ, source, shape):
        add(name, typ, (source, shape))

    def ports(dest, src, branch, target=None):
        target = branch if target is None else target
        for suffix, key in (("read", "reader.read_logit"), ("write", "writer.write_logit"),
                            ("retain", "writer.discount.retention_logit")):
            one(dest + target + "_" + suffix, F32, src + branch + "_connection." + key, (3,))

    def sdsa(dest, src):
        a = src + "attention."
        add(dest + "attn_qkv", MXFP8, (a + "wq.weight", (Q * D, E)),
            (a + "wk.weight", (D, E)), (a + "wv.weight", (D, E)))
        one(dest + "attn_out", MXFP8, a + "wo.weight", (E, Q * D))
        I, ID = dsa["n_heads"], dsa["head_dim"]
        one(dest + "idx_q", MXFP8, a + "indexer.wq_b.weight", (I * ID, E))
        add(dest + "idx_kw", BF16, (a + "indexer.wk.weight", (ID, E)),
            (a + "indexer.weights_proj.weight", (I, E)), padding=(-(ID + I)) % 16)
        for target, key, width in (("idx_q_norm", "q_input_norm.weight", E),
                                   ("idx_q_norm_b", "q_input_norm.bias", E),
                                   ("idx_k_norm", "k_norm.weight", ID),
                                   ("idx_k_norm_b", "k_norm.bias", ID)):
            one(dest + target, F32, a + "indexer." + key, (width,))

    def routed(dest, src):
        for target, key, shape, typ in (
            ("moe_norm", "shortcut_moe_pre_norm.weight", (E,), F32),
            ("moe_router_bias", "router_biases", (N,), F32),
            ("moe_lat_norm", "routed_expert_norm.weight", (LT,), F32),
            ("moe_router", "gate.weight", (N, E), BF16),
            ("moe_lat_down", "routed_expert_down_proj.weight", (LT, E), BF16),
            ("moe_lat_up", "routed_expert_up_proj.weight", (E, LT), BF16),
            ("shexp_up", "shared_experts.w1.weight", (FF, E), MXFP8),
            ("shexp_down", "shared_experts.w2.weight", (E, FF), MXFP8),
        ):
            one(dest + target, typ, src + key, shape)

    one("token_embd", BF16, "tok_embeddings.weight", (V, E))
    one("output", MXFP8, "output.weight", (V, E))
    one("output_norm", F32, "norm.weight", (E,))
    one("readout", F32, "wide_residual_readout.read_logit", (3,))
    for physical, kind, has_moe in blocks(params["hybrid_layer_pattern"]):
        src, dest = f"layers.{physical}.", f"blk.{physical}."
        if kind == "-":
            one(dest + "ffn_norm", F32, src + "ffn_norm.weight", (E,))
            ports(dest, src, "ffn")
            one(dest + "ffn_up", MXFP8, src + "ffn.ffn.w1.weight", (F, E))
            one(dest + "ffn_down", MXFP8, src + "ffn.ffn.w2.weight", (E, F))
            continue
        one(dest + "attn_norm", F32, src + "attention_norm.weight", (E,))
        ports(dest, src, "attention", "attn")
        if kind == "*":
            sdsa(dest, src)
        else:
            a = src + "attention."
            qc, kc, vc, oc = H * 128, H * K * 128, H * K * 64, H * 64
            add(dest + "gdp_in", MXFP8, (a + "wq.weight", (qc, E)), (a + "wk.weight", (kc, E)),
                (a + "wv.weight", (vc, E)), (a + "wo_gate.weight", (oc, E)))
            one(dest + "gdp_out", MXFP8, a + "wo.weight", (E, oc))
            add(dest + "gdp_ab", BF16, (a + "w_decay.weight", (H, E)), (a + "w_beta.weight", (H * K, E)))
            add(dest + "gdp_conv", F32, (a + "q_conv1d.weight", (qc, gdp["conv_kernel_size"])),
                (a + "k_conv1d.weight", (kc, gdp["conv_kernel_size"])),
                (a + "v_conv1d.weight", (vc, gdp["conv_kernel_size"])))
            for target, key, width in (("gdp_a_log", "decay.A_log", H),
                                       ("gdp_dt_bias", "decay.dt_bias", H), ("gdp_norm", "o_norm.weight", oc)):
                one(dest + target, F32, a + key, (width,))
        if has_moe:
            one(dest + "ffn_norm", F32, src + "ffn_norm.weight", (E,))
            ports(dest, src, "ffn")
            one(dest + "moe_read", F32, src + "shortcut_moe_reader.read_logit", (3,))
            routed(dest, src)
    src, dest = "mtp_layers.0.", "mtp."
    for target, key in (("enorm", "mtp_norm_e.weight"), ("hnorm", "mtp_norm_h.weight"), ("norm", "mtp_norm.weight")):
        one(dest + target, F32, key, (E,))
    for branch in ("attention", "ffn"):
        one(dest + ("attn" if branch == "attention" else branch) + "_norm", F32,
            src + branch + "_norm.weight", (E,))
    one(dest + "eh_proj", MXFP8, "mtp_linear.weight", (E, 2 * E))
    sdsa(dest, src)
    routed(dest, src)
    return out


class Source:
    def __init__(self, path, captures=None):
        self.path = Path(path)
        self.adapter = Mistral5NanoAdapter(self.path, captures)
        self.tensors = self.adapter._tensors
        self.params = read(self.path / release.PARAMS)

    def validate(self, plan):
        for tensor in plan:
            if tensor.type_id == MXFP8 and (tensor.shape[0] % 16 or tensor.shape[1] % 128):
                raise ValueError(f"Unsupported MXFP8 geometry: {tensor.name}")
            for key, shape in tensor.parts:
                desc = self.tensors.get(key)
                if not desc or tuple(desc["shape"]) != shape or desc["dtype"] not in ("BF16", "F32"):
                    raise ValueError(f"Wrong or missing source tensor: {key} {shape}")
                if tensor.type_id == BF16 and desc["dtype"] != "BF16":
                    raise ValueError(f"BF16 transport requires original BF16: {key}")
                scale = self.tensors.get(key.removesuffix(".weight") + ".qscale_weight")
                if tensor.type_id == MXFP8 and scale and (scale["dtype"] != "F32" or
                                                         tuple(scale["shape"]) != (shape[0], shape[1] // 32)):
                    raise ValueError(f"Wrong source MXFP8 sidecar: {key}")
        for expert in range(SPEC.experts):
            for role, shape in (("w1", (SPEC.mid, SPEC.width)), ("w2", (SPEC.width, SPEC.mid))):
                key = f"mtp_layers.0.experts.{expert}.{role}"
                for suffix, divisor in (("weight", 2), ("weight_scale", 32)):
                    desc = self.tensors.get(key + "." + suffix)
                    if not desc or desc["dtype"] != "U8" or tuple(desc["shape"]) != (shape[0], shape[1] // divisor):
                        raise ValueError(f"MTP source geometry or type mismatch: {key}.{suffix}")

    def array(self, key, start=0, stop=None):
        self.adapter._unchanged()
        d = self.tensors[key]
        dt = {"BF16": "<u2", "F32": "<f4", "U8": "u1"}[d["dtype"]]
        a = np.memmap(self.path / d["file"], mode="r", offset=d["offset"], shape=tuple(d["shape"]), dtype=dt)
        a = a[start:stop]
        if d["dtype"] == "BF16":
            a = (a.astype("<u4") << 16).view("<f4")
        return np.asarray(a)


def tensor_chunks(source, tensor, rows=64):
    for key, shape in tensor.parts:
        sidecar = key.removesuffix(".weight") + ".qscale_weight"
        for start in range(0, shape[0], rows):
            stop = min(start + rows, shape[0])
            values = source.array(key, start, stop)
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite source tensor: {key}")
            if tensor.type_id == MXFP8:
                scales = source.array(sidecar, start, stop) if sidecar in source.tensors else None
                yield encode_mxfp8(values.astype("f", copy=False), scales)
            elif tensor.type_id == BF16:
                yield (values.astype("<f4", copy=False).view("<u4") >> 16).astype("<u2").tobytes()
            else:
                yield values.astype("<f4", copy=False).tobytes()
    if tensor.padding:
        yield bytes(tensor.padding * tensor.shape[1] * (2 if tensor.type_id == BF16 else 4))


def geometry(params):
    p, m, d, g = params, params["moe"], params["dsa"], params["gdp"]
    kv = dict(block_count=len(p["hybrid_layer_pattern"]), expert_shared_count=m.get("num_shared_experts", 1),
              layer_pattern=p["hybrid_layer_pattern"], embedding_length=p["dim"],
              feed_forward_length=p["hidden_dim"], vocab_size=p["vocab_size"],
              context_length=p["max_position_embeddings"], expert_count=m["num_experts"],
              expert_used_count=m["num_experts_per_tok"], expert_feed_forward_length=m["expert_hidden_dim"],
              expert_latent_length=m["expert_latent_dim"], expert_weights_scale=m["routed_scale"],
              activation_clamp=p["squared_relu_tanh_clamp_scale"], nextn_predict_layers=p["mtp"]["n_layers"],
              nextn_depth=p["mtp"]["depth"])
    kv.update({"attention.layer_norm_rms_epsilon": p["norm_eps"], "attention.head_count": p["n_heads"],
               "attention.key_length": p["head_dim"], "attention.indexer.head_count": d["n_heads"],
               "attention.indexer.key_length": d["head_dim"], "attention.indexer.top_k": d["topk"],
               "attention.indexer.layer_norm_epsilon": d["norm_eps"], "gdp.head_count": g["n_v_heads"],
               "gdp.householder_count": g["num_householder"], "gdp.conv_kernel": g["conv_kernel_size"],
               "gdp.key_length": g["qk_head_dim"], "gdp.value_length": g["v_head_dim"],
               "residual.stream_count": p["residual"]["wide_residual"]["num_residuals"],
               "residual.max_forget": p["residual"]["wide_residual"]["retention"]["max_forget"]})
    return {"mistral5." + k: v for k, v in kv.items()} | {"general.architecture": "mistral5"}


def read_experts(folder, *, complete=False):
    data = verify_export(folder) if complete else read(folder / "manifest.json")
    run = read(folder / "run.json")
    expected = dict(layers=SPEC.layers, experts=SPEC.experts, width=SPEC.width, mid=SPEC.mid,
                    top_k=SPEC.top_k, roles=list(ROLES))
    if (data.get("format") != "pumita-moe-v1" or data.get("spec") != expected or
            data.get("table_sha256") != TABLE_SHA256 or fingerprint(run) != data.get("fingerprint")):
        raise ValueError("Expected the complete pinned Nano H64 Pumita run")
    records = data.get("experts")
    if not isinstance(records, list) or len(records) != SPEC.layers * SPEC.experts:
        raise ValueError("Incomplete Nano expert manifest")
    for i, record in enumerate(records):
        if (not isinstance(record, dict) or type(record.get("layer")) is not int or
                type(record.get("expert")) is not int or
                (record["layer"], record["expert"]) != divmod(i, SPEC.experts)):
            raise ValueError("Experts must remain in original layer-major router order")
        if set(record.get("matrices", {})) != set(ROLES):
            raise ValueError("Gateless Nano experts contain up and down only")
        for role in ROLES:
            entry = record["matrices"][role]
            if (entry.get("codec") != "h64" or entry.get("bytes") != SPEC.width * SPEC.mid // 64 * 18
                    or not isinstance(entry.get("sha256"), str) or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])):
                raise ValueError("Expected raw circular H64 matrices with valid hashes")
            if matrix_path(folder, entry).stat().st_size != entry["bytes"]:
                raise ValueError("Missing or incomplete raw H64 matrix")
    return data, run


def layout_text(spec=None):
    spec = SPEC if spec is None else spec
    h64 = 2 * spec.width * spec.mid // 64 * 18
    mx4 = 2 * spec.width * spec.mid // 32 * 17
    lines = [f"# Mistral5 Nano: layer up_type down_type offset blob_bytes (n_expert {spec.experts})",
             f"# circular H64 table_sha256 {TABLE_SHA256}; last layer original MTP MXFP4"]
    offset = 0
    for layer in range(spec.layers + 1):
        typ, size = (H64, h64) if layer < spec.layers else (MXFP4, mx4)
        lines.append(f"{layer} {typ} {typ} {offset} {size}")
        offset += size * spec.experts
    return ("\n".join(lines) + "\n").encode()


def expert_chunks(folder, manifest, source, spec=None):
    spec = SPEC if spec is None else spec
    for record in manifest["experts"]:
        for role in ROLES:
            entry = record["matrices"][role]
            path = matrix_path(folder, entry)
            raw = path.read_bytes()
            if len(raw) != entry["bytes"] or sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError(f"H64 matrix size or hash mismatch: {path}")
            scales = np.frombuffer(raw, "<u2")[::9]
            if ((scales == 0) | (scales > 0x68d5)).any():
                raise ValueError(f"Unsafe H64 FP16 scale: {path}")
            yield raw
    for expert in range(spec.experts):
        for role, shape in (("w1", (spec.mid, spec.width)), ("w2", (spec.width, spec.mid))):
            key = f"mtp_layers.0.experts.{expert}.{role}"
            w, s = source.array(key + ".weight"), source.array(key + ".weight_scale")
            if w.shape != (shape[0], shape[1] // 2) or s.shape != (shape[0], shape[1] // 32):
                raise ValueError(f"MTP expert does not match Nano geometry: {key}")
            yield repack_mxfp4(w, s)


def build_pack(checkpoint, experts, captures, out, table):
    if out.exists():
        raise FileExistsError(out)
    if table.stat().st_size != 16384 or digest(table) != TABLE_SHA256:
        raise ValueError("Expected the pinned circular H64 FP32LE codebook")
    source = Source(checkpoint, captures)
    plan = dense_plan(source.params)
    source.validate(plan)
    manifest, run = read_experts(experts, complete=True)
    if source.adapter.identity != run["calibration"]["identity"]:
        raise ValueError("Source checkpoint/captures do not match the Pumita encoding run")
    from mistral5_tokenizer import tokenizer_metadata, tokenizer_sections

    tokenizer = tokenizer_sections(checkpoint)
    tokenizer_kv = tokenizer_metadata(checkpoint)
    partial, writer = S.stage_pack(out)
    try:
        tensors = {}
        streams = [Stream(t.size, tensor_chunks(source, t)) for t in plan]
        offsets = writer.add_parts("gguf", streams, align=TENSOR_ALIGN)
        for t, offset in zip(plan, offsets, strict=True):
            tensors[t.name] = dict(type_id=t.type_id, shape=list(reversed(t.shape)), bytes=t.size, offset=offset)
        writer.add_bytes("experts.layout", layout_text())
        writer.add_chunks("experts", expert_chunks(experts, manifest, source))
        for name, data in tokenizer.items():
            writer.add_bytes(name, data)
        source.adapter._unchanged()
        meta = dict(arch="mistral5", name="Pumita Mistral5 Nano H64 text-only", gguf_kv=geometry(source.params) | tokenizer_kv,
                    tensors=tensors, checkpoint=dict(repository=release.REPOSITORY, revision=release.REVISION,
                    source_identity=source.adapter.source_identity, manifest_sha256=digest(experts / "manifest.json"),
                    run_sha256=digest(experts / "run.json"), fingerprint=manifest["fingerprint"],
                    tokenizer_sha256=digest(checkpoint / "tekken.json")),
                    pumita=dict(format="mistral5-nano-h64-v1", table_sha256=TABLE_SHA256,
                    expert_order="up|down", physical_layers=list(release.PHYSICAL_LAYER_IDS),
                    mtp="original MXFP4, lossless repack", vision=False,
                    dense_rounding="source sidecars where present; new MXFP8 rounding for unscaled matrices"))
        writer.add_bytes("meta", canonical(meta))
        writer.close()
    except BaseException:
        writer.f.close()
        partial.unlink(missing_ok=True)
        raise
    S.publish_pack(partial, out, force=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("checkpoint", "experts", "out", "table"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--captures", type=Path, help="Original teacher dataset; required when writing a pack")
    p.add_argument("--check-only", action="store_true", help="Validate headers/plan/manifest, without reading weights or writing")
    a = p.parse_args(argv)
    try:
        if a.check_only:
            source = Source(a.checkpoint)
            plan = dense_plan(source.params)
            source.validate(plan)
            read_experts(a.experts)
            if a.table.stat().st_size != 16384 or digest(a.table) != TABLE_SHA256:
                raise ValueError("Wrong H64 codebook")
            ex_bytes = SPEC.experts * (SPEC.layers * (2 * SPEC.width * SPEC.mid // 64 * 18)
                                      + 2 * SPEC.width * SPEC.mid // 32 * 17)
            print(canonical(dict(dense_tensors=len(plan), dense_bytes=sum(t.size for t in plan),
                                 expert_bytes=ex_bytes, payload_bytes=sum(t.size for t in plan) + ex_bytes,
                                 types=dict(Counter(t.type_id for t in plan)), vision=False,
                                 mtp_experts="original MXFP4", source_payload_hashed=False,
                                 encoded_payload_hashed=False)).decode())
        else:
            if not a.captures:
                p.error("--captures is required to bind the encoded experts to their original source")
            build_pack(a.checkpoint, a.experts, a.captures, a.out, a.table)
    except (OSError, ValueError, S.ConvertError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
