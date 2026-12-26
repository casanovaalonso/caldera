"""CPU-only orchestration tests; no model, device or full conversion required."""
from __future__ import annotations

from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import mistral5_nano as N
from model_file import ModelFile, TENSOR_ALIGN


def params():
    return dict(dim=3072, vocab_size=262144, hidden_dim=12288, n_heads=16, head_dim=256,
                norm_eps=1e-5, max_position_embeddings=1048576, squared_relu_tanh_clamp_scale=16.,
                hybrid_layer_pattern="M*E-", mtp=dict(n_layers=1, depth=3),
                moe=dict(num_experts=512, num_experts_per_tok=10, expert_latent_dim=768,
                         expert_hidden_dim=4096, routed_scale=3.16),
                dsa=dict(n_heads=4, head_dim=128, topk=2048, norm_eps=1e-6),
                gdp=dict(n_v_heads=24, num_householder=3, conv_kernel_size=4,
                         qk_head_dim=128, v_head_dim=64),
                residual=dict(wide_residual=dict(num_residuals=3, retention=dict(max_forget=.1))))


class PlanTests(unittest.TestCase):
    def test_physical_pattern_preserves_consumed_moe_sublayer_ids(self):
        self.assertEqual(N.blocks("M*E-"), [(0, "M", False), (1, "*", True), (3, "-", False)])
        for bad in ("E", "MEEX", "-E"):
            with self.assertRaises(ValueError):
                N.blocks(bad)

    def test_reader_names_shapes_and_projection_order(self):
        plan = N.dense_plan(params())
        by = {t.name: t for t in plan}
        self.assertEqual(len(plan), len(by))
        self.assertEqual([k.rsplit(".", 2)[1] for k, _ in by["blk.0.gdp_in"].parts],
                         ["wq", "wk", "wv", "wo_gate"])
        self.assertEqual([k.rsplit(".", 2)[1] for k, _ in by["blk.0.gdp_ab"].parts], ["w_decay", "w_beta"])
        self.assertEqual(by["blk.0.gdp_in"].shape, (18432, 3072))
        self.assertEqual(by["blk.0.gdp_conv"].shape, (16896, 4))
        self.assertEqual(by["blk.0.gdp_ab"].shape, (96, 3072))
        self.assertEqual(by["blk.1.attn_qkv"].shape, (4608, 3072))
        self.assertEqual(by["blk.1.idx_kw"].shape, (144, 3072))
        self.assertEqual(by["blk.1.idx_kw"].padding, 12)
        self.assertEqual(by["blk.1.shexp_up"].shape, (4096, 3072))
        self.assertEqual(by["blk.1.moe_lat_down"].type_id, N.BF16)
        self.assertEqual(by["blk.1.moe_router"].type_id, N.BF16)
        self.assertEqual(by["blk.3.ffn_up"].shape, (12288, 3072))
        self.assertEqual(by["mtp.eh_proj"].parts, (("mtp_linear.weight", (3072, 6144)),))
        self.assertEqual(by["mtp.moe_router"].parts[0][0], "mtp_layers.0.gate.weight")
        self.assertEqual(by["blk.0.attn_retain"].parts[0][0],
                         "layers.0.attention_connection.writer.discount.retention_logit")
        self.assertFalse(any("vision" in t.name for t in plan))

    def test_metadata_has_all_required_reader_fields_and_no_vision(self):
        kv = N.geometry(params())
        self.assertEqual(kv["mistral5.block_count"], len(params()["hybrid_layer_pattern"]))
        self.assertEqual(kv["mistral5.expert_shared_count"], 1)
        self.assertEqual(kv["general.architecture"], "mistral5")
        self.assertEqual(kv["mistral5.expert_latent_length"], 768)
        self.assertEqual(kv["mistral5.nextn_predict_layers"], 1)
        self.assertEqual(kv["mistral5.gdp.householder_count"], 3)
        self.assertEqual(kv["mistral5.residual.stream_count"], 3)
        self.assertFalse(any("vision" in key for key in kv))

    def test_layer_offsets_and_mtp_original_format(self):
        spec = SimpleNamespace(layers=2, experts=3, width=64, mid=128)
        rows = [list(map(int, x.split())) for x in N.layout_text(spec).decode().splitlines() if not x.startswith("#")]
        h64, mx4 = 2 * 64 * 128 // 64 * 18, 2 * 64 * 128 // 32 * 17
        self.assertEqual(rows, [[0, 224, 224, 0, h64], [1, 224, 224, 3 * h64, h64],
                                [2, 39, 39, 6 * h64, mx4]])

    def test_row_stream_preserves_sidecars_and_bf16_padding(self):
        a = np.arange(16 * 128, dtype="f").reshape(16, 128) / 128
        scales = np.full((16, 4), 2.**-5, "f")
        source = SimpleNamespace(tensors={"x.qscale_weight": {}},
                                 array=lambda key, start=0, stop=None: (scales if "qscale" in key else a)[start:stop])
        tensor = N.Tensor("x", N.MXFP8, (("x.weight", a.shape),))
        expected = N.encode_mxfp8(a, scales)
        with patch.object(N, "encode_mxfp8", wraps=N.encode_mxfp8) as encode:
            actual = b"".join(N.tensor_chunks(source, tensor, rows=8))
            self.assertEqual(actual, expected)
            self.assertEqual(encode.call_count, 2)
            np.testing.assert_array_equal(encode.call_args.args[1], scales[8:])
        bf = N.Tensor("x", N.BF16, (("x.weight", a.shape),), padding=12)
        raw = b"".join(N.tensor_chunks(source, bf, rows=8))
        expected = (a.view("<u4") >> 16).astype("<u2").tobytes() + bytes(12 * 128 * 2)
        self.assertEqual(raw, expected)
        self.assertEqual(len(raw), bf.size)

    def test_preflight_validates_dense_sidecars_and_original_mtp(self):
        spec = SimpleNamespace(experts=1, mid=64, width=64)
        source = N.Source.__new__(N.Source)
        source.tensors = {"x.weight": dict(shape=[16, 128], dtype="BF16"),
                          "x.qscale_weight": dict(shape=[16, 4], dtype="F32")}
        for role in ("w1", "w2"):
            prefix = "mtp_layers.0.experts.0." + role
            source.tensors[prefix + ".weight"] = dict(shape=[64, 32], dtype="U8")
            source.tensors[prefix + ".weight_scale"] = dict(shape=[64, 2], dtype="U8")
        plan = [N.Tensor("x", N.MXFP8, (("x.weight", (16, 128)),))]
        with patch.object(N, "SPEC", spec):
            source.validate(plan)
            source.tensors["x.qscale_weight"]["shape"] = [16, 3]
            with self.assertRaisesRegex(ValueError, "MXFP8 sidecar"):
                source.validate(plan)
            source.tensors["x.qscale_weight"]["shape"] = [16, 4]
            source.tensors["mtp_layers.0.experts.0.w2.weight"]["dtype"] = "BF16"
            with self.assertRaisesRegex(ValueError, "MTP source geometry or type"):
                source.validate(plan)


class MiniPackTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.checkpoint = self.root / "checkpoint"
        self.checkpoint.mkdir()
        (self.checkpoint / "tekken.json").write_bytes(b"synthetic tokenizer")
        self.experts = self.root / "experts"
        self.experts.mkdir()
        self.spec = SimpleNamespace(layers=1, experts=2, width=64, mid=64, top_k=1)
        self.manifest = dict(format="pumita-moe-v1", fingerprint="run", table_sha256=N.TABLE_SHA256,
                             spec=dict(layers=1, experts=2, width=64, mid=64, top_k=1, roles=["up", "down"]), experts=[])
        for eid in range(2):
            record = dict(layer=0, expert=eid, matrices={})
            for role in N.ROLES:
                raw = np.zeros((64, 18), "u1")
                raw[:, 1] = 60
                raw[:, 2:] = eid + (role == "down")
                path = Path(f"layers/0/{eid}/{role}.bin")
                (self.experts / path).parent.mkdir(parents=True, exist_ok=True)
                (self.experts / path).write_bytes(raw.tobytes())
                record["matrices"][role] = dict(path=path.as_posix(), bytes=raw.nbytes, codec="h64",
                                                sha256=sha256(raw).hexdigest())
            self.manifest["experts"].append(record)
        self.run = dict(calibration=dict(identity="original-source-and-captures"))
        (self.experts / "manifest.json").write_bytes(N.canonical(self.manifest))
        (self.experts / "run.json").write_bytes(N.canonical(self.run))
        self.table = self.root / "levels.f32le"
        self.table.write_bytes(bytes(16384))
        self.plan = [N.Tensor("token_embd", N.BF16, (("embedding", (16, 128)),)),
                     N.Tensor("output", N.MXFP8, (("head", (16, 128)),))]
        self.adapter = SimpleNamespace(identity="original-source-and-captures", source_identity="original-source",
                                       _unchanged=lambda: None)

        def array(key, start=0, stop=None):
            if key.endswith("weight_scale"):
                return np.full((64, 2), 127, "u1")[start:stop]
            if key.startswith("mtp_layers.0.experts."):
                return np.full((64, 32), 0x21, "u1")[start:stop]
            return np.full((16, 128), .125, "f")[start:stop]

        self.source = SimpleNamespace(params=params(), tensors={}, adapter=self.adapter, validate=lambda plan: None,
                                      array=array)

    def mocks(self):
        stack = ExitStack()
        stack.enter_context(patch.object(N, "SPEC", self.spec))
        stack.enter_context(patch.object(N, "TABLE_SHA256", sha256(self.table.read_bytes()).hexdigest()))
        stack.enter_context(patch.object(N, "Source", return_value=self.source))
        stack.enter_context(patch.object(N, "dense_plan", return_value=self.plan))
        stack.enter_context(patch.object(N, "read_experts", return_value=(self.manifest, self.run)))
        tok = SimpleNamespace(tokenizer_sections=lambda _: {"tokenizer/tokenizer.json": b"{}"},
                              tokenizer_metadata=lambda _: {"tokenizer.ggml.bos_token_id": 1})
        stack.enter_context(patch.dict(sys.modules, {"mistral5_tokenizer": tok}))
        return stack

    def test_small_pack_sections_hashes_dense_alignment_and_mtp(self):
        out = self.root / "nano.basalt"
        with self.mocks():
            N.build_pack(self.checkpoint, self.experts, self.root / "captures", out, self.table)
        packed = ModelFile(str(out))
        for name in packed.sections:
            self.assertTrue(packed.verify(name), name)
        meta = json.loads(packed.read("meta"))
        self.assertEqual(meta["arch"], "mistral5")
        self.assertFalse(meta["pumita"]["vision"])
        self.assertEqual(meta["gguf_kv"]["tokenizer.ggml.bos_token_id"], 1)
        self.assertEqual(meta["tensors"]["output"]["shape"], [128, 16])
        self.assertEqual(meta["tensors"]["output"]["offset"] % TENSOR_ALIGN, 0)
        raw = packed.read("experts")
        expected = b"".join((self.experts / r["matrices"][role]["path"]).read_bytes()
                             for r in self.manifest["experts"] for role in N.ROLES)
        mtp = N.repack_mxfp4(np.full((64, 32), 0x21, "u1"), np.full((64, 2), 127, "u1"))
        self.assertEqual(raw, expected + mtp * 4)
        self.assertEqual(packed.read("tokenizer/tokenizer.json"), b"{}")

    def test_changed_source_identity_is_rejected_before_output(self):
        self.adapter.identity = "different source"
        out = self.root / "nano.basalt"
        with self.mocks(), self.assertRaisesRegex(ValueError, "do not match"):
            N.build_pack(self.checkpoint, self.experts, self.root / "captures", out, self.table)
        self.assertFalse(out.exists())
        self.assertFalse(list(self.root.glob("*.partial")))

    def test_tampered_h64_removes_only_own_partial(self):
        out = self.root / "nano.basalt"
        entry = self.manifest["experts"][0]["matrices"]["up"]
        (self.experts / entry["path"]).write_bytes(b"bad")
        sentinel = self.root / ".other.partial"
        sentinel.write_bytes(b"preserve")
        with self.mocks(), self.assertRaisesRegex(ValueError, "hash mismatch"):
            N.build_pack(self.checkpoint, self.experts, self.root / "captures", out, self.table)
        self.assertFalse(out.exists())
        self.assertEqual(list(self.root.glob("*.partial")), [sentinel])

    def test_h64_scale_ceiling_is_checked(self):
        entry = self.manifest["experts"][0]["matrices"]["up"]
        bad = np.zeros((64, 18), "u1")
        (self.experts / entry["path"]).write_bytes(bad.tobytes())
        entry["sha256"] = sha256(bad).hexdigest()
        with self.assertRaisesRegex(ValueError, "Unsafe H64"):
            list(N.expert_chunks(self.experts, self.manifest, self.source, self.spec))

    def test_mtp_shape_is_checked(self):
        self.source.array = lambda key: np.zeros((1, 1), "u1")
        with self.assertRaisesRegex(ValueError, "MTP expert does not match"):
            list(N.expert_chunks(self.experts, self.manifest, self.source, self.spec))

    def test_manifest_binds_run_and_requires_router_order_and_up_down(self):
        self.manifest["fingerprint"] = N.fingerprint(self.run)

        def save():
            (self.experts / "manifest.json").write_bytes(N.canonical(self.manifest))

        with patch.object(N, "SPEC", self.spec):
            save()
            self.assertEqual(N.read_experts(self.experts)[0], self.manifest)
            self.manifest["experts"][0]["expert"] = True
            save()
            with self.assertRaisesRegex(ValueError, "router order"):
                N.read_experts(self.experts)
            self.manifest["experts"][0]["expert"] = 0
            self.manifest["experts"][0]["matrices"]["gate"] = {}
            save()
            with self.assertRaisesRegex(ValueError, "up and down only"):
                N.read_experts(self.experts)
            del self.manifest["experts"][0]["matrices"]["gate"]
            self.manifest["fingerprint"] = "different"
            save()
            with self.assertRaisesRegex(ValueError, "pinned Nano H64"):
                N.read_experts(self.experts)

    def test_manifest_rejects_traversal(self):
        self.manifest["fingerprint"] = N.fingerprint(self.run)
        self.manifest["experts"][0]["matrices"]["up"]["path"] = "../escape.bin"
        (self.experts / "manifest.json").write_bytes(N.canonical(self.manifest))
        with patch.object(N, "SPEC", self.spec), self.assertRaisesRegex(ValueError, "relative POSIX"):
            N.read_experts(self.experts)


if __name__ == "__main__":
    unittest.main()
