"""CPU-only synthetic tests for mixed-down assembly. No model or GPU required."""
import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trellis_h64_mixed as M  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402


class MixedPackTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base, self.out = self.root / "base.basalt", self.root / "mixed.basalt"
        patch = mock.patch.multiple(M, LAYERS=2, EXPERTS=4, H64_MATRIX_BYTES=6,
                                    Q4_MATRIX_BYTES=10, H64_BLOB_BYTES=18, MIXED_BLOB_BYTES=38, FULL_BLOB_BYTES=78)
        patch.start()
        self.addCleanup(patch.stop)
        self.manifest = {"format": M.FORMAT, "table_sha256": M.TABLE_SHA256, "premium": 2,
                         "layers": {}, "extra": "allowed"}
        self.q4 = {}
        for layer, ids in enumerate(([0, 3], [1, 2])):
            self.q4[layer] = {e: bytes([100 + layer * 4 + e]) * 10 for e in ids}
            raw = b"".join(self.q4[layer].values())
            (self.root / f"layer-{layer:02d}.bin").write_bytes(raw)
            self.manifest["layers"][str(layer)] = {
                "ids": ids, "sha256": hashlib.sha256(raw).hexdigest(), "extra": True}
        self.save_manifest()
        self.original = b"".join(bytes([1 + layer * 4 + e]) * 6 + bytes([20 + e]) * 6
                                  + bytes([40 + e]) * 6 for layer in range(2) for e in range(4))
        kv = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 2,
              "qwen4exp.expert_count": 4, "qwen4exp.embedding_length": 2048,
              "qwen4exp.expert_feed_forward_length": 512, "general.name": "uniform"}
        meta = {"name": "uniform", "gguf_kv": kv, "checkpoint": {"dense": "preserved"},
                "tensors": {"token_embd.weight": {}, "per_layer_token_embd.weight": {}}}
        layout = ("# experts v7: layer gu_type d_type offset blob_bytes up_type (n_expert 4, total 144)\n"
                  f"# format {M.H.FORMAT} table_sha256 {M.TABLE_SHA256}\n"
                  "0 224 224 0 18 224\n1 224 224 72 18 224\n")
        writer = ModelWriter(str(self.base), exclusive=True)
        writer.add_bytes("meta", json.dumps(meta).encode())
        writer.add_bytes("experts.layout", layout.encode())
        writer.add_bytes("experts", self.original)
        for section in ("dense", "dense.index", "gguf", "hc_fp8", "head_i8", "dense_i8",
                        "tokenizer/tokenizer.json", "tokenizer/token_type.json",
                        "tokenizer/vocab.json", "tokenizer/merges.txt", "mtp/experts"):
            writer.add_bytes(section, ("preserve " + section).encode())
        writer.close()
        pins = mock.patch.multiple(M, BASE_BYTES=self.base.stat().st_size, BASE_SHA256=M._sha256(self.base))
        pins.start()
        self.addCleanup(pins.stop)

    def save_manifest(self):
        (self.root / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_splice_and_preserved_sections(self):
        M.build_pack(self.base, self.root, self.out, premium=2)
        original, result = ModelFile(str(self.base)), ModelFile(str(self.out))
        self.assertEqual(set(original.names()), set(result.names()))
        self.assertTrue(all(result.verify(name) for name in result.names()))
        for name in original.names():
            if name not in ("meta", "experts.layout", "experts"):
                self.assertEqual(original.read(name), result.read(name))
        expected = bytearray()
        for layer in range(2):
            for expert in range(4):
                start = (layer * 4 + expert) * 18
                blob = self.original[start:start + 18]
                if expert in self.q4[layer]:
                    blob = blob[:12] + b"\x00\x00H64Q4D" + bytes(8) + self.q4[layer][expert]
                expected.extend(blob)
        self.assertEqual(result.read("experts"), expected)
        self.assertEqual(len(expected), 224)
        layout = result.read("experts.layout").decode()
        self.assertIn("1 224 224 112 38 224\n", layout)
        self.assertIn("e 0 0 224 225 224 38\n", layout)
        self.assertIn("e 1 0 224 224 224 18\n", layout)
        self.assertEqual(result.read("experts.layout"), M.layout_text(self.manifest))
        meta = json.loads(result.read("meta"))
        self.assertEqual(meta["name"], "Qwen4-H64-Mixed-Down")
        self.assertEqual(meta["gguf_kv"]["general.name"], meta["name"])
        self.assertEqual(meta["checkpoint"]["dense"], "preserved")
        self.assertEqual(meta["checkpoint"]["experts"]["experts_bytes"], len(expected))
        with self.assertRaises(FileExistsError):
            M.build_pack(self.base, self.root, self.out)

    def write_full_sources(self, count=1):
        self.manifest["full"] = count
        self.gu = {}
        for layer in range(2):
            ids = self.manifest["layers"][str(layer)]["ids"][-count:]
            self.gu[layer] = {e: bytes([150 + layer * 4 + e]) * 10
                                + bytes([180 + layer * 4 + e]) * 10 for e in ids}
            raw = b"".join(self.gu[layer].values())
            (self.root / f"gu-{layer:02d}.bin").write_bytes(raw)
            self.manifest["layers"][str(layer)].update(
                full_ids=ids, gu_sha256=hashlib.sha256(raw).hexdigest())
        self.save_manifest()

    def test_three_tier_splice(self):
        self.write_full_sources()
        M.build_pack(self.base, self.root, self.out)
        result, original = ModelFile(str(self.out)), ModelFile(str(self.base))
        expected = bytearray()
        for layer in range(2):
            for expert in range(4):
                start = (layer * 4 + expert) * 18
                blob = self.original[start:start + 18]
                if expert in self.gu[layer]:
                    gu = self.gu[layer][expert]
                    blob = (b"\x00\x00H64Q4G" + bytes(8) + gu[:10]
                            + b"\x00\x00H64Q4U" + bytes(8) + gu[10:]
                            + b"\x00\x00H64Q4D" + bytes(8) + self.q4[layer][expert])
                elif expert in self.q4[layer]:
                    blob = blob[:12] + M.Q4_HEADER + self.q4[layer][expert]
                expected.extend(blob)
        self.assertEqual(len(expected), 304)
        self.assertEqual(result.read("experts"), expected)
        self.assertTrue(all(result.verify(name) for name in result.names()))
        layout = result.read("experts.layout").decode()
        self.assertIn("1 224 224 152 78 224\n", layout)
        self.assertIn("e 0 3 225 225 225 78\n", layout)
        self.assertIn("e 0 0 224 225 224 38\n", layout)
        self.assertIn("e 0 1 224 224 224 18\n", layout)
        for name in original.names():
            if name not in ("meta", "experts.layout", "experts"):
                self.assertEqual(result.read(name), original.read(name))
        meta = json.loads(result.read("meta"))["checkpoint"]["experts"]
        self.assertEqual((meta["premium"], meta["full"], meta["down_only"], meta["h64"]), (2, 1, 1, 2))
        self.assertEqual(meta["experts_bytes"], len(expected))
        self.assertEqual(meta["layers"], self.manifest["layers"])

    def test_full_manifest_validation(self):
        self.write_full_sources()
        good = copy.deepcopy(self.manifest)
        for count in (-1, 3, True, 1.5, "1"):
            self.manifest = {**good, "full": count}
            self.save_manifest()
            with self.assertRaisesRegex(ValueError, "full must"):
                M.read_manifest(self.root)
        for ids in ([], [1], [True], [3, 0], [3, 3]):
            self.manifest = copy.deepcopy(good)
            self.manifest["layers"]["0"]["full_ids"] = ids
            self.save_manifest()
            with self.assertRaisesRegex(ValueError, "full_ids"):
                M.read_manifest(self.root)
        for digest in (None, "x", "A" * 64):
            self.manifest = copy.deepcopy(good)
            self.manifest["layers"]["0"]["gu_sha256"] = digest
            self.save_manifest()
            with self.assertRaisesRegex(ValueError, "GU SHA-256"):
                M.read_manifest(self.root)
        self.manifest = good
        self.save_manifest()
        M.read_manifest(self.root)
        self.manifest["full"] = 0
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "full_ids"):
            M.read_manifest(self.root)

    def test_gu_corruption_and_cleanup(self):
        self.write_full_sources()
        path = self.root / "gu-01.bin"
        raw = path.read_bytes()
        for bad in (raw[:-1], raw + b"x"):
            path.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, "expected 20 bytes"):
                M.build_pack(self.base, self.root, self.out)
        path.write_bytes(b"x" + raw[1:])
        with self.assertRaisesRegex(ValueError, "gu-01.bin: SHA-256 mismatch"):
            M.build_pack(self.base, self.root, self.out)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob("*.partial")))

    def test_manifest_validation(self):
        M.read_manifest(self.root, 2)
        with self.assertRaisesRegex(ValueError, "--premium"):
            M.read_manifest(self.root, 1)
        good = copy.deepcopy(self.manifest)
        for count in (0, 4, -1, True, 1.5, "2"):
            self.manifest = {**good, "premium": count}
            self.save_manifest()
            with self.assertRaisesRegex(ValueError, "premium"):
                M.read_manifest(self.root)
        for ids in ([3, 0], [0, 0], [0], [0, 4], [False, 3]):
            self.manifest = copy.deepcopy(good)
            self.manifest["layers"]["0"]["ids"] = ids
            self.save_manifest()
            with self.assertRaisesRegex(ValueError, "ascending"):
                M.read_manifest(self.root)
        for field, value in (("format", "other"), ("table_sha256", "0" * 64), ("layers", {})):
            self.manifest = {**good, field: value}
            self.save_manifest()
            with self.assertRaises(ValueError):
                M.read_manifest(self.root)
        self.manifest = good
        self.save_manifest()
        path = self.root / "manifest.json"
        path.write_text(path.read_text().replace('"premium": 2', '"premium": 2, "premium": 2'))
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            M.read_manifest(self.root)

    def test_corruption_and_atomic_cleanup(self):
        path = self.root / "layer-01.bin"
        raw = path.read_bytes()
        path.write_bytes(b"x" + raw[1:])
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            M.build_pack(self.base, self.root, self.out)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob("*.partial")))
        for bad in (raw[:-1], raw + b"x"):
            path.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, "expected 20 bytes"):
                M.build_pack(self.base, self.root, self.out)
        path.write_bytes(raw)
        with self.base.open("r+b") as f:
            f.seek(ModelFile(str(self.base)).section("dense")[0])
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "pinned base SHA-256"):
            M.build_pack(self.base, self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_base_contract(self):
        with mock.patch.object(M, "BASE_BYTES", 1):
            with self.assertRaisesRegex(ValueError, "pinned base size"):
                M.check_base(self.base)
        original = ModelFile(str(self.base))
        with self.base.open("r+b") as f:
            f.seek(original.section("experts.layout")[0])
            f.write(b"!")
        with mock.patch.object(M, "BASE_SHA256", M._sha256(self.base)):
            with self.assertRaisesRegex(ValueError, "experts.layout SHA-256"):
                M.check_base(self.base)


class NativeLayoutTest(unittest.TestCase):
    def test_full_geometry_and_premium_bounds(self):
        self.assertEqual(len(M.Q4_HEADER), 16)
        for premium in (1, 96, 255):
            manifest = {"premium": premium, "layers": {str(i): {"ids": list(range(premium))}
                                                       for i in range(40)}}
            lines = M.layout_text(manifest).decode().splitlines()
            stride = (256 - premium) * 884736 + premium * 1146896
            self.assertEqual(lines[0], "# experts v8: layer gu_type d_type offset max_blob_bytes up_type "
                             f"(n_expert 256, total {40 * stride})")
            self.assertEqual(lines[1], f"# format {M.FORMAT} table_sha256 {M.TABLE_SHA256}")
            self.assertEqual(len(lines), 2 + 40 * 257)
            for layer in range(40):
                start = 2 + layer * 257
                self.assertEqual(lines[start], f"{layer} 224 224 {layer * stride} 1146896 224")
                for expert in range(256):
                    down, size = (225, 1146896) if expert < premium else (224, 884736)
                    self.assertEqual(lines[start + 1 + expert], f"e {layer} {expert} 224 {down} 224 {size}")

    def test_native_full_geometry(self):
        self.assertEqual(M.FULL_BLOB_BYTES, 1671216)
        for full in (0, 16, 64):
            manifest = {"premium": 64, "full": full,
                        "layers": {str(i): {"ids": list(range(64)), "full_ids": list(range(full))}
                                   for i in range(40)}}
            stride = 192 * 884736 + (64 - full) * 1146896 + full * 1671216
            maximum = 1671216 if full else 1146896
            lines = M.layout_text(manifest).decode().splitlines()
            self.assertTrue(lines[0].endswith(f"(n_expert 256, total {40 * stride})"))
            self.assertEqual(lines[1], f"# format {M.FORMAT} table_sha256 {M.TABLE_SHA256}")
            for layer in range(40):
                start = 2 + layer * 257
                self.assertEqual(lines[start], f"{layer} 224 224 {layer * stride} {maximum} 224")
                for expert in range(256):
                    gu, down, size = ((225, 225, 1671216) if expert < full else
                                      (224, 225, 1146896) if expert < 64 else (224, 224, 884736))
                    self.assertEqual(lines[start + 1 + expert],
                                     f"e {layer} {expert} {gu} {down} {gu} {size}")


if __name__ == "__main__":
    unittest.main()
