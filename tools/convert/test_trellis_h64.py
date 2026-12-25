"""Offline synthetic pack and corruption tests. No model or GPU required."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trellis_h64 as h  # noqa: E402
from trellis_h64_fixture import build_fixture  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

READER = None


class H64PackTest(unittest.TestCase):
    def test_native_layout(self):
        lines = h.layout_text().decode().splitlines()
        self.assertEqual(len(lines), 42)
        self.assertEqual(lines[0], "# experts v7: layer gu_type d_type offset blob_bytes up_type "
                                   "(n_expert 256, total 9059696640)")
        self.assertEqual(lines[1], "# format trellis-h64-circular-v1 table_sha256 "
                                   "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f")
        for i, line in enumerate(lines[2:]):
            self.assertEqual(line, f"{i} 224 224 {i * 226492416} 884736 224")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "new.basalt"
        self.base = self.root / "base.basalt"
        self.manifest = self.root / "manifest.json"
        self.layer = self.root / "layer-00.bin"
        self.data = {"format": h.FORMAT, "table_sha256": h.TABLE_SHA256,
                     "base_header_sha256": "0"*64, "layers": {}}

    def write_layer(self, i, raw):
        (self.root / f"layer-{i:02d}.bin").write_bytes(raw)
        self.data["layers"][str(i)] = hashlib.sha256(raw).hexdigest()
        self.manifest.write_text(json.dumps(self.data), encoding="utf-8")

    def write_base(self, hidden=2048, omit=None):
        kv = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 2, "qwen4exp.expert_count": 2,
              "qwen4exp.embedding_length": hidden, "qwen4exp.expert_feed_forward_length": 512}
        meta = {"gguf_kv": kv, "checkpoint": {"experts": {"format": "stq"}, "dense": "original"}, "stq": {},
                "tensors": {"token_embd.weight": {}, "per_layer_token_embd.weight": {}}}
        layout = "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert 2, total 2420736)\n"
        for i in range(2):
            layout += f"{i} 192 192 {i * 1210368} 605184 192\n"
            layout += "".join(f"e {i} {e} 192 192 192 605184\n" for e in (1, 0))
        writer = ModelWriter(str(self.base), exclusive=True)
        writer.add_bytes("meta", json.dumps(meta).encode())
        for section in ("gguf", "hc_fp8", "dense_i8", "head_i8", "tokenizer/tokenizer.json",
                        "tokenizer/token_type.json", "tokenizer/vocab.json", "tokenizer/merges.txt"):
            if section != omit:
                writer.add_bytes(section, b"fixture")
        writer.add_bytes("dense", b"routers")
        writer.add_bytes("dense.index", b"index")
        writer.add_bytes("mtp/experts", b"draft")
        writer.add_bytes("experts.layout", layout.encode())
        writer.add_bytes("experts", bytes(2420736))
        writer.close()
        with self.base.open("rb") as f:
            self.data["base_header_sha256"] = hashlib.sha256(f.read(65536)).hexdigest()

    @mock.patch.multiple(h, EXPERTS=2, LAYERS=2)
    def test_base_contract(self):
        self.write_base(omit="gguf")
        for i in range(2):
            self.write_layer(i, b"")
        with self.assertRaisesRegex(ValueError, "missing gguf"):
            h.build_pack(self.base, self.root, self.out)
        self.data["base_header_sha256"] = "0"*64
        self.write_layer(0, b"")
        with self.assertRaisesRegex(ValueError, "base header"):
            h.build_pack(self.base, self.root, self.out)

    def test_manifest_rejects_duplicate_bindings(self):
        self.write_layer(0, b"")
        raw = self.manifest.read_text(encoding="utf-8")
        for bad in ('{"format": "other", ' + raw[1:],
                    raw.replace('"layers": {', '"layers": {"0": "wrong", ')):
            self.manifest.write_text(bad, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                h.read_manifest(self.root, 0)

    def test_manifest(self):
        self.write_layer(0, b"")
        h.read_manifest(self.root, 0)
        with self.assertRaisesRegex(ValueError, "layer IDs"):
            h.read_manifest(self.root)
        for field, value in (("format", "reset"), ("table_sha256", "0" * 64), ("layers", {"0": "xyz"})):
            self.manifest.write_text(json.dumps({**self.data, field: value}), encoding="utf-8")
            with self.assertRaises(ValueError):
                h.read_manifest(self.root, 0)

    def test_layer_fixture(self):
        layout = h.layout_text(layer_count=1).decode().splitlines()
        self.assertEqual(len(layout), 3)
        self.assertTrue(layout[0].endswith("(n_expert 256, total 226492416)"))
        self.assertEqual(layout[2], "0 224 224 0 884736 224")
        # Keep all 256 IDs distinct, with one block per projection for a small CPU test.
        raw = b"".join((b"\x00\x3c" + bytes([i]) * 16) * 3 for i in range(256))
        self.write_layer(3, raw)
        with mock.patch.object(h, "BLOB_BYTES", 54):
            with self.assertRaisesRegex(ValueError, "layer IDs"):
                build_fixture(self.root, 2, self.out)
            build_fixture(self.root, 3, self.out)
            pack = ModelFile(str(self.out))
            self.assertEqual(set(pack.names()), {"experts", "experts.layout", "meta"})
            self.assertTrue(all(pack.verify(name) for name in pack.names()))
            self.assertEqual(pack.read("experts.layout"), h.layout_text(layer_count=1))
            self.assertEqual(pack.read("experts"), raw)
            meta = json.loads(pack.read("meta"))
            self.assertIs(meta["fixture"], True)
            self.assertEqual(meta["source_layer"], 3)
            self.assertEqual(meta["source_sha256"], self.data["layers"]["3"])
            with self.assertRaises(FileExistsError):
                build_fixture(self.root, 3, self.out)
            (self.root / "layer-03.bin").write_bytes(raw[:-1] + b"x")
            failed = self.root / "failed.basalt"
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                build_fixture(self.root, 3, failed)
            self.assertFalse(failed.exists())
            self.assertFalse(list(self.root.glob("*.partial")))

    @mock.patch.multiple(h, EXPERTS=1, BLOB_BYTES=54)
    def test_layer(self):
        block = b"\x01\x00" + bytes(16)
        good = block * 2 + b"\xd5\x68" + bytes(16)
        self.write_layer(0, good)
        expected = h.read_manifest(self.root, 0)["0"]
        self.assertEqual(list(h.layer_chunks(self.root, 0, expected)), [good])
        for bits in (0x0000, 0x8000, 0x8001, 0xBC00, 0x7C00, 0x7FFF, 0xFC00, 0x68D6, 0x7BFF):
            self.layer.write_bytes(block * 2 + bits.to_bytes(2, "little") + bytes(16))
            with self.assertRaisesRegex(ValueError, "block 2: invalid FP16 scale"):
                list(h.layer_chunks(self.root, 0, expected))
        for bad, msg in ((good[:-1], "incomplete"), (good + b"x", "trailing"), (good[:-1] + b"x", "SHA-256")):
            self.layer.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, msg):
                list(h.layer_chunks(self.root, 0, expected))

    @mock.patch.multiple(h, EXPERTS=2, LAYERS=2)
    def test_splice(self):
        self.write_base()
        # Two layers of two full-size experts. Distinct bytes for each role and expert.
        rng = h.np.random.default_rng(42)
        blocks = rng.integers(0, 256, size=(12 * 16384, 18), dtype="uint8")
        blocks[:, :2] = [0, 0x28]
        raw = blocks.tobytes()
        for i in range(2):
            self.write_layer(i, raw[i * 1769472:(i + 1) * 1769472])
        h.build_pack(self.base, self.root, self.out)
        result = ModelFile(str(self.out))
        original = ModelFile(str(self.base))
        self.assertEqual(set(result.names()), set(original.names()))
        self.assertTrue(all(result.verify(name) for name in result.names()))
        for name in ("dense", "dense.index", "mtp/experts"):
            self.assertEqual(result.read(name), original.read(name))
        self.assertEqual(result.read("experts"), raw)
        self.assertEqual(result.read("experts.layout"), h.layout_text())
        if READER:
            subprocess.run([READER, "--fixture", self.out], check=True)
            # A corrupted scale in the FIRST layer must be caught before the reader
            # requests the second layer. The layout and all sizes still match.
            with self.out.open("r+b") as f:
                f.seek(result.section("experts")[0])
                f.write(b"\xff\x7b")
            bad = subprocess.run([READER, "--fixture", self.out], capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("invalid or unsafe FP16 scale", bad.stderr)
        meta = json.loads(result.read("meta"))
        self.assertNotIn("stq", meta)
        self.assertEqual(meta["checkpoint"]["experts"]["format"], h.FORMAT)
        self.assertEqual(meta["checkpoint"]["dense"], "original")
        with self.assertRaises(FileExistsError):
            h.build_pack(self.base, self.root, self.out)
        with self.base.open("r+b") as f:
            f.seek(original.section("dense")[0])
            f.write(b"x")
        failed = self.root / "failed.basalt"
        with self.assertRaisesRegex(ValueError, "dense SHA-256"):
            h.build_pack(self.base, self.root, failed)
        self.assertFalse(failed.exists())
        self.assertFalse(list(self.root.glob("*.partial")))

    @mock.patch.multiple(h, EXPERTS=2, LAYERS=2)
    def test_wrong_base(self):
        self.write_base(hidden=4096)
        for i in range(2):
            self.write_layer(i, b"")
        with self.assertRaisesRegex(ValueError, "geometry"):
            h.build_pack(self.base, self.root, self.out)
        layout = ModelFile(str(self.base)).read("experts.layout")
        with self.assertRaisesRegex(ValueError, "PAIR1"):
            h.check_stq(layout.replace(b" 192 ", b" 224 "), 2420736)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            h.check_stq(layout.replace(b"e 0 1 ", b"e 0 0 "), 2420736)
        with self.assertRaisesRegex(ValueError, "offset"):
            h.check_stq(layout.replace(b"1210368", b"1210369"), 2420736)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--reader":
        READER = sys.argv[2]
        del sys.argv[1:3]
    unittest.main()
