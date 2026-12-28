"""Synthetic CPU pack assembly and refusal tests; no model or device needed."""
import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pumita_moe as P
from model_file import ModelFile, ModelWriter


class PumitaPackTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base, self.out, self.table = (self.root / p for p in ("base.basalt", "new.basalt", "table.bin"))
        self.table.write_bytes(bytes(16384))
        for patch in (mock.patch.multiple(P.H, HIDDEN=64, FF=64, EXPERTS=3,
                                         TABLE_SHA256=P.M._sha256(self.table)),
                      mock.patch.multiple(P.M, H64_MATRIX_BYTES=1152, Q4_MATRIX_BYTES=2176)):
            patch.start()
            self.addCleanup(patch.stop)
        self.spec = dict(layers=2, experts=3, width=64, mid=64, top_k=2)
        self.data = dict(format=P.FORMAT, table_sha256=P.H.TABLE_SHA256, spec=self.spec, experts=[])
        for layer in range(2):
            for expert in range(3):
                matrices = {}
                for role in P.ROLES:
                    codec = "q4" if expert == 2 or (expert == 1 and role == "down") else "h64"
                    raw = (b"\x00\x3c" + bytes([layer * 20 + expert * 3 + P.ROLES.index(role)])
                           * (16 if codec == "h64" else 32)) * 64
                    name = f"{layer}-{expert}-{role}.bin"
                    (self.root / name).write_bytes(raw)
                    matrices[role] = dict(codec=codec, path=name, bytes=len(raw),
                                          sha256=hashlib.sha256(raw).hexdigest())
                self.data["experts"].append(dict(layer=layer, expert=expert, matrices=matrices))
        self.save()
        self.write_base()

    def save(self):
        (self.root / "manifest.json").write_text(json.dumps(self.data), encoding="utf-8")

    def test_nonfinite_json_never_enters_a_pack(self):
        for token in ("NaN", "Infinity", "-Infinity", "1e999", "-1e999"):
            text = json.dumps(self.data)[:-1] + ', "extra": [' + token + ']}'
            (self.root / "manifest.json").write_text(text, encoding="utf-8")
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, "finite"):
                P.read_manifest(self.root)

    def test_publication_requires_receipts_and_no_silent_downgrade(self):
        with self.assertRaisesRegex(ValueError, "publication"):
            P.build_pack(self.base, self.root, self.out, self.table, publishable=True)
        self.data["usage"] = "publishable"
        self.save()
        with self.assertRaisesRegex(ValueError, "publishable"):
            P.build_pack(self.base, self.root, self.out, self.table)
        self.assertFalse(self.out.exists())

    def test_experimental_pack_has_no_release_claim(self):
        P.build_pack(self.base, self.root, self.out, self.table)
        receipt = json.loads(ModelFile(str(self.out)).read("meta"))["checkpoint"]["experts"]
        self.assertEqual(receipt["usage"], "experimental")
        self.assertNotIn("encoder_provenance", receipt)

    def write_base(self, router_bytes=None, router_rows=None, **overrides):
        kv = {"general.architecture": "qwen4exp", "qwen4exp.block_count": self.spec["layers"],
              "qwen4exp.expert_count": self.spec["experts"], "qwen4exp.embedding_length": self.spec["width"],
              "qwen4exp.expert_feed_forward_length": self.spec["mid"],
              "qwen4exp.expert_used_count": self.spec["top_k"]}
        kv.update(overrides)
        meta = dict(gguf_kv=kv, stq={}, checkpoint={"dense": "preserved"},
                    tensors={"token_embd.weight": {}, "per_layer_token_embd.weight": {}})
        writer = ModelWriter(str(self.base))
        writer.add_bytes("meta", json.dumps(meta).encode())
        for section in (*P.REQUIRED[1:], "mtp/experts"):
            data = ("preserve " + section).encode()
            if section == "dense" and router_bytes is not None:
                data = router_bytes
            elif section == "dense.index" and router_rows is not None:
                data = ("# dense index v3\n" + "\n".join(router_rows) + "\n").encode()
            writer.add_bytes(section, data)
        writer.close()

    def test_optional_router_pin_all_40_layers(self):
        self.spec["layers"] = 40
        self.data["experts"] = [dict(layer=layer, expert=expert,
                                    matrices=copy.deepcopy(self.data["experts"][expert]["matrices"]))
                                for layer in range(40) for expert in range(3)]
        size = 2 * self.spec["width"] * self.spec["experts"]
        raw = b"".join(bytes([layer]) * size for layer in range(40))
        rows = [f"blk.{layer}.ffn_gate_inp.weight 0 4 {layer * size} {size} {layer * size} {size} "
                "64 3 0 0 1 0 0 0 0 0 0 0" for layer in range(40)]
        self.data["router_sha256"] = hashlib.sha256(raw).hexdigest()
        self.save()
        self.write_base(router_bytes=raw, router_rows=rows)
        P.build_pack(self.base, self.root, self.out, self.table)
        meta = json.loads(ModelFile(str(self.out)).read("meta"))
        self.assertEqual(meta["checkpoint"]["experts"]["router_sha256"], self.data["router_sha256"])
        self.out.unlink()
        # A change in the final layer must fail even when the base section hashes
        # were legitimately rewritten: the source's router order is the pin.
        self.write_base(router_bytes=raw[:-1] + b"x", router_rows=rows)
        with self.assertRaisesRegex(ValueError, "router SHA-256"):
            P.build_pack(self.base, self.root, self.out, self.table)
        self.write_base(router_bytes=raw, router_rows=rows[:-1])
        with self.assertRaisesRegex(ValueError, "missing BF16 router"):
            P.build_pack(self.base, self.root, self.out, self.table)
        self.write_base(router_bytes=raw, router_rows=[rows[0].replace(" 0 4 ", " 0 2 "), *rows[1:]])
        with self.assertRaisesRegex(ValueError, "original BF16"):
            P.build_pack(self.base, self.root, self.out, self.table)
        self.assertFalse(self.out.exists())

    def test_three_tiers_offsets_headers_and_preserved_sections(self):
        P.build_pack(self.base, self.root, self.out, self.table)
        result, base = ModelFile(str(self.out)), ModelFile(str(self.base))
        self.assertEqual(set(base.names()), set(result.names()))
        self.assertTrue(all(result.verify(n) for n in result.names()))
        for name in base.names():
            if name not in ("meta", "experts.layout", "experts"):
                self.assertEqual(base.read(name), result.read(name))
        expected = b"".join((P.HEADERS[r] if e["matrices"][r]["codec"] == "q4" else b"")
                            + (self.root / e["matrices"][r]["path"]).read_bytes()
                            for e in self.data["experts"] for r in P.ROLES)
        self.assertEqual(result.read("experts"), expected)
        layout = result.read("experts.layout").decode()
        self.assertIn("e 0 0 224 224 224 3456\n", layout)
        self.assertIn("e 0 1 224 225 224 4496\n", layout)
        self.assertIn("e 0 2 225 225 225 6576\n", layout)
        self.assertIn("1 224 224 14528 6576 224\n", layout)
        meta = json.loads(result.read("meta"))
        self.assertNotIn("stq", meta)
        self.assertEqual(meta["checkpoint"]["dense"], "preserved")
        self.assertEqual(meta["checkpoint"]["experts"]["manifest_sha256"], P.M._sha256(self.root / "manifest.json"))
        with self.assertRaises(FileExistsError):
            P.build_pack(self.base, self.root, self.out, self.table)

    def make_uniform(self):
        h64 = copy.deepcopy(self.data["experts"][0]["matrices"])
        for expert in self.data["experts"]:
            expert["matrices"] = copy.deepcopy(h64)
        self.save()

    def test_different_codebook_refused(self):
        self.data["table_sha256"] = "0" * 64
        (self.root / "manifest.json").write_text(json.dumps(self.data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "codebook"):
            P.build_pack(self.base, self.root, self.out, self.table)
        self.assertFalse(self.out.exists())

    def test_uniform_v7(self):
        self.make_uniform()
        P.build_pack(self.base, self.root, self.out, self.table)
        result = ModelFile(str(self.out))
        self.assertIn(b"# experts v7:", result.read("experts.layout"))
        self.assertIn(b"1 224 224 10368 3456 224\n", result.read("experts.layout"))
        self.assertEqual(len(result.read("experts")), 20736)

    def test_refuses_unsupported_tiers_order_paths_and_geometry(self):
        good = copy.deepcopy(self.data)
        invalid = []
        item = copy.deepcopy(good)
        item["experts"][0]["matrices"]["gate"] = copy.deepcopy(item["experts"][2]["matrices"]["gate"])
        invalid.append((item, "expert tiers"))
        item = copy.deepcopy(good)
        item["experts"].reverse()
        invalid.append((item, "layer-major"))
        for path in ("../outside.bin", "C:/outside.bin", "foo\\bar", "/outside.bin", "./foo"):
            item = copy.deepcopy(good)
            item["experts"][0]["matrices"]["gate"]["path"] = path
            invalid.append((item, "relative POSIX"))
        item = copy.deepcopy(good)
        item["spec"]["width"] = 128
        invalid.append((item, "requires width"))
        for data, message in invalid:
            self.data = data
            self.save()
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                P.build_pack(self.base, self.root, self.out, self.table)
            self.assertFalse(self.out.exists())

    def test_mixed_h64_only_layer_refused(self):
        h64 = copy.deepcopy(self.data["experts"][0]["matrices"])
        for expert in self.data["experts"][:3]:
            expert["matrices"] = copy.deepcopy(h64)
        self.save()
        with self.assertRaisesRegex(ValueError, "Q4 in every layer"):
            P.build_pack(self.base, self.root, self.out, self.table)

    def test_table_and_base_geometry_refused(self):
        self.table.write_bytes(bytes(16383) + b"x")
        with self.assertRaisesRegex(ValueError, "pinned"):
            P.build_pack(self.base, self.root, self.out, self.table)
        self.table.write_bytes(bytes(16384))
        self.write_base(**{"qwen4exp.expert_used_count": 1})
        with self.assertRaisesRegex(ValueError, "geometry/router top_k"):
            P.build_pack(self.base, self.root, self.out, self.table)

    def test_corruption_and_unsafe_scales_remove_partial_pack(self):
        path = self.root / self.data["experts"][0]["matrices"]["gate"]["path"]
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + b"x")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            P.build_pack(self.base, self.root, self.out, self.table)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob("*.partial")))
        path.write_bytes(bytes(2) + raw[2:])
        self.data["experts"][0]["matrices"]["gate"]["sha256"] = P.M._sha256(path)
        self.save()
        with self.assertRaisesRegex(ValueError, "unsafe FP16 scale"):
            P.build_pack(self.base, self.root, self.out, self.table)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob("*.partial")))

    def test_corrupt_preserved_section_refused(self):
        mf = ModelFile(str(self.base))
        with self.base.open("r+b") as stream:
            stream.seek(mf.section("dense")[0])
            stream.write(b"x")
        with self.assertRaisesRegex(ValueError, "dense SHA-256"):
            P.build_pack(self.base, self.root, self.out, self.table)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob("*.partial")))


if __name__ == "__main__":
    unittest.main()
