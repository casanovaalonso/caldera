"""CPU end-to-end publication contract with miniature synthetic artifacts."""

from dataclasses import asdict
import copy
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pumita_moe as P
from model_file import ModelFile, ModelWriter

if find_spec("pumita") is None:
    raise unittest.SkipTest("Use tools/check_pumita_cpu.py --pumita PATH for publication tests")

from pumita.adapters import qwen4
from pumita.adapters.qwen4 import _shards
from pumita.core import CalibrationStats, ExportManifest, ModelSpec, QuantizationConfig, QuantizedExpert
from pumita.pipeline import verify_export
from pumita.policies import plan_precision
from pumita import provenance
from pumita.storage import canonical, fingerprint


class PublicationIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.table = self.root / "table.bin"
        self.table.write_bytes(bytes(16384))
        self.table_hash = sha256(self.table.read_bytes()).hexdigest()
        self.spec = ModelSpec(1, 1, 64, 64, 1)
        self.router = bytes(range(128))
        self.router_hash = sha256(self.router).hexdigest()
        self.checkpoint = {"synthetic.safetensors": sha256(b"synthetic checkpoint").hexdigest()}
        self.checkpoint_hash = fingerprint(self.checkpoint)
        for context in (
            patch.object(qwen4, "SPEC", self.spec),
            patch.object(_shards, "ROUTER_SHA256", self.router_hash),
            patch.object(_shards, "CHECKPOINT_SHA256", self.checkpoint_hash),
            patch.object(provenance, "TABLE_SHA256", self.table_hash),
            patch.multiple(P.H, HIDDEN=64, FF=64, EXPERTS=1, TABLE_SHA256=self.table_hash),
            patch.multiple(P.M, H64_MATRIX_BYTES=1152, Q4_MATRIX_BYTES=2176),
        ):
            context.start()
            self.addCleanup(context.stop)
        self.create_export()
        self.base = self.root / "base.basalt"
        self.out = self.root / "out.basalt"
        self.create_base()
        with self.base.open("rb") as stream:
            self.enterContext(patch.object(P, "BASE_HEADER_SHA256", sha256(stream.read(P.H.HEADER_BYTES)).hexdigest()))

    def create_export(self):
        identity = "qwen4-bf16:" + "a" * 64
        source = dict(checkpoint=self.checkpoint, router_sha256=self.router_hash, capture_identity=identity)
        stats = CalibrationStats(self.spec, identity, [[1]], "publishable", source)
        config = QuantizationConfig()
        precision = plan_precision(self.spec, stats.counts, config).as_dict()
        artifacts = {name: sha256(name.encode()).hexdigest() for name in ("hip-runtime", "trellis_tiled.dll")}
        encoder = dict(artifacts=artifacts, recipe="pumita-ldlq-v1")
        encoder["identity"] = fingerprint(encoder)
        self.run_record = dict(format="pumita-moe-v1", usage="publishable", block_format=provenance.BLOCK_FORMAT,
                        calibration=asdict(stats), config=asdict(config), precision=precision,
                        table_sha256=self.table_hash, router_sha256=self.router_hash,
                        encoder=encoder["identity"], encoder_provenance=encoder, numpy_version="test")
        folder = self.source / "layers/0/0"
        folder.mkdir(parents=True)
        matrices = {}
        for role in self.spec.roles:
            raw = (b"\x00\x3c" + bytes(16)) * 64
            (folder / f"{role}.bin").write_bytes(raw)
            matrices[role] = dict(path=f"layers/0/0/{role}.bin", codec="h64", bytes=len(raw),
                                  sha256=sha256(raw).hexdigest())
        self.expert = QuantizedExpert(0, 0, matrices)
        self.write_receipts()

    def write_receipts(self):
        signature = fingerprint(self.run_record)
        manifest = ExportManifest(self.spec, signature, self.run_record["precision"], [self.expert],
                                  self.table_hash, self.run_record["router_sha256"], usage="publishable")
        (self.source / "run.json").write_bytes(canonical(self.run_record))
        (self.source / "manifest.json").write_bytes(canonical(asdict(manifest)))
        (self.source / "layers/0/0/receipt.json").write_bytes(
            canonical(dict(fingerprint=signature, expert=asdict(self.expert))))

    def create_base(self):
        spec = asdict(self.spec)
        kv = {"general.architecture": "qwen4exp", "qwen4exp.block_count": spec["layers"],
              "qwen4exp.expert_count": spec["experts"], "qwen4exp.embedding_length": spec["width"],
              "qwen4exp.expert_feed_forward_length": spec["mid"], "qwen4exp.expert_used_count": spec["top_k"]}
        meta = dict(gguf_kv=kv, checkpoint={}, tensors={"token_embd.weight": {}, "per_layer_token_embd.weight": {}})
        row = "blk.0.ffn_gate_inp.weight 0 4 0 128 0 128 64 1 0 0 1 0 0 0 0 0 0 0"
        writer = ModelWriter(str(self.base))
        writer.add_bytes("meta", json.dumps(meta).encode())
        for section in P.REQUIRED[1:]:
            data = self.router if section == "dense" else ("# dense index v3\n" + row + "\n").encode() \
                if section == "dense.index" else ("preserved " + section).encode()
            writer.add_bytes(section, data)
        writer.close()

    def test_publishable_pack_records_verified_provenance(self):
        verified = verify_export(self.source, publishable=True)
        self.assertEqual(verified["spec"], asdict(self.spec) | {"roles": list(self.spec.roles)})
        P.build_pack(self.base, self.source, self.out, self.table, publishable=True)
        model = ModelFile(str(self.out))
        self.assertTrue(all(model.verify(name) for name in model.names()))
        receipt = json.loads(model.read("meta"))["checkpoint"]["experts"]
        self.assertEqual(receipt["usage"], "publishable")
        self.assertEqual(receipt["encoder_provenance"], self.run_record["encoder_provenance"])
        self.assertEqual(receipt["checkpoint_sha256"], self.checkpoint_hash)
        self.assertEqual(receipt["router_sha256"], self.router_hash)
        self.assertEqual(receipt["block_format"], provenance.BLOCK_FORMAT)

    def test_forged_identities_rejected_even_with_rewritten_receipts(self):
        original = copy.deepcopy(self.run_record)
        for field in ("router", "checkpoint", "capture", "encoder"):
            with self.subTest(field=field):
                self.run_record = copy.deepcopy(original)
                stats = self.run_record["calibration"]
                if field == "router":
                    self.run_record["router_sha256"] = "b" * 64
                    stats["provenance"]["router_sha256"] = "b" * 64
                elif field == "checkpoint":
                    stats["provenance"]["checkpoint"]["synthetic.safetensors"] = "b" * 64
                elif field == "capture":
                    stats["identity"] = "b" * 64
                    stats["provenance"]["capture_identity"] = stats["identity"]
                else:
                    encoder = self.run_record["encoder_provenance"]
                    encoder["artifacts"]["unexpected.dll"] = "b" * 64
                    encoder["identity"] = fingerprint(dict(artifacts=encoder["artifacts"], recipe=encoder["recipe"]))
                    self.run_record["encoder"] = encoder["identity"]
                self.write_receipts()
                # The attack is internally consistent and targets the reader's pins.
                verify_export(self.source, publishable=True)
                with self.assertRaises(ValueError):
                    P.build_pack(self.base, self.source, self.out, self.table, publishable=True)
                self.assertFalse(self.out.exists())

    def test_incompatible_dense_base_refused_before_writing(self):
        with patch.object(P, "BASE_HEADER_SHA256", "0" * 64), self.assertRaisesRegex(ValueError, "STQ3 base"):
            P.build_pack(self.base, self.source, self.out, self.table, publishable=True)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
