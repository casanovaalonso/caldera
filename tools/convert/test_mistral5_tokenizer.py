"""CPU coverage of Tekken's prepended special IDs and rank-preserving pack export."""
import base64
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import mistral5_tokenizer as M
from tiktoken_tokenizer import spell
import tokenizer as T


def fixture():
    raw = [bytes([byte]) for byte in range(256)]
    raw += [b"abc", b"bc", b"ab", b"hello", b"he", b"ll", b"ell", b"ello", b"lo", b"Hello", b"123", b"12", b"23"]
    names = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
             "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[IMG]", "<pad>"]
    names += [f"<SPECIAL_{i}>" for i in range(12, 34)]+["[THINK]", "[/THINK]"]
    specials = [dict(rank=i, token_str=name, is_control=i < 34) for i, name in enumerate(names)]
    return dict(config=dict(version="v15", pattern=T.TEKKEN_PATTERNS[0], num_vocab_tokens=len(raw)+len(names),
                            default_vocab_size=len(raw)+len(names), default_num_special_tokens=len(names)),
                vocab=[dict(rank=i, token_bytes=base64.b64encode(token).decode(), token_str="unused display text")
                       for i, token in enumerate(raw)], special_tokens=specials)


def oracle(ranks, text):
    out = []
    for match in T.regex.finditer(T.TEKKEN_PATTERNS[0], text):
        raw = match.group().encode()
        if raw in ranks:
            out.append(ranks[raw])
            continue
        parts = [bytes([byte]) for byte in raw]
        while len(parts) > 1:
            candidates = [(ranks[parts[i]+parts[i+1]], i) for i in range(len(parts)-1)
                          if parts[i]+parts[i+1] in ranks]
            if not candidates:
                break
            _, i = min(candidates)
            parts[i:i+2] = [parts[i]+parts[i+1]]
        out.extend(ranks[part] for part in parts)
    return out


class TekkenTests(unittest.TestCase):
    def setUp(self):
        self.temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.temporary)
        self.path = self.root/"tekken.json"

    def write(self, data=None):
        self.path.write_text(json.dumps(fixture() if data is None else data), encoding="utf-8")
        return self.path

    def test_metadata_keeps_ids_types_and_every_merge_split(self):
        self.write()
        md = M.tokenizer_metadata(self.root)
        tokens = md["tokenizer.ggml.tokens"]
        self.assertEqual(len(tokens), 305)
        self.assertEqual(tokens[:3], ["<unk>", "<s>", "</s>"])
        self.assertEqual(tokens[36], spell(b"\0"))
        self.assertEqual(tokens[36+256], spell(b"abc"))
        self.assertEqual(md["tokenizer.ggml.token_type"][:36], [3]*34+[4]*2)
        self.assertEqual(set(md["tokenizer.ggml.token_type"][36:]), {1})
        for key, value in (("bos", 1), ("eos", 2), ("padding", 11), ("unknown", 0)):
            self.assertEqual(md[f"tokenizer.ggml.{key}_token_id"], value)
        self.assertFalse(md["tokenizer.ggml.add_bos_token"])
        merges = md["tokenizer.ggml.merges"]
        self.assertIn(f"{spell(b'a')} {spell(b'bc')}", merges)
        self.assertIn(f"{spell(b'ab')} {spell(b'c')}", merges)
        self.assertLess(merges.index(f"{spell(b'a')} {spell(b'bc')}"),
                        merges.index(f"{spell(b'a')} {spell(b'b')}"))

    def test_export_uses_existing_engine_section_format(self):
        self.write()
        sections = M.tokenizer_sections(self.root)
        self.assertEqual(set(sections), {"tokenizer/vocab.json", "tokenizer/merges.txt",
                                       "tokenizer/token_type.json", "tokenizer/tokenizer.json"})
        self.assertTrue(all(type(value) is bytes for value in sections.values()))
        vocab = json.loads(sections["tokenizer/vocab.json"])
        self.assertEqual(vocab[spell(b"hello")], 36+259)
        self.assertEqual(vocab["[THINK]"], 34)
        cfg = json.loads(sections["tokenizer/tokenizer.json"])
        self.assertEqual(cfg["pre"], "mistral5")
        self.assertEqual(cfg["pre_patterns"], T.TEKKEN_PATTERNS)
        self.assertEqual(cfg["special_ids"], {f"tokenizer.ggml.{key}_token_id": value
                                              for key, value in (("unknown", 0), ("bos", 1), ("eos", 2), ("padding", 11))})
        self.assertEqual(cfg["vocab_size"], len(vocab))
        self.assertEqual(cfg["n_merges"], len(sections["tokenizer/merges.txt"].decode().splitlines()))
        self.assertEqual(M.tokenizer_sections(self.path), sections)

    def test_reference_tokenizer_matches_byte_rank_oracle(self):
        data = fixture()
        self.write(data)
        tk = T.Tokenizer.from_metadata(M.tokenizer_metadata(self.path))
        ranks = {base64.b64decode(entry["token_bytes"]): entry["rank"] for entry in data["vocab"]}
        rng = random.Random(12)
        fragments = ["xabcd", "hello", "Hello", "1234567890", " \n", "\t", "caf\u00e9", "\u4e2d\u6587", "e\u0301", "\U0001f600", "!/"]
        texts = ["", "hello", "xabcd", "1234567", "\x00\x01", " "]
        texts += [" ".join(rng.choices(fragments, k=15)) for _ in range(80)]
        for text in texts:
            with self.subTest(text=text):
                ids = tk.encode(text)
                self.assertEqual(ids, [rank+36 for rank in oracle(ranks, text)])
                self.assertEqual(tk.decode(ids), text)
        self.assertEqual(tk.encode("[THINK]"), [34])
        self.assertEqual(tk.encode("</s>", parse_special=True), [2])
        self.assertNotEqual(tk.encode("</s>"), [2])

    def test_rank_order_in_json_does_not_change_ids(self):
        data = fixture()
        self.write(data)
        expected = M.tokenizer_metadata(self.root)
        data["vocab"].reverse()
        data["special_tokens"].reverse()
        self.write(data)
        self.assertEqual(M.tokenizer_metadata(self.root), expected)

    def test_rejects_bad_schema_versions_counts_and_tokens(self):
        variants = []
        for key, value in (("version", "v14"), ("pattern", r"\s+"), ("num_vocab_tokens", 100),
                           ("default_vocab_size", True), ("default_num_special_tokens", 36.0)):
            data = fixture()
            data["config"][key] = value
            variants.append(data)
        for field in ("config", "vocab", "special_tokens"):
            data = fixture()
            data[field] = []
            variants.append(data)
        mutations = (("rank", True), ("rank", 1), ("rank", -1),
                     ("token_bytes", "%%%"), ("token_bytes", ""),
                     ("token_bytes", base64.b64encode(b"\1").decode()))
        for key, value in mutations:
            data = fixture()
            data["vocab"][0][key] = value
            variants.append(data)
        for key, value in (("rank", 1.0), ("rank", 1), ("token_str", ""),
                           ("token_str", "<s>"), ("is_control", 1), ("is_control", None)):
            data = fixture()
            data["special_tokens"][0][key] = value
            variants.append(data)
        data = fixture()
        data["special_tokens"][0]["token_str"] = "no unknown token"
        variants.append(data)
        data = fixture()
        data["special_tokens"][0]["token_str"] = spell(b"a")
        variants.append(data)
        data = fixture()
        data["vocab"][0]["token_bytes"] = base64.b64encode(b"new long token").decode()
        variants.append(data)
        for i, data in enumerate(variants):
            with self.subTest(i=i), self.assertRaises(M.ConvertError):
                self.write(data)
                M.tokenizer_metadata(self.root)

    def test_duplicate_json_keys_and_invalid_json_fail(self):
        for text in ('{"config":{},"config":{}}', '{"vocab":', '[]'):
            self.path.write_text(text)
            with self.subTest(text=text), self.assertRaises(M.ConvertError):
                M.tokenizer_sections(self.root)


if __name__ == "__main__":
    unittest.main()
