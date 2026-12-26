"""Tekken v15 tables for Mistral 5, in the engine's existing byte-level BPE sections."""
from __future__ import annotations

import base64
import binascii
import json
from pathlib import Path
import tempfile

from model_sections import ConvertError
from tiktoken_tokenizer import merges, spell
import tokenizer as T


def _unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ConvertError(f"tekken.json: duplicate JSON key {key!r}")
        out[key] = value
    return out


def _ranked(entries, label):
    if not isinstance(entries, list) or not entries:
        raise ConvertError(f"tekken.json: {label} must be a nonempty array")
    if any(not isinstance(entry, dict) or type(entry.get("rank")) is not int for entry in entries):
        raise ConvertError(f"tekken.json: {label} ranks must be integers")
    ordered = sorted(entries, key=lambda entry: entry["rank"])
    if [entry["rank"] for entry in ordered] != list(range(len(ordered))):
        raise ConvertError(f"tekken.json: {label} ranks must be contiguous and unique")
    return ordered


def tokenizer_metadata(source: Path) -> dict:
    """The GGUF tokenizer keys for `source`/tekken.json (or the JSON path itself).

    Tekken reserves its first IDs for special tokens. Ordinary token IDs are
    BPE ranks plus that special-token count; merge priority remains the BPE rank.
    """
    path = Path(source)
    if path.is_dir():
        path = path/"tekken.json"
    try:
        data = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    except (ValueError, UnicodeError) as exc:
        raise ConvertError(f"Invalid Tekken JSON: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("config"), dict):
        raise ConvertError("tekken.json: missing config object")
    cfg = data["config"]
    if cfg.get("version") != "v15" or cfg.get("pattern") != T.TEKKEN_PATTERNS[0]:
        raise ConvertError("tekken.json: expected the engine's Tekken v15 split")
    vocab = _ranked(data.get("vocab"), "vocab")
    specials = _ranked(data.get("special_tokens"), "special_tokens")
    count, total = len(specials), len(specials)+len(vocab)
    for key, expected in (("default_num_special_tokens", count), ("num_vocab_tokens", total),
                          ("default_vocab_size", total)):
        if type(cfg.get(key)) is not int or cfg[key] != expected:
            raise ConvertError(f"tekken.json: inconsistent {key}")
    ranks = {}
    for entry in vocab:
        encoded = entry.get("token_bytes")
        if not isinstance(encoded, str):
            raise ConvertError("tekken.json: token_bytes must be base64 text")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ConvertError("tekken.json: invalid base64 token_bytes") from exc
        if not raw or raw in ranks:
            raise ConvertError("tekken.json: empty or duplicate token bytes")
        ranks[raw] = entry["rank"]
    if any(bytes([byte]) not in ranks for byte in range(256)):
        raise ConvertError("tekken.json: vocabulary must contain every single byte")
    tokens, types = [], []
    for entry in specials:
        name, control = entry.get("token_str"), entry.get("is_control")
        if not isinstance(name, str) or not name or type(control) is not bool:
            raise ConvertError("tekken.json: invalid special token name or is_control")
        tokens.append(name)
        types.append(3 if control else 4)
    tokens.extend(spell(raw) for raw in ranks)
    types.extend([1]*len(ranks))
    if len(set(tokens)) != total:
        raise ConvertError("tekken.json: vocabulary contains duplicate token names")
    ids = {token: i for i, token in enumerate(tokens[:count])}
    if not all(name in ids for name in ("<unk>", "<s>", "</s>", "<pad>")):
        raise ConvertError("tekken.json: missing unknown, BOS, EOS or padding token")
    return {
        "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "mistral5",
        "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.token_type": types,
        "tokenizer.ggml.merges": merges(ranks),
        "tokenizer.ggml.unknown_token_id": ids["<unk>"],
        "tokenizer.ggml.bos_token_id": ids["<s>"], "tokenizer.ggml.eos_token_id": ids["</s>"],
        "tokenizer.ggml.padding_token_id": ids["<pad>"], "tokenizer.ggml.add_bos_token": False,
    }


def tokenizer_sections(source: Path) -> dict[str, bytes]:
    """The four standard `tokenizer/` sections, ready for ModelWriter.add_bytes."""
    metadata = tokenizer_metadata(source)
    with tempfile.TemporaryDirectory(prefix="mistral5-tokenizer-") as temporary:
        root = Path(temporary)
        T.extract_metadata(metadata, root)
        return {f"tokenizer/{path.name}": path.read_bytes()
                for path in sorted((root/"tokenizer").iterdir()) if path.is_file()}
