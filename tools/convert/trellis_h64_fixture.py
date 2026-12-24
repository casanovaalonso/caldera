#!/usr/bin/env python3
"""Write a single-layer H64 reader fixture in slot 0. This file cannot serve a model."""
import argparse
import json
from pathlib import Path

import trellis_h64 as h
import model_sections as S


def build_fixture(source: Path, layer: int, out: Path) -> None:
    if out.exists():
        raise FileExistsError(out)
    expected = h.read_manifest(source, check_layer=layer)[str(layer)]
    meta = {"fixture": True, "source_layer": layer, "source_sha256": expected,
            "format": h.FORMAT, "table_sha256": h.TABLE_SHA256}
    partial, writer = S.stage_pack(out)
    try:
        writer.add_bytes("experts.layout", h.layout_text(layer_count=1))
        size = writer.add_chunks("experts", h.layer_chunks(source, layer, expected))
        if size != h.EXPERTS * h.BLOB_BYTES:
            raise ValueError("incorrect H64 fixture length")
        writer.add_bytes("meta", json.dumps(meta).encode())
        writer.close()
    except BaseException:
        writer.f.close()
        partial.unlink(missing_ok=True)
        raise
    S.publish_pack(partial, out, force=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True, help="directory with manifest.json and layer-NN.bin")
    ap.add_argument("--layer", type=int, required=True, help=f"source layer ID (0-{h.LAYERS - 1})")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    try:
        build_fixture(args.source, args.layer, args.out)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    print(f"Wrote one-layer fixture {args.out} (source layer {args.layer}, slot 0)")


if __name__ == "__main__":
    main()
