#!/usr/bin/env python3
"""Packs a built tree into the release archive: basalt-<tag>-<platform>.tar.gz (linux-*) or .zip (windows-*).

Run from a tree that has been built (the executables are in bin/). The archive holds one top-level directory with the
executables, the server and the Python files it imports, the expert profiles, draft vocabularies and bench fixtures,
the requirements, the licences and the docs. No CUDA libraries and no Python environment are packed.

    python tools/package_release.py --tag v0.3.1 --platform linux-x64 [--root DIR] [--out DIR]
    python tools/package_release.py --tag v0.7.3 --platform windows-x64 --profile h64

Prints the archive's path.
"""
from __future__ import annotations

import argparse
import re
import sys
import tarfile
import zipfile
from pathlib import Path

EXECUTABLES = ("basalt", "basalt-bench", "basalt-vision")
TOOLS = ("tools/tokenizer.py", "tools/model_file.py", "tools/migrations/config_v1_to_v2.py")
FILES = ("requirements.txt", "LICENSE", "THIRD_PARTY_LICENSES", "README.md")
TREES = ("serve", "data/profiles", "data/draft-vocab", "data/bench", "docs")
SKIP_DIRS = {"__pycache__", "tests", "img", "community", "assets"}   # docs/img, docs/community, docs/assets are web-only
SKIP_SUFFIXES = (".pyc",)


def members(root: Path, windows: bool, profile: str = "full") -> list[tuple[Path, str, bool]]:
    """(source, archive path inside the top directory, executable) for every file, in a fixed order."""
    out: list[tuple[Path, str, bool]] = []
    if profile not in ("full", "h64") or (profile == "h64" and not windows):
        raise ValueError("h64 release profile requires Windows")
    executables = ("basalt", "basalt-device") if profile == "h64" else EXECUTABLES
    trees = tuple(t for t in TREES if t != "data/bench") if profile == "h64" else TREES
    for name in executables:
        rel = f"bin/{name}{'.exe' if windows else ''}"
        if not (root / rel).is_file():
            sys.exit(f"package_release: {root / rel} is missing; build first")
        out.append((root / rel, rel, True))
    for rel in FILES + TOOLS:
        if not (root / rel).is_file():
            sys.exit(f"package_release: {root / rel} is missing")
        out.append((root / rel, rel, False))
    for tree in trees:
        base = root / tree
        if not base.is_dir():
            sys.exit(f"package_release: {base} is missing")
        for p in sorted(base.rglob("*")):
            rel_parts = p.relative_to(root).parts
            if not p.is_file() or p.suffix in SKIP_SUFFIXES:
                continue
            # the skip list applies below the tree's own directory, not to the tree itself
            if any(part in SKIP_DIRS for part in p.relative_to(base).parts[:-1]):
                continue
            out.append((p, "/".join(rel_parts), False))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True, help="the release tag, v<major>.<minor>.<patch>")
    ap.add_argument("--platform", required=True,
                    choices=("linux-x64", "linux-arm64", "windows-x64", "windows-arm64"))
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="the built tree")
    ap.add_argument("--out", type=Path, default=Path("dist"))
    ap.add_argument("--profile", choices=("full", "h64"), default="full",
                    help="h64: Windows text server with basalt and basalt-device, without bench/vision binaries")
    a = ap.parse_args()
    if not re.fullmatch(r"v\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?", a.tag):
        sys.exit(f"package_release: tag {a.tag!r} is not of the form v0.3.1")
    cmake_text = (a.root / "CMakeLists.txt").read_text(encoding="utf-8")
    version = re.search(r"project\(basalt VERSION (\S+)", cmake_text)
    if not version or a.tag[1:].split("-")[0] != version.group(1):
        sys.exit(f"package_release: tag {a.tag} does not match the CMakeLists version {version and version.group(1)}")
    windows = a.platform.startswith("windows")
    if a.profile == "h64" and not windows:
        ap.error("--profile h64 requires a Windows platform")
    top = f"basalt-{a.tag}-{a.platform}"
    if a.profile != "full":
        top += f"-{a.profile}"
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / (top + (".zip" if windows else ".tar.gz"))
    files = members(a.root.resolve(), windows, a.profile)
    if windows:
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for src, rel, _ in files:
                z.write(src, f"{top}/{rel}")
    else:
        with tarfile.open(path, "w:gz") as t:
            for src, rel, exe in files:
                info = t.gettarinfo(str(src), f"{top}/{rel}")
                info.uid = info.gid = 0
                info.uname = info.gname = "root"
                info.mode = 0o755 if exe else 0o644
                with open(src, "rb") as f:
                    t.addfile(info, f)
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
