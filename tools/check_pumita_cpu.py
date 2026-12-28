"""Run CPU converter checks, optionally with --pumita PATH for Nano integration.

Install requirements-pumita-cpu.lock in an isolated Python 3.12 Windows x64
environment first. PATH is a checkout containing src/pumita.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pumita", type=Path, help="Pumita checkout root")
    parser.add_argument("--integration-only", action="store_true", help="Run only the Pumita-dependent suite")
    parser.add_argument("--ruff-exe", type=Path, help="Use an existing Ruff executable")
    args = parser.parse_args()
    if args.integration_only and not args.pumita:
        parser.error("--integration-only requires --pumita")
    source = args.pumita.resolve() / "src" if args.pumita else None
    if source and not (source / "pumita/adapters/mistral5_nano/__init__.py").is_file():
        parser.error("--pumita must contain src/pumita/adapters/mistral5_nano")
    env = os.environ.copy()
    paths = [ROOT / "tools", ROOT / "tools/convert"]
    if source:
        paths.insert(0, source)
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    ruff = [str(args.ruff_exe.resolve())] if args.ruff_exe else [sys.executable, "-m", "ruff"]
    files = [
        "pumita_moe", "trellis_h64", "trellis_h64_mixed", "mistral5_nano", "mistral5_formats",
        "mistral5_tokenizer", "test_pumita_moe", "test_trellis_h64", "test_trellis_h64_mixed",
        "test_mistral5_nano", "test_mistral5_formats", "test_mistral5_tokenizer",
    ]
    checks = [
        [sys.executable, "-m", "pip", "check"],
        ruff + ["check", "--no-cache", "--select", "F"]
        + [f"tools/convert/{name}.py" for name in files]
        + ["tools/package_release.py", "tools/test_package_release.py", "tools/check_pumita_cpu.py"],
    ]
    independent = (
        ("tools/convert", "test_pumita_moe.py"),
        ("tools/convert", "test_trellis_h64*.py"),
        ("tools/convert", "test_mistral5_formats.py"),
        ("tools/convert", "test_mistral5_tokenizer.py"),
        ("tools", "test_package_release.py"),
    )
    suites = [] if args.integration_only else list(independent)
    if source:
        suites.append(("tools/convert", "test_mistral5_nano.py"))
        suites.append(("tools/convert", "test_pumita_publication.py"))
        checks[1].append("tools/convert/test_pumita_publication.py")
    for folder, pattern in suites:
        checks.append([sys.executable, "-m", "unittest", "discover", "-s", folder, "-p", pattern, "-v"])
    for command in checks:
        print("+", subprocess.list2cmdline(command), flush=True)
        subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
