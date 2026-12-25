"""CPU-only release archive contract tests using fake executable files."""
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import package_release as P


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for rel in P.FILES + P.TOOLS:
            self.write(rel)
        for tree in P.TREES:
            self.write(f"{tree}/fixture.txt")
        self.write("serve/server.py")
        self.write("serve/web/index.html")
        self.write("serve/tests/omitted.py")
        self.write("serve/__pycache__/omitted.pyc")
        self.write("bin/basalt.exe")
        self.write("bin/basalt-device.exe")
        self.write("CMakeLists.txt", "project(basalt VERSION 0.7.3 LANGUAGES CXX)")

    def write(self, rel, text="fixture"):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_h64_contents_and_required_device(self):
        files = {r for _, r, _ in P.members(self.root, True, "h64")}
        self.assertIn("bin/basalt.exe", files)
        self.assertIn("bin/basalt-device.exe", files)
        self.assertIn("serve/server.py", files)
        self.assertIn("serve/web/index.html", files)
        self.assertIn("tools/model_file.py", files)
        self.assertIn("data/profiles/fixture.txt", files)
        self.assertFalse(any("bench" in p or "vision.exe" in p or "__pycache__" in p or "/tests/" in p
                             for p in files))
        (self.root / "bin/basalt-device.exe").unlink()
        with self.assertRaisesRegex(SystemExit, "basalt-device.exe.*missing"):
            P.members(self.root, True, "h64")

    def test_default_profile_unchanged(self):
        with self.assertRaisesRegex(SystemExit, "basalt-bench.exe.*missing"):
            P.members(self.root, True)
        self.write("bin/basalt-bench.exe")
        self.write("bin/basalt-vision.exe")
        files = {r for _, r, _ in P.members(self.root, True)}
        self.assertIn("bin/basalt-vision.exe", files)
        self.assertIn("data/bench/fixture.txt", files)
        self.assertNotIn("bin/basalt-device.exe", files)

    def test_windows_archive(self):
        result = subprocess.run([sys.executable, str(Path(P.__file__).resolve()), "--tag", "v0.7.3",
                                 "--platform", "windows-x64", "--profile", "h64", "--root", str(self.root),
                                 "--out", str(self.root / "dist")], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        archive = Path(result.stdout.strip())
        self.assertEqual(archive.name, "basalt-v0.7.3-windows-x64-h64.zip")
        with zipfile.ZipFile(archive) as z:
            self.assertEqual(z.testzip(), None)
            self.assertIn("basalt-v0.7.3-windows-x64-h64/bin/basalt-device.exe", z.namelist())

    def test_linux_h64_refused(self):
        with self.assertRaisesRegex(ValueError, "requires Windows"):
            P.members(self.root, False, "h64")


if __name__ == "__main__":
    unittest.main()
