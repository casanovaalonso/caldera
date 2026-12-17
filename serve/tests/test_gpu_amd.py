"""AMD GPU readings: _AmdSysfs parses util, VRAM, temps, power and the PCIe link from an amdgpu
sysfs + hwmon tree, exercised against a fake device dir (no GPU needed)."""
import os
import shutil
import tempfile
import unittest

from serve.util.telemetry import _AmdSysfs, _amd_cards


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="ascii") as fp:
        fp.write(text)


class AmdSysfs(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        dev = os.path.join(self.root, "card0", "device")
        _write(os.path.join(dev, "vendor"), "0x1002\n")                    # AMD's PCI vendor id
        _write(os.path.join(dev, "device"), "0x7DFF\n")
        _write(os.path.join(dev, "gpu_busy_percent"), "42\n")
        _write(os.path.join(dev, "mem_info_vram_used"), "16366133248\n")
        _write(os.path.join(dev, "mem_info_vram_total"), "17095983104\n")
        _write(os.path.join(dev, "current_link_speed"), "32.0 GT/s PCIe\n")
        _write(os.path.join(dev, "max_link_speed"), "32.0 GT/s PCIe\n")
        _write(os.path.join(dev, "current_link_width"), "16\n")
        hwmon = os.path.join(dev, "hwmon", "hwmon1")
        _write(os.path.join(hwmon, "temp1_input"), "50000\n")              # 50.0 °C
        _write(os.path.join(hwmon, "power1_average"), "125000000\n")       # 125.0 W
        _write(os.path.join(hwmon, "power1_cap"), "182000000\n")           # 182.0 W

    def tearDown(self):
        self._tmp.cleanup()

    def test_only_amd_cards_are_listed(self):
        _write(os.path.join(self.root, "card1", "device", "vendor"), "0x1001\n")   # not AMD
        cards = _amd_cards(self.root)
        self.assertEqual(len(cards), 1)
        self.assertTrue(cards[0].endswith(os.path.join("card0", "device")))

    def test_reads_util_vram_temp_power_and_pcie(self):
        g = _AmdSysfs(0, root=self.root)
        self.assertTrue(g.ok())
        r = g.read()
        self.assertEqual(r["util"], 42)
        self.assertEqual(r["mem_used"], 16366133248)
        self.assertEqual(r["mem_total"], 17095983104)
        self.assertEqual(r["temp"], 50.0)
        self.assertEqual(r["power"], 125.0)
        self.assertEqual(r["power_limit"], 182.0)
        self.assertEqual(r["pcie_gen"], 5)                                  # 32.0 GT/s -> PCIe gen 5
        self.assertEqual(r["pcie_gen_max"], 5)
        self.assertEqual(r["pcie_width"], 16)

    def test_unreadable_values_are_none_and_never_raise(self):
        os.remove(os.path.join(self.root, "card0", "device", "gpu_busy_percent"))
        shutil.rmtree(os.path.join(self.root, "card0", "device", "hwmon"))  # no hwmon at all
        g = _AmdSysfs(0, root=self.root)
        self.assertTrue(g.ok())
        r = g.read()
        self.assertIsNone(r["util"])
        self.assertIsNone(r["temp"])
        self.assertIsNone(r["power"])
        self.assertIsNone(r["power_limit"])
        self.assertEqual(r["mem_used"], 16366133248)                        # the rest still reads

    def test_a_machine_without_an_amd_card_has_no_reader(self):
        empty = os.path.join(self.root, "no-drm")
        os.makedirs(empty)
        self.assertEqual(_amd_cards(empty), [])
        self.assertFalse(_AmdSysfs(0, root=empty).ok())


if __name__ == "__main__":
    unittest.main()