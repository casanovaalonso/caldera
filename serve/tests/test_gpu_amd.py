"""AMD GPU readings: _AmdSysfs parses util, VRAM, temps, power, clocks and the PCIe link from an amdgpu
sysfs + hwmon tree, exercised against a fake device dir (no GPU needed). The rocm-smi product-name cache
is matched per PCI bus so heterogeneous fleets (iGPU+dGPU) name each card correctly."""
import os
import shutil
import tempfile
import unittest

from serve.util import telemetry
from serve.util.telemetry import _AmdSysfs, _amd_cards, _parse_rocm_smi


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="ascii") as fp:
        fp.write(text)


class AmdSysfs(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self._old_cache = telemetry._ROCM_NAMES_CACHE
        telemetry._ROCM_NAMES_CACHE = None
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
        _write(os.path.join(hwmon, "freq1_input"), "2400000000\n")         # 2400.0 MHz sclk
        _write(os.path.join(hwmon, "freq2_input"), "96000000\n")           # 96.0 MHz mclk

    def tearDown(self):
        self._tmp.cleanup()
        telemetry._ROCM_NAMES_CACHE = self._old_cache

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

    def test_pcie_effective_reports_the_end_to_end_link(self):
        """A card behind a PCIe switch reports the bottleneck up the tree (nvtop-style), not its
        local segment: the min over GPU -> switch-down -> switch-up -> root port wins."""
        g = _AmdSysfs(0, root=self.root)
        g.bus_id = lambda: "0000:08:00.0"
        links = {"0000:08:00.0": (32.0, 16),     # GPU local link to the switch: Gen5
                 "0000:07:00.0": (32.0, 16),     # switch downstream port
                 "0000:06:00.0": (16.0, 16),     # switch upstream port: Gen4 bottleneck
                 "0000:00:03.1": (16.0, 16)}     # chipset root port: Gen4 platform limit
        parents = {"0000:08:00.0": "0000:07:00.0", "0000:07:00.0": "0000:06:00.0",
                   "0000:06:00.0": "0000:00:03.1", "0000:00:03.1": None}
        g._pci_cur_link = lambda addr: links.get(addr, (None, None))
        g._pci_parent = lambda addr: parents.get(addr)
        gen, width = g._pcie_effective()
        self.assertEqual(gen, 4)                                       # min(32,32,16,16) GT/s -> Gen4
        self.assertEqual(width, 16)

    def test_pcie_falls_back_to_local_link_when_not_on_a_pci_bus(self):
        """Off a real PCI bus path (temp dir / VM) the walk yields nothing and read() falls
        back to the card's own local link attributes."""
        g = _AmdSysfs(0, root=self.root)                               # bus_id() = 'device', not a PCI addr
        gen, width = g._pcie_effective()
        self.assertIsNone(gen)
        self.assertIsNone(width)
        r = g.read()
        self.assertEqual(r["pcie_gen"], 5)                             # current_link_speed 32.0 GT/s -> Gen5
        self.assertEqual(r["pcie_width"], 16)

    def test_reads_sm_and_mem_clock_from_hwmon_freq(self):
        g = _AmdSysfs(0, root=self.root)
        r = g.read()
        self.assertEqual(r["sm_clock"], 2400.0)                             # freq1_input Hz -> MHz
        self.assertEqual(r["mem_clock"], 96.0)                              # freq2_input Hz -> MHz

    def test_power_falls_back_to_input_when_average_missing(self):
        hwmon = os.path.join(self.root, "card0", "device", "hwmon", "hwmon1")
        os.remove(os.path.join(hwmon, "power1_average"))
        _write(os.path.join(hwmon, "power1_input"), "10076000\n")           # 10.076 W (newer kernels/APUs)
        g = _AmdSysfs(0, root=self.root)
        r = g.read()
        self.assertAlmostEqual(r["power"], 10.076, places=6)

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
        self.assertIsNone(r["sm_clock"])
        self.assertIsNone(r["mem_clock"])
        self.assertEqual(r["mem_used"], 16366133248)                        # the rest still reads

    def test_a_machine_without_an_amd_card_has_no_reader(self):
        empty = os.path.join(self.root, "no-drm")
        os.makedirs(empty)
        self.assertEqual(_amd_cards(empty), [])
        self.assertFalse(_AmdSysfs(0, root=empty).ok())

    def test_name_matches_the_card_by_bus(self):
        telemetry._ROCM_NAMES_CACHE = {"0000:08:00.0": "AMD Radeon RX 9060 XT",
                                       "0000:07:00.0": "Radeon 680M"}
        g = _AmdSysfs(0, root=self.root)
        g.bus_id = lambda: "0000:08:00.0"
        self.assertEqual(g.name(), "AMD Radeon RX 9060 XT")
        g.bus_id = lambda: "0000:07:00.0"
        self.assertEqual(g.name(), "Radeon 680M")

    def test_name_falls_back_to_device_id_when_bus_unknown(self):
        telemetry._ROCM_NAMES_CACHE = {"0000:08:00.0": "AMD Radeon RX 9060 XT"}
        g = _AmdSysfs(0, root=self.root)
        g.bus_id = lambda: "0000:ff:00.0"                                   # not in the cache
        self.assertEqual(g.name(), "AMD GPU (0x7DFF)")

    def test_name_falls_back_to_device_id_without_rocm_smi(self):
        telemetry._ROCM_NAMES_CACHE = {}                                    # rocm-smi absent/failed
        g = _AmdSysfs(0, root=self.root)
        g.bus_id = lambda: "0000:08:00.0"
        self.assertEqual(g.name(), "AMD GPU (0x7DFF)")


class ParseRocmSmi(unittest.TestCase):
    """_parse_rocm_smi turns `rocm-smi --showproductname --showbus` text into {pci_bus: card_name}."""

    SAMPLE = """\
============================ ROCm System Management Interface ============================
======================================= PCI Bus ID =======================================
GPU[0]\t\t: PCI Bus: 0000:08:00.0
==========================================================================================
GPU[1]\t\t: PCI Bus: 0000:07:00.0
==========================================================================================
====================================== Product Info ======================================
GPU[0]\t\t: Card Series: \t\tAMD Radeon RX 9060 XT
GPU[0]\t\t: Card Model: \t\t0x7590
GPU[1]\t\t: Card Series: \t\tRadeon 680M
==========================================================================================
"""

    def test_maps_each_bus_to_its_own_card(self):
        self.assertEqual(_parse_rocm_smi(self.SAMPLE),
                         {"0000:08:00.0": "AMD Radeon RX 9060 XT", "0000:07:00.0": "Radeon 680M"})

    def test_single_card(self):
        text = "GPU[0]\t\t: PCI Bus: 0000:03:00.0\nGPU[0]\t\t: Card Series: \t\tRadeon RX 7900 XTX\n"
        self.assertEqual(_parse_rocm_smi(text), {"0000:03:00.0": "Radeon RX 7900 XTX"})

    def test_normalizes_uppercase_pci_bus_hex(self):
        text = "GPU[0]\t\t: PCI Bus: 0000:E3:00.0\nGPU[0]\t\t: Card Series: \t\tAMD Radeon AI PRO R9700\n"
        self.assertEqual(_parse_rocm_smi(text), {"0000:e3:00.0": "AMD Radeon AI PRO R9700"})

    def test_empty_or_junk_yields_nothing(self):
        self.assertEqual(_parse_rocm_smi(""), {})
        self.assertEqual(_parse_rocm_smi("WARNING: deprecated\nno gpu lines here\n"), {})


if __name__ == "__main__":
    unittest.main()
