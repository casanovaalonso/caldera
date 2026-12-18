"""Hardware readings for GET /metrics, sampled once a second on a background thread.

GPU readings come from NVML through ctypes (NVIDIA) or the amdgpu sysfs (AMD); CPU, RAM and disk from psutil,
falling back to /proc (no disk rate). Unreadable values are None and never stop the server.
"""
from __future__ import annotations

import collections
import ctypes
import os
import platform
import shutil
import subprocess
import sys
import threading
import time

HISTORY = 60


# ------------------------------------------------------------------------------------------------ NVML
_nvml_lock = threading.Lock()
_nvml_lib = None
_nvml_ready = False


def _load_nvml():
    """Load and initialize the NVML shared library once per process; None when unavailable."""
    global _nvml_lib, _nvml_ready
    with _nvml_lock:
        if _nvml_ready:
            return _nvml_lib
        names = ["libnvidia-ml.so.1", "libnvidia-ml.so"]
        if sys.platform == "win32":
            # Windows ships NVML as nvml.dll (System32); the .so names never load there, which left
            # /metrics with an empty gpus list and the dashboard showing "No GPU readings".
            names = ["nvml.dll"]
            nvml_dll = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "System32", "nvml.dll")
            if os.path.exists(nvml_dll):
                names.insert(0, nvml_dll)
        lib = None
        for n in names:
            try:
                lib = ctypes.CDLL(n)
                break
            except OSError:
                continue
        if lib is None:
            _nvml_ready = True
            return None
        try:
            init = getattr(lib, "nvmlInit_v2", None) or lib.nvmlInit
            if init() != 0:
                return None                             # transient init failure: may retry later
        except (AttributeError, OSError):
            _nvml_ready = True
            return None
        _nvml_lib = lib
        _nvml_ready = True
        return lib


class _Nvml:
    class Util(ctypes.Structure):
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    class Mem(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    class MemV2(ctypes.Structure):
        _fields_ = [("version", ctypes.c_uint), ("total", ctypes.c_ulonglong), ("reserved", ctypes.c_ulonglong),
                    ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    def __init__(self, index=0):
        self.lib = _load_nvml()
        self.dev = None
        if self.lib is None:
            return
        try:
            h = ctypes.c_void_p()
            get = getattr(self.lib, "nvmlDeviceGetHandleByIndex_v2", None) or self.lib.nvmlDeviceGetHandleByIndex
            if get(ctypes.c_uint(index), ctypes.byref(h)) != 0:
                self.lib = None
                return
            self.dev = h
        except (AttributeError, OSError):
            self.lib = None

    class Pci(ctypes.Structure):
        _fields_ = [("bus_id_legacy", ctypes.c_char * 16), ("domain", ctypes.c_uint), ("bus", ctypes.c_uint),
                    ("device", ctypes.c_uint), ("pci_device_id", ctypes.c_uint), ("pci_subsystem_id", ctypes.c_uint),
                    ("bus_id", ctypes.c_char * 32)]

    def ok(self):
        return self.lib is not None and self.dev is not None

    def bus_id(self):
        """The card's PCI address as "domain:bus:device.0" in hex, what the engine's facts name it by."""
        p = self.Pci()
        try:
            fn = getattr(self.lib, "nvmlDeviceGetPciInfo_v3", None) or self.lib.nvmlDeviceGetPciInfo
            if fn(self.dev, ctypes.byref(p)) == 0:
                return f"{p.domain:04x}:{p.bus:02x}:{p.device:02x}.0"
        except (AttributeError, OSError):
            pass
        return None

    def _ull(self, fn, *args):
        v = ctypes.c_ulonglong()
        try:
            return v.value if getattr(self.lib, fn)(self.dev, *args, ctypes.byref(v)) == 0 else None
        except (AttributeError, OSError):
            return None

    def throttle(self):
        """Why the clocks are held down now, in words ("" when nothing holds them; None when NVML cannot say)."""
        bits = self._ull("nvmlDeviceGetCurrentClocksEventReasons")
        if bits is None:
            bits = self._ull("nvmlDeviceGetCurrentClocksThrottleReasons")
        if bits is None:
            return None
        return ", ".join(name for bit, name in THROTTLE_REASONS if bits & bit)

    def _uint(self, fn, *args):
        v = ctypes.c_uint()
        try:
            return v.value if getattr(self.lib, fn)(self.dev, *args, ctypes.byref(v)) == 0 else None
        except (AttributeError, OSError):
            return None

    def name(self):
        buf = ctypes.create_string_buffer(96)
        try:
            if self.lib.nvmlDeviceGetName(self.dev, buf, ctypes.c_uint(96)) == 0:
                return buf.value.decode(errors="replace")
        except (AttributeError, OSError):
            pass
        return None

    def driver_version(self):
        buf = ctypes.create_string_buffer(96)
        try:
            if self.lib.nvmlSystemGetDriverVersion(buf, ctypes.c_uint(96)) == 0:
                return buf.value.decode(errors="replace")
        except (AttributeError, OSError):
            pass
        return None

    def cuda_version(self):
        """The newest CUDA the driver supports, as "13.3"."""
        v = ctypes.c_int()
        for fn in ("nvmlSystemGetCudaDriverVersion_v2", "nvmlSystemGetCudaDriverVersion"):
            try:
                if getattr(self.lib, fn)(ctypes.byref(v)) == 0:
                    return f"{v.value // 1000}.{v.value % 1000 // 10}"
            except (AttributeError, OSError):
                continue
        return None

    def read(self):
        out = {}
        u = self.Util()
        try:
            if self.lib.nvmlDeviceGetUtilizationRates(self.dev, ctypes.byref(u)) == 0:
                out["util"] = u.gpu
        except (AttributeError, OSError):
            pass
        mem_ok = False
        fn_v2 = getattr(self.lib, "nvmlDeviceGetMemoryInfo_v2", None)
        if fn_v2 is not None:
            m2 = self.MemV2(version=ctypes.sizeof(self.MemV2) | (2 << 24))
            try:
                if fn_v2(self.dev, ctypes.byref(m2)) == 0:
                    out["mem_used"], out["mem_total"] = m2.used, m2.total
                    mem_ok = True
            except (AttributeError, OSError):
                pass
        if not mem_ok:
            m = self.Mem()
            try:
                if self.lib.nvmlDeviceGetMemoryInfo(self.dev, ctypes.byref(m)) == 0:
                    out["mem_used"], out["mem_total"] = m.used, m.total
            except (AttributeError, OSError):
                pass
        out["temp"] = self._uint("nvmlDeviceGetTemperature", ctypes.c_uint(0))          # NVML_TEMPERATURE_GPU
        mw = self._uint("nvmlDeviceGetPowerUsage")
        out["power"] = mw / 1000.0 if mw is not None else None
        lim = self._uint("nvmlDeviceGetEnforcedPowerLimit")
        out["power_limit"] = lim / 1000.0 if lim is not None else None
        out["pcie_gen"] = self._uint("nvmlDeviceGetCurrPcieLinkGeneration")        # drops at idle
        out["pcie_gen_max"] = self._uint("nvmlDeviceGetMaxPcieLinkGeneration")
        out["pcie_width"] = self._uint("nvmlDeviceGetCurrPcieLinkWidth")
        rx = self._uint("nvmlDeviceGetPcieThroughput", ctypes.c_uint(1))                 # NVML_PCIE_UTIL_RX_BYTES, KB/s
        tx = self._uint("nvmlDeviceGetPcieThroughput", ctypes.c_uint(0))
        out["pcie_rx_mb"] = rx / 1024.0 if rx is not None else None
        out["pcie_tx_mb"] = tx / 1024.0 if tx is not None else None
        out["sm_clock"] = self._uint("nvmlDeviceGetClockInfo", ctypes.c_uint(1))           # NVML_CLOCK_SM, MHz
        out["mem_clock"] = self._uint("nvmlDeviceGetClockInfo", ctypes.c_uint(2))          # NVML_CLOCK_MEM
        out["throttle"] = self.throttle()
        return out


# NVML's clock event reasons that hold the clocks down (an idle card's low clocks and a set application clock are not)
THROTTLE_REASONS = ((0x4, "power cap"), (0x8, "hardware slowdown"), (0x10, "sync boost"), (0x20, "thermal"),
                    (0x40, "hardware thermal"), (0x80, "power brake"))


# ------------------------------------------------------------------------------------------------ AMD sysfs
# Caldera runs on AMD where NVML does not exist; the amdgpu driver exposes what the Hardware tab needs
# through sysfs (utilization, VRAM) and hwmon (temps, power, clocks). PCIe throughput and throttle reasons
# are not exposed there, so they stay None and the dashboard shows them as unavailable.

def _amd_cards(root="/sys/class/drm"):
    """AMD GPUs as DRM device dirs, in PCI-address order (the order rocm-smi numbers a homogeneous fleet)."""
    out = []
    base = root
    try:
        entries = os.listdir(base)
    except OSError:
        return out
    for name in entries:
        if not (name.startswith("card") and name[4:].isdigit()):
            continue
        dev = os.path.join(base, name, "device")
        try:
            with open(os.path.join(dev, "vendor"), encoding="ascii") as fp:
                if fp.read().strip() != "0x1002":
                    continue
        except OSError:
            continue
        out.append((os.path.basename(os.path.realpath(dev)), dev))
    out.sort()
    return [dev for _, dev in out]


# rocm-smi product names, run once and cached: {pci_bus: card_name}. Heterogeneous fleets (iGPU+dGPU) list
# several GPU[N] blocks, so each name is matched to its own bus instead of grabbing the first one.
_ROCM_NAMES_CACHE = None


def _parse_rocm_smi(text):
    """{pci_bus: card_name} from `rocm-smi --showproductname --showbus` output. Pure; no subprocess."""
    bus_of, name_of = {}, {}
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("GPU[") or "]" not in s:
            continue
        idx = s[s.index("[") + 1:s.index("]")]
        if "PCI Bus:" in s:
            bus_of[idx] = s.split("PCI Bus:", 1)[1].strip().lower()
        elif "Card Series:" in s:
            name_of[idx] = s.split("Card Series:", 1)[1].strip()
    return {bus_of[i]: name_of[i] for i in bus_of if i in name_of}


def _rocm_smi_names():
    """The cached {pci_bus: card_name}; empty when rocm-smi is absent or fails."""
    global _ROCM_NAMES_CACHE
    if _ROCM_NAMES_CACHE is not None:
        return _ROCM_NAMES_CACHE
    cache = {}
    exe = shutil.which("rocm-smi") or "/opt/rocm/bin/rocm-smi"
    try:
        r = subprocess.run([exe, "--showproductname", "--showbus"], capture_output=True, text=True, timeout=10)
        cache = _parse_rocm_smi(r.stdout)
    except (OSError, subprocess.SubprocessError):
        pass
    _ROCM_NAMES_CACHE = cache
    return cache


class _AmdSysfs:
    """GPU readings from the amdgpu sysfs + hwmon. Same surface as _Nvml: ok(), read(), name(), bus_id().
    Unreadable values are None and never raise; `index` picks the index-th AMD card."""

    _PCIE_GEN = {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5, 64.0: 6}   # link GT/s → PCIe generation

    def __init__(self, index=0, root="/sys/class/drm"):
        self.dev = self.hwmon = None
        cards = _amd_cards(root)
        if 0 <= index < len(cards):
            self.dev = cards[index]
            try:
                # device/hwmon/hwmon<N>/ — pick the first hwmon<N> under the card's hwmon dir
                for h in sorted(os.listdir(os.path.join(self.dev, "hwmon"))):
                    if h.startswith("hwmon"):
                        self.hwmon = os.path.join(self.dev, "hwmon", h)
                        break
            except OSError:
                pass

    def ok(self):
        return self.dev is not None

    def _read(self, path, scale=1, cast=int):
        try:
            with open(path, encoding="ascii") as fp:
                return cast(fp.read().strip()) * scale
        except (OSError, ValueError):
            return None

    def _gts(self, path):
        """'32.0 GT/s PCIe' → 32.0 (the link speed in GT/s); None when missing or unreadable."""
        try:
            with open(path, encoding="ascii") as fp:
                return float(fp.read().split()[0])
        except (OSError, ValueError, IndexError):
            return None

    def _gen(self, path):
        """'32.0 GT/s PCIe' → 5; None when the file is missing or unreadable."""
        return self._PCIE_GEN.get(self._gts(path))

    @staticmethod
    def _is_pci_addr(name):
        """True for a PCI device address like '0000:08:00.0' (domain:bus:device.function)."""
        return bool(name) and len(name) == 12 and name.count(":") == 2 and name.count(".") == 1

    def _pci_cur_link(self, addr):
        """(link speed in GT/s, lane width) for one PCI address from sysfs; (None, None) if unreadable."""
        d = f"/sys/bus/pci/devices/{addr}"
        return self._gts(os.path.join(d, "current_link_speed")), self._read(os.path.join(d, "current_link_width"))

    def _pci_parent(self, addr):
        """The parent PCI address (bridge / root port) one level up the sysfs tree, or None."""
        try:
            nxt = os.path.basename(os.path.realpath(f"/sys/bus/pci/devices/{addr}/.."))
        except OSError:
            return None
        return nxt if self._is_pci_addr(nxt) else None

    def _pcie_effective(self):
        """The PCIe link the card actually runs at, end-to-end.

        Walks up the sysfs PCI tree (card -> bridges -> root port) keeping the minimum current
        link speed and width, so a card behind a PCIe switch or seated in a slower slot reports
        its real negotiated link (the bottleneck to the host) instead of its local segment or
        its theoretical maximum. Returns (gen, width); (None, None) when it cannot be determined.
        """
        addr = self.bus_id()
        if not self._is_pci_addr(addr):
            return None, None
        min_gts = min_width = None
        seen = set()
        while addr and addr not in seen:
            seen.add(addr)
            g, w = self._pci_cur_link(addr)
            if g is not None:
                min_gts = g if min_gts is None else min(min_gts, g)
            if w is not None:
                min_width = w if min_width is None else min(min_width, w)
            addr = self._pci_parent(addr)
        return (self._PCIE_GEN.get(min_gts) if min_gts is not None else None), min_width

    def bus_id(self):
        """The card's PCI address ('0000:08:00.0'), what the engine's facts name it by."""
        try:
            return os.path.basename(os.path.realpath(self.dev))
        except OSError:
            return None

    def name(self):
        """The marketing name for THIS card's bus (rocm-smi cached once); the PCI device ID as fallback.
        Matching by bus keeps heterogeneous fleets (iGPU+dGPU) from all reporting the first card's name."""
        bus = self.bus_id()
        if bus:
            names = _rocm_smi_names()
            key = bus.lower()
            if key in names:
                return names[key]

        try:
            with open(os.path.join(self.dev, "device"), encoding="ascii") as fp:
                return f"AMD GPU ({fp.read().strip()})"
        except OSError:
            return "AMD GPU"

    def read(self):
        d = self.dev
        eff_gen, eff_width = self._pcie_effective()                      # real negotiated link, end-to-end
        if eff_gen is None:
            eff_gen = self._gen(os.path.join(d, "current_link_speed"))    # fall back to the card's local link
        if eff_width is None:
            eff_width = self._read(os.path.join(d, "current_link_width"))
        out = {"util": self._read(os.path.join(d, "gpu_busy_percent")),
               "mem_used": self._read(os.path.join(d, "mem_info_vram_used")),
               "mem_total": self._read(os.path.join(d, "mem_info_vram_total")),
               "pcie_gen": eff_gen,
               "pcie_gen_max": self._gen(os.path.join(d, "max_link_speed")),
               "pcie_width": eff_width,
               "temp": None, "power": None, "power_limit": None,
               "sm_clock": None, "mem_clock": None}     # filled below when hwmon is present
        if self.hwmon:
            out["temp"] = self._read(os.path.join(self.hwmon, "temp1_input"), 0.001, float)        # m°C → °C (edge)
            power = self._read(os.path.join(self.hwmon, "power1_average"), 1e-6, float)            # µW → W
            if power is None:
                power = self._read(os.path.join(self.hwmon, "power1_input"), 1e-6, float)          # newer kernels/APUs: input only
            out["power"] = power
            out["power_limit"] = self._read(os.path.join(self.hwmon, "power1_cap"), 1e-6, float)
            out["sm_clock"] = self._read(os.path.join(self.hwmon, "freq1_input"), 1e-6, float)     # sclk Hz → MHz
            out["mem_clock"] = self._read(os.path.join(self.hwmon, "freq2_input"), 1e-6, float)    # mclk Hz → MHz
        # pcie_rx_mb, pcie_tx_mb, throttle: not exposed by sysfs (reported as None)
        return out


def gpu_reader(index=0):
    """The card's readings: NVML on NVIDIA, the amdgpu sysfs on AMD."""
    g = _Nvml(index)
    return g if g.ok() else _AmdSysfs(index)


# ------------------------------------------------------------------------------------------------ CPU / RAM
def _cpu_name():
    if os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fp:
                for line in fp:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or None


class _CpuRamFallback:
    """CPU load and RAM without psutil."""

    def __init__(self):
        self.prev = self._times()

    def _times(self):
        try:
            with open("/proc/stat", encoding="ascii", errors="replace") as fp:
                f = [int(x) for x in fp.readline().split()[1:]]
            return f[3] + f[4], sum(f)
        except (OSError, ValueError, IndexError):
            return None

    def cpu(self):
        cur = self._times()
        prev, self.prev = self.prev, cur
        if not cur or not prev or cur[1] == prev[1]:
            return None
        return max(0.0, min(100.0, 100.0 * (1 - (cur[0] - prev[0]) / (cur[1] - prev[1]))))

    @staticmethod
    def ram():
        try:
            with open("/proc/meminfo", encoding="ascii", errors="replace") as fp:
                info = dict(line.split(":", 1) for line in fp if ":" in line)
            total = int(info["MemTotal"].split()[0]) * 1024
            avail = int(info["MemAvailable"].split()[0]) * 1024
            return total - avail, total
        except (OSError, KeyError, ValueError, IndexError):
            return None, None


# ------------------------------------------------------------------------------------------------ the sampler
GPU_KEYS = ("util", "mem_used", "mem_total", "temp", "power", "power_limit", "pcie_gen", "pcie_gen_max", "pcie_width",
            "pcie_rx_mb", "pcie_tx_mb", "sm_clock", "mem_clock", "throttle")
SERIES = ("tok_s", "prefill_tok_s_mean", "disk_read_mb")      # series kept as history
GPU_SERIES = ("util", "power", "temp", "mem_used", "pcie_rx_mb", "pcie_tx_mb")     # per-card series kept as history


def _r2(v):
    return round(v, 2) if isinstance(v, float) else v


class Telemetry:
    def __init__(self, extra=None, gpu_indices=None, gpu_factory=gpu_reader):
        """`extra()` returns the server's own speeds, recorded each second. `gpu_indices`: the engine's cards
        (NVML numbering); `gpu_factory(index)` returns a reader with ok(), read(), name() and optionally
        driver_version(), cuda_version()."""
        self.extra = extra
        self.lock = threading.Lock()
        self.now: dict = {"gpus": [], "cpu": None, "cpu_cores": None, "ram_used": None, "ram_total": None, "ram_cached": None,
                          "disk_read_mb": None}       # a sample's keys, before the first sample
        self.hist = {k: collections.deque(maxlen=HISTORY) for k in SERIES}
        self.slot_hist = collections.deque(maxlen=HISTORY)     # per sample: each slot's tok/s
        self.gpus = [(i, g) for i, g in ((i, gpu_factory(i)) for i in dict.fromkeys(gpu_indices or [0])) if g.ok()]
        self.gpu_hist = {i: {k: collections.deque(maxlen=HISTORY) for k in GPU_SERIES} for i, _ in self.gpus}
        try:
            import psutil  # noqa: F401
            self.ps = sys.modules["psutil"]
        except ImportError:
            self.ps = None
        self.fallback = _CpuRamFallback()
        first = self.gpus[0][1] if self.gpus else None
        self.static = {
            "gpus": [{"index": i, "name": g.name(), "bus": g.bus_id() if hasattr(g, "bus_id") else None}
                     for i, g in self.gpus],
            "cpu_name": _cpu_name(),
            "cores": (self.ps.cpu_count(logical=False) if self.ps else None) or None,
            "threads": os.cpu_count(),
            "driver": first.driver_version() if hasattr(first, "driver_version") else None,
            "cuda": first.cuda_version() if hasattr(first, "cuda_version") else None,
        }
        self._disk_prev = None
        self._stopped = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self) -> None:
        """End the sampling thread; the readings taken so far stay readable."""
        self._stopped.set()

    def stopped(self) -> bool:
        return self._stopped.is_set()

    def _disk(self):
        """Disk read MB/s since the last call; None without psutil or on the first call."""
        if not self.ps:
            return None
        try:
            c = self.ps.disk_io_counters()
        except (OSError, RuntimeError):
            return None
        if c is None:
            return None
        t = time.monotonic()
        prev, self._disk_prev = self._disk_prev, (t, c.read_bytes)
        if prev is None or t <= prev[0]:
            return None
        return max(0.0, (c.read_bytes - prev[1]) / (t - prev[0]) / 2**20)

    def sample(self):
        s = {"gpus": []}
        for i, g in self.gpus:
            try:
                r = g.read()
            except Exception:  # noqa: BLE001 - telemetry must never take the server down
                r = {}
            s["gpus"].append({"index": i, **{k: r.get(k) for k in GPU_KEYS}})
        s["cpu"] = s["ram_used"] = s["ram_total"] = None
        s["cpu_cores"] = s["ram_cached"] = None
        if self.ps:
            try:
                s["cpu"] = self.ps.cpu_percent(interval=None)
                s["cpu_cores"] = self.ps.cpu_percent(interval=None, percpu=True)    # by logical processor
                vm = self.ps.virtual_memory()
                s["ram_used"], s["ram_total"] = vm.total - vm.available, vm.total
                s["ram_cached"] = getattr(vm, "cached", None)                         # the page cache (Linux)
            except (OSError, RuntimeError):
                pass
        else:
            s["cpu"] = self.fallback.cpu()
            s["ram_used"], s["ram_total"] = self.fallback.ram()
        s["disk_read_mb"] = self._disk()
        if self.extra:
            try:
                s.update(self.extra())
            except Exception:  # noqa: BLE001
                pass
        return s

    def record(self, s: dict) -> None:
        """Make sample `s` the current reading and add it to the history."""
        with self.lock:
            self.now = s
            for k in SERIES:
                self.hist[k].append(_r2(s.get(k)))
            if "slot_tok_s" in s:
                self.slot_hist.append([_r2(v) for v in s.get("slot_tok_s") or []])
            for g in s["gpus"]:
                h = self.gpu_hist.get(g["index"])
                if h:
                    for k in GPU_SERIES:
                        h[k].append(_r2(g.get(k)))

    def _loop(self):
        while not self._stopped.is_set():
            self.record(self.sample())
            self._stopped.wait(1.0)

    def snapshot(self):
        with self.lock:
            now = {k: v for k, v in self.now.items() if k not in SERIES and k != "slot_tok_s"}
            now["disk_read_mb"] = self.now.get("disk_read_mb")
            hist = {k: list(v) for k, v in self.hist.items()}
            now["disk_hist"] = hist.pop("disk_read_mb")             # the read rate's last 60 s, beside its reading
            # one series per slot, oldest first; a sample from before a slot existed is None
            n = max((len(x) for x in self.slot_hist), default=0)
            hist["slot_tok_s"] = [[x[j] if j < len(x) else None for x in self.slot_hist] for j in range(n)]
            hist["gpus"] = [{"index": i, **{k: list(v) for k, v in h.items()}} for i, h in self.gpu_hist.items()]
            return {"now": now, "history": hist, "static": dict(self.static)}
