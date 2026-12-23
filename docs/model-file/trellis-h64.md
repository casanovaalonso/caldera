# Circular Trellis H64 on HIP

This fork has a test-only decoder and a fused matrix-vector product for
[the circular encoder](https://github.com/casanovaalonso/quantizame-esta/blob/82e3c39/experiments/trellis_hip/QUALITY.md).
Its CPU oracle follows [study_decode.cpp](https://github.com/casanovaalonso/quantizame-esta/blob/82e3c39/experiments/trellis_hip/study_decode.cpp).
The serving engine still reads the existing Qwen4 STQ PAIR1 packs. There
is no H64 pack loader or serving dispatch yet.

## Block contract

Each row holds `width / 64` blocks of 18 bytes (2.25 bits per weight).
The first two bytes encode one strictly positive finite little-endian FP16
scale. The other 16 bytes hold 64 two-bit symbols, least significant pair
first in each byte. Initialize the state with symbols 59 through 63 in
order. Shift left two bits, append the next symbol, and mask to 12 bits
before indexing the 4,096 FP32 levels. The first five lookups depend on
the end of the same block. Resetting the state to zero silently changes
the weights.

Round each scaled coefficient to FP32 before an unnormalized FP64
Walsh-Hadamard transform. For element `j` in block `b`, write column
`j * (width / 64) + b`. Multiply by 1/8 and apply the deterministic
sign in [unrotate](../../src/kernels/hip/trellis_h64/circular.hip).
The fused product rounds each weight to FP32 and accumulates the dot
product in FP64. Callers must supply the encoder table, clear the device
error flag and check it after synchronization. Discard all outputs if set.

## Reproduce the checks

Use a Windows x64 Visual Studio developer shell with Ninja and HIP.
Select the Radeon device with `HIP_VISIBLE_DEVICES` if necessary.
The commands below used HIP SDK 6.4 with Clang 20. The warp-sync define
enables primitives needed by Caldera's existing runtime on this SDK.
Caldera targets SDK 7.x. These checks cover only the targets listed here.

```powershell
$env:PATH = "$env:HIP_PATH\bin;$env:PATH"
$env:HIPCXX = "$env:HIP_PATH\bin\clang++.exe"
cmake -S . -B build-h64 -G Ninja -DBASALT_BACKEND=HIP -DBASALT_MODELS=all -DBASALT_HIP_ARCHES=gfx1201 -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release "-DCMAKE_PREFIX_PATH=$env:HIP_PATH" -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_HIP_FLAGS=-DHIP_ENABLE_WARP_SYNC_BUILTINS
cmake --build build-h64 --target trellis_h64_parity stq_pair1_parity basalt-device
.\bin\basalt-device.exe --list-devices
ctest --test-dir build-h64 -R "trellis_h64_parity|stq_pair1_parity" -V
```

CTest uses deterministic synthetic blocks and levels. For the actual
encoder levels, save the [pinned reader patch](https://raw.githubusercontent.com/casanovaalonso/quantizame-esta/82e3c39d42a384c8b135d5433f9ddc839f9af655/results/trellis-amd/trellis2-decode.patch)
as `trellis2-decode.patch` and run the following with Python 3.9+.

```powershell
@'
from pathlib import Path
import hashlib, struct, sys
patch = Path(sys.argv[1]).read_text(encoding="utf-8")
section = patch.split("+++ b/ggml/src/trellis2-table.inc\n", 1)[1].split("\ndiff --git ", 1)[0]
values = [float(x.strip().removesuffix("f")) for line in section.splitlines()
          if line.startswith("+    ") for x in line[1:].split(",") if x.strip()]
data = struct.pack("<4096f", *values)
if hashlib.sha256(data).hexdigest() != "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f":
    raise ValueError("unexpected level table")
Path(sys.argv[2]).write_bytes(data)
'@ | python - trellis2-decode.patch levels.f32le
if ($LASTEXITCODE) { throw 'Level table verification failed' }
.\build-h64\trellis_h64_parity.exe levels.f32le --bench
```

## Observations on Radeon RX 9070 XT

At Caldera base `9d1e9cf`, the existing CPU STQ PAIR1 test reported zero
failures. The HIP H64 test matched the serial FP32 weights bit for bit
for both tables across 6,295,488 values per table. This includes 65,536
rows of width 64 to exercise grid reuse and seven rows of width 576 to
exercise uneven wave workloads. Invalid dimensions and invalid FP16
scales are tested separately. The GEMV acceptance bound is
`abs(error) <= 1e-7 + 1e-7 * abs(reference)`.

The following single run used synthetic packed weights with the real
levels. Each timing is a HIP event mean over 200 calls after 20 warmups
on resident buffers. Payload GB/s counts packed bytes once per call.
Cache hits and output traffic make this unsuitable as a DRAM measurement.

| Qwen4 geometry (rows × columns) | Decode µs | GEMV µs | GEMV payload GB/s | Max relative GEMV error |
|---|---:|---:|---:|---:|
| Down, 2048 × 512 | 79.363 | 92.873 | 3.175 | 5.70e-8 |
| Gate or up, 512 × 2048 | 59.805 | 61.642 | 4.784 | 5.91e-8 |

## Integration gates

1. Give circular H64 its own format identifier and pin the table hash.
   Reject wrong lengths, reset-state blocks marked as a different codec,
   incompatible scales and unknown layouts before dispatch. PAIR1 and
   circular H64 use different coding units and transforms.
2. Replay one complete routed layer with the same expert IDs, activation
   vectors and router weights on CPU and GPU. Cover both resident and
   host-tier experts before enabling either in the serving engine.
3. Validate full-model loading and generation, then run paired BF16 quality
   and alternating throughput measurements with identical expert placement.
   Neither model quality nor comparative inference speed follows from these
   kernel tests.
