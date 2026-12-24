# Circular Trellis H64 on HIP

This fork reads uniform circular H64 banks and experimental mixed H64
and Q4_K banks of routed Qwen4-35B-A3B experts. The build requires an
explicit table. Regular STQ packs still
select PAIR1. Use a single Radeon with CPU and GPU expert tiers.
Peer and split placement are rejected for H64.

The [full-model pilot](trellis-h64-decode.md#full-model-pilot-on-rx-9070-xt)
measured 98.32 tokens/s with fused decode and 15.60 with the original
reader on the same RX 9070 XT and H64 pack. Greedy continuations differed
on three of four prompts. The pilot cannot establish equivalent quality.

The converter needs previously encoded expert banks. It does not quantize
a model or recover BF16 weights from STQ.

## Build and test

Fresh builds default to `BASALT_H64_DECODE=AUTO`. This selects fused
FP32 decode (4) for HIP builds targeting only `gfx1201` with the H64
table, and the reference (0) otherwise. To switch an existing build,
add `-DBASALT_H64_DECODE=AUTO` when reconfiguring and rebuild. Set
`-DBASALT_H64_DECODE=0` to reproduce the original reader or
`-DBASALT_H64_DECODE=1` for the bitwise-matching extraction path.

Use an x64 Visual Studio developer shell with Ninja, Python 3.12, NumPy
and HIP. These commands target gfx1201. Set `HIP_VISIBLE_DEVICES` if
the discrete Radeon is not device zero. Select the Python interpreter
that has NumPy installed.

Save the [pinned reader patch](https://raw.githubusercontent.com/casanovaalonso/quantizame-esta/82e3c39d42a384c8b135d5433f9ddc839f9af655/results/trellis-amd/trellis2-decode.patch)
as `trellis2-decode.patch` and run the following with Python 3.12.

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
$env:PATH = "$env:HIP_PATH\bin;$env:PATH"
$env:HIPCXX = "$env:HIP_PATH\bin\clang++.exe"
$python = (Get-Command python).Source
cmake -S . -B build-h64 -G Ninja -DBASALT_BACKEND=HIP -DBASALT_MODELS=qwen4exp -DBASALT_HIP_ARCHES=gfx1201 -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release "-DCMAKE_PREFIX_PATH=$env:HIP_PATH" -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_HIP_FLAGS=-DHIP_ENABLE_WARP_SYNC_BUILTINS "-DBASALT_H64_TABLE=$PWD/levels.f32le" "-DIQ_FIXTURE_PYTHON=$python"
cmake --build build-h64 --target basalt basalt-device trellis_h64_cpu trellis_h64_grouped trellis_h64_parity stq_pair1_parity -j 5
.\bin\basalt-device.exe --list-devices
ctest --test-dir build-h64 -R "trellis_h64|stq_pair1_parity" --output-on-failure
.\build-h64\trellis_h64_grouped.exe --bench
```

HIP SDK 6.4 on Windows needs the warp-sync define. Its runtime lacks
reliable external event capture. Qwen4 on HIP 6 commits DFlash and DMTP
after verification instead of overlapping with the head. The graph
captures greedy sampling. Wide sampling runs outside capture and rejects
attempts to capture it. The HIP 7 path retains external events.

## Pack contract

The routed expert bank contains 40 layers of 256 experts in the base
model's router order. Each expert holds gate and up (512 × 2048) then
down (2048 × 512), all row-major. Each matrix takes 294,912 bytes.
There is no vector tail or padding. The 9,059,696,640-byte payload
excludes the remaining model sections. The rate **2.25 bits per weight**
applies to the routed experts only.

Use a directory with `layer-00.bin` through `layer-39.bin` (226,492,416
bytes each) and `manifest.json`. The encoder must record these fields
when the router order is fixed.

| Field | Required value |
|---|---|
| `format` | `trellis-h64-circular-v1` |
| `table_sha256` | SHA-256 of the verified 16,384-byte levels file |
| `base_header_sha256` | SHA-256 of the first 65,536 bytes of the intended STQ base, including its section digests |
| `layers` | Object mapping decimal layer strings from `"0"` to `"39"` to lowercase SHA-256 digests of the encoded files |

The manifest is a declaration of provenance. The binary symbols alone
cannot identify the encoder's initial state or router permutation.
Use an STQ v8 PAIR1 Qwen4 base with the same router order. The converter
copies the retained sections and checks their digests. It stages the
result on the destination volume and refuses to replace an existing file.
The output has a v7 uniform layout with private type 224 and a required
circular-format marker carrying the codebook digest.

The experimental mixed reader also accepts whole Q4_K layers in the
same marked v7 layout. All 256 experts in a layer share the same type
for gate, up and down. An H64 expert uses 884,736 bytes (type 224) and
a Q4_K expert uses 1,769,472 bytes (type 12). Use cumulative byte offsets.
Place the table marker before any layer entries, even if layer 0 is Q4_K.
The loader checks the two half scales in every 144-byte Q4_K block and
the single scale in every 18-byte H64 block. A v8 per-expert mix is
unsupported. The command below continues to create uniform banks.

```powershell
python tools/convert/trellis_h64.py --source banks --check-layer 0
python tools/convert/trellis_h64.py --source banks --base Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt --out Qwen4-H64.basalt
```

The single-layer check requires only the selected entry and file.
The loader scans the expert section in 9 MiB chunks before dispatch.
It checks the section size and each scale. This costs one additional
sequential read. Since the largest absolute level is below 3.308 and
the normalized inverse has absolute row sum 8, the scale ceiling 2474
keeps every reconstructed weight inside finite FP16 range. This
conservative bound may reject a block that would decode safely.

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
The reference reader rounds each weight to FP32 and accumulates the dot
product in FP64. Fused grouped decode transforms the activations instead
and accumulates in FP32. For the standalone check, callers supply the
encoder table, clear the device error flag and check it after synchronization.
Discard all outputs if set.

The [encoder](https://github.com/casanovaalonso/quantizame-esta/blob/82e3c39/experiments/trellis_hip/QUALITY.md)
and [serial decoder](https://github.com/casanovaalonso/quantizame-esta/blob/82e3c39/experiments/trellis_hip/study_decode.cpp)
define the packing and rounding conventions.

## Integration evidence

On RX 9070 XT, the reference reader's synthetic grouped test used two experts, five routed
entries, an empty group, nonzero offsets and shuffled destinations.
Changing the number of GPU workgroups or replaying one entry alone
preserved the output bits. The maximum absolute CPU/HIP difference
was 1.20e-7 or less. The tolerance was `2e-6 + 2e-6 * abs(reference)`.
The FP16 prefill check matched 3,145,728 values bit for bit. It checks
the interleaved weight buffer before GEMM.

The pack test builds a two-layer synthetic file. It passes the second
layer through Caldera's native expert dispatch and checks that a corrupt
scale in the first layer prevents loading. The actual STQ base at
[revision de932e8](https://huggingface.co/yassinsolim/Qwen4-35B-A3B-Caldera/tree/de932e8ec844d1f9bafbe58a927ca2dcc5096db8)
has a 12,232,654,848-byte routed section. Its header, metadata and v8
layout were checked separately, including all 10,240 expert entries.
This is a structural check only.

## Real expert replay

The optional layer fixture contains one routed bank in slot zero. It
has no attention, shared expert or model architecture and cannot serve
requests. To reproduce the reference results below, build with
`-DBASALT_H64_DECODE=0`. For source layer 3, take these steps with an encoded
bank and frozen inputs. Use new paths for the output files.

```powershell
python tools/convert/trellis_h64_fixture.py --source banks --layer 3 --out layer.basalt
.\build-h64\trellis_h64_grouped.exe --real-layer layer.basalt --inputs banks/inputs.f32 --dump output.f32
.\build-h64\trellis_h64_grouped.exe --routes layer.basalt capture.f32 banks/routes.i32 routed.f32
```

The first check takes one 2,048-element FP32 input per expert in expert
order. The second takes windows of 256 FP32 input vectors and eight
distinct int32 expert IDs per token. Both outputs are little-endian FP32.
The second output preserves token and rank order before router weighting.

On RX 9070 XT, the layer 3 fixture used all 256 BF16 source experts
and 226,492,416 encoded bytes. The two independent encodes produced
the same SHA-256, `3ae3a9cf08f24bc8437f3d139711e22b9b855fc713b865bbd507e0d61ce02742`.
All 805,306,368 prefill weights matched the standalone decoder after
FP16 conversion. The largest absolute CPU/HIP down difference across
256 probes was 2.98e-8. Two probes used calibration inputs because
experts 211 and 221 received no evaluation tokens.

For 48 held-out development windows from a previous Q4_K_M capture,
all 98,304 unweighted HIP routes matched an external circular decoder
with FP64 products within `2e-6 + 2e-6 * abs(reference)`. The largest
absolute discrepancy was 2.36e-7 or less. The two route dumps matched
bit for bit. Offline weighting in FP64 gave 25.72% relative L2 against
the BF16 expert outputs and 5.63e-8 against the same encoded bank in
the reference implementation. The replay does not test the production
router, mixture reduction, prompt GEMM or model quality.

## Earlier isolated kernel measurements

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
