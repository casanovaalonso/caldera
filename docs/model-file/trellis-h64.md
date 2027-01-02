# Circular Trellis H64 on HIP

The Qwen4 HIP reader accepts uniform circular H64 (v7) and
[D275 with per-expert scalar Q4](../trellis-h64-mixed.md) (v8). Build with the
explicit H64 level table. Regular STQ packs still select PAIR1.
Use one Radeon. Peer and split placement are rejected for H64.
For a first run follow the [Windows setup](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-amd-windows.md).

The [current Radeon measurements](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-radeon.md)
cover both packs. The [historical quality and timing data](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-results.md)
include earlier readers and fixed block sizes.

The earlier [full-model pilot](trellis-h64-decode.md#full-model-pilot-on-rx-9070-xt)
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

Packed prompt processing is a separate build choice. The example below
enables it for both packs on gfx1201. Both options default to OFF.
Use `--exact-prefill` for uniform 2.25 and `--d275-prefill` for mixed 2.75.
The build script resets omitted options to OFF. For a reference build
with decode mode 0 or 1, leave both prefill switches off.

For hybrid inference, `-DBASALT_H64_CPU_AVX2=ON` enables the circular
row decoder on supported x64 CPUs. It needs the table above and defaults
to OFF. It decodes four blocks at a time for 512- and 2048-column rows.
The dot products stay in the native expert path. Check stderr for
`H64 row decoder: AVX2` or `H64 row decoder: portable` when the CPU
processes H64 experts. A fully resident GPU run may never call it.

Use the Windows x64 ROCm 7.2.1 SDK with HIP runtime 70253211,
AMD Clang 22, Visual Studio, Ninja, CMake and Python 3.12 with NumPy.
The H64 engineering build takes the pinned 16 KiB codebook from
`formats/trellis-h64-v1/levels.f32le` in the companion Pumita
checkout. Its SHA-256 is
`ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f`.
Use a dedicated checkout and a fresh output directory. In a developer
PowerShell set HIP_PATH to the initialized SDK root and run from Caldera.

```powershell
$q = (Resolve-Path ../pumita).Path
$b = Join-Path $PWD build-h64-721
$env:PATH = "$env:HIP_PATH\bin;$env:HIP_PATH\lib\llvm\bin;$env:PATH"
python -EBs "$q/experiments/trellis_hip/build_qwen_caldera.py" --caldera $PWD --out $b --sdk $env:HIP_PATH --exact-prefill --d275-prefill
if ($LASTEXITCODE) { throw 'Caldera H64 build or CPU checks failed' }
```

For one client, use `--expert-profile data/profiles/qwen4exp-40x256.prof`
and leave `--prefill` unset. The [automatic planner](trellis-h64-prefill.md#automatic-block-size)
can reserve a block of up to 4,096 tokens. The matching packed reader
decodes tiles in the workgroup and avoids the global FP16 weight buffer
for these blocks. The [GPU checks](trellis-h64-prefill.md#verify-on-the-gpu)
cover both the packed and expansion paths.

The recipe builds the server and tests, stages the selected HIP runtime
beside each executable, and records DLL and binary hashes. It runs the
mode, CPU expert and mapped pick tests in Release. For GPU validation
select the physical device by PCI address, then run
`trellis_h64_parity.exe` and `trellis_h64_grouped.exe` from the build
directory. Follow the companion `experiments/trellis_hip/QWEN_H64_WINDOWS.md`
for the SDK lock and full model checks. The historical HIP 6.4 greedy
fixture remains a separate regression check.

On gfx1201 run `ctest --test-dir $b -R '^gdn_hip_rounding$' --output-on-failure`
with the intended GPU visible. The test needs no model. It exercises
the recurrent decoder's query and key normalization with a two-lane
input whose sum of separately rounded squares is exactly 4096. Fusing
the first addition with a square increases the result by one FP32 step.
The HIP kernel limits contraction to a single expression and keeps its
explicit fused multiply-adds. This prevents a change in the recurrent
state before expert routing. The rule applies to this shared Qwen4
kernel regardless of expert format.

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
the single scale in every 18-byte H64 block. This v7 marker cannot describe a per-expert mix. The separate v8
marker accepts scalar Q4 (type 225) with [its own converter and rules](../trellis-h64-mixed.md).
The commands below check one encoded layer and assemble a uniform pack.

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

The [encoder](https://github.com/casanovaalonso/pumita/blob/82e3c39/experiments/trellis_hip/QUALITY.md)
and [serial decoder](https://github.com/casanovaalonso/pumita/blob/82e3c39/experiments/trellis_hip/study_decode.cpp)
define the packing and rounding conventions.

## Integration evidence

On RX 9070 XT, the reference reader's synthetic grouped test used two experts, five routed
entries, an empty group, nonzero offsets and shuffled destinations.
Changing the number of GPU workgroups or replaying one entry alone
preserved the output bits. The maximum absolute CPU/HIP difference
was 1.20e-7 or less. The tolerance was `2e-6 + 2e-6 * abs(reference)`.
The FP16 prefill check matched 3,145,728 values bit for bit. It checks
the interleaved weight buffer before GEMM in the expansion path.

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
requests. The [build recipe](#build-and-test) sets `BASALT_H64_DECODE=AUTO`,
which selects fused decode on `gfx1201`. For the reference replay use a fresh
test directory. In the same developer PowerShell at the Caldera root,
configure the SDK with the companion script, then explicitly select mode 0
and build just the grouped test. Running the script again resets the mode to
`AUTO`.

```powershell
$replay = Join-Path $PWD build-h64-721-reference
$env:ROCM_PATH = $env:HIP_PATH
$env:HIP_PLATFORM = 'amd'
python -EBs "$q/experiments/trellis_hip/build_qwen_caldera.py" --caldera $PWD --out $replay --sdk $env:HIP_PATH --configure-only
if ($LASTEXITCODE) { throw 'Reference configuration failed' }
cmake -S . -B $replay -DBASALT_H64_DECODE=0 "-DCMAKE_PREFIX_PATH=$env:HIP_PATH"
if ($LASTEXITCODE) { throw 'Reference mode selection failed' }
cmake --build $replay --target trellis_h64_grouped -j 3
if ($LASTEXITCODE) { throw 'Reference build failed' }
$grouped = Join-Path $replay trellis_h64_grouped.exe
```

For source layer 3, supply the encoded bank and manifest in `banks/`,
the frozen inputs and routes below, and new paths for the output files.
Run with the intended Radeon visible.

```powershell
python tools/convert/trellis_h64_fixture.py --source banks --layer 3 --out layer.basalt
if ($LASTEXITCODE) { throw 'Fixture creation failed' }
& $grouped --real-layer layer.basalt --inputs banks/inputs.f32 --dump output.f32
if ($LASTEXITCODE) { throw 'Layer replay failed' }
& $grouped --routes layer.basalt capture.f32 banks/routes.i32 routed.f32
if ($LASTEXITCODE) { throw 'Route replay failed' }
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
