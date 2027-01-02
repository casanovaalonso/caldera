# Circular H64 decode experiments on AMD

See [serial MTP state on Radeon](trellis-h64-mtp.md) for the draft
chain fix and greedy regression checks on both Pumita packs.

These changes affect the grouped HIP reader for Qwen4 routed experts.
The pack stays at 18 bytes per 64 weights (2.25 bits per weight **inside
these matrices**). The encoder, scales, model file, router, shared experts,
standalone decoder and prompt conversion stayed unchanged in those experiments.
The [packed prefill reader](trellis-h64-prefill.md) is a separate build
option. See the [Radeon measurements](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-radeon.md)
for the current comparison.

Fresh builds use `BASALT_H64_DECODE=AUTO`. With a pinned H64 table and
HIP targeting only `gfx1201`, CMake selects fused variant 4. Otherwise
it selects 0. Existing caches retain their numeric selection. Reconfigure
with `-DBASALT_H64_DECODE=AUTO` and rebuild to adopt the default.
For exact comparisons use 0 or 1 with both packed prefill switches OFF.
Only variant 1 matched the control
bit for bit in the routed GPU replay below.

The [verification window update](trellis-h64-verify.md) shares each
decoded H64 weight across up to four entries of one expert. It extends
the [paired kernels](trellis-h64-pairs.md). The variant comparisons
below use an earlier reference.

## Frequency profile for uniform H64

The [frequency profile](../../data/profiles/qwen4-h64-frequency.prof) was
generated from 262,144 BF16 calibration tokens. It ranks the experts in
each layer by frequency, then orders groups of eight by their combined
frequency. It changes the placement of existing weights. The model file,
router and number of experts evaluated per token stay the same.

After building the [H64 reader](trellis-h64.md), run this smoke test
from the Caldera repository root with the discrete GPU visible as device
zero and `$model` set to the uniform H64 pack.

```powershell
$profile = "data/profiles/qwen4-h64-frequency.prof"
if ((Get-FileHash $profile).Hash -ne "cf3d8f1ef47fa05a28e37450821ef5f10a17850f20a7f3472c9611fdd16aba9a") { throw "Unexpected profile" }
.\bin\basalt.exe --model $model --gpu 0 --expert-profile $profile --tokens "1,2,3" --max-new 64 --temperature 0 --max-context 1024 --prompt-cache 0 --spec 0 --ple-io direct
```

For the regular placement and automatic prefill comparison, pass
`--expert-profile data/profiles/qwen4exp-40x256.prof`. Omitting the
profile also changes prompt memory planning. Use a fresh process for
each order. Check that the log names the requested file and reports
all 10,240 slots filled. Check the Windows memory budget separately.

In a Windows RX 9070 XT pilot, the frequency order generated 96.68 tokens/s
versus 91.03 with the original order. Both runs used the same fused reader
at revision `e100645`. All greedy token IDs matched. One of four prompts
slowed down. See the [pilot data](https://github.com/casanovaalonso/pumita/blob/b0b97fecb20b04781df0a17808dec9dcca0fcfee/experiments/trellis_hip/QWEN_PLACEMENT.md).

### HIP token delivery and validation

The greedy sampler writes IDs to device memory. An ordered graph copy
publishes the IDs to the host. Both sides start each window with invalid
IDs. Missing picks, invalid IDs and failed graph preparation stop the
request. For unpenalized, unmasked greedy decoding, a zero pick triggers
a check of the actual score row before the token is returned.

One earlier process returned only zeros with a successful exit. Its
underlying cause remains unknown. With the new path, a two-session
replay on one RX 9070 XT (gfx1201, Windows, HIP runtime 60450.10)
matched all 135,168 reference IDs across 64 processes. Decode rose from
96.89 to 100.21 tokens/s with frequency ordering (+3.43%, paired 95%
interval +1.99% to +4.77%). Code and math gained while English and
Spanish lost speed on average. Both arms used the same corrected reader.
See the [validation report](https://github.com/casanovaalonso/pumita/blob/main/experiments/trellis_hip/QWEN_H64_REPLAY.md).

Run the host checks with assertions enabled from the repository root.

```powershell
clang++ -std=c++20 -I. tests/mapped_picks_cpu.cpp -o mapped_picks_cpu.exe
./mapped_picks_cpu.exe
```

## Checking expert placement on Windows

For Qwen4 on a discrete GPU, startup logs now include the process's local
video memory usage, budget and remaining headroom before the expert cache
and after weight placement. Compare these readings with the HIP free-memory
estimate. The budget can change while other processes use the adapter.
The messages leave cache sizing, expert order and numerical paths unchanged.

The reader matches the adapter by LUID, with a unique PCI match when the
runtime omits the LUID. A runtime mask can point to an invalid node even
on a single physical adapter. The reader uses node zero in that case only
when the OS confirms a single physical adapter. If a valid reading is
unavailable, generation continues without the diagnostic.

Use `--expert-profile FILE` to test an alternative ranked permutation.
Check the exact number of filled slots and resident experts in the log.
Those are engine counts. DXGI reports process totals, so neither number
identifies where the OS backs an individual expert. A partial cache can
change numerical results if experts move to another execution path.

## Full-model pilot on RX 9070 XT

On 2026-12-24, an A–B–B–A run compared the original reader (0) with
fused decode (4) on the same Qwen4 H64 pack. Each leg generated 64
greedy tokens on each of four prompts without prompt reuse or speculation.
Rates exclude model loading. Forced scoring includes writing scores.

| Metric | Original | Fused |
|---|---:|---:|
| Generation, tokens/s | 15.60 | 98.32 |
| Prompt processing, tokens/s | 94.39 | 93.53 |
| Four forced windows, seconds | 38.85 | 11.08 |
| Peak dedicated GPU memory, bytes | 12,701,458,432 | 12,701,851,648 |

Generation sped up 6.30×. Only one of four greedy continuations matched
across readers. On 20 development windows (2,540 forced positions), top-1
agreement was 95.16% and mean KL from original to fused was 0.00954 nats
per position. Perplexity moved from 6.80361 to 6.78082 (−0.335%, paired
95% bootstrap interval −0.988% to +0.325%). This sample establishes
neither quality improvement nor equivalence. Keep fused scores separate
from evaluations requiring exact continuity.

## What changes

| BASALT_H64_DECODE | Computation | Expected numerical behavior |
|---|---|---|
| 0 | Serial symbol extraction, inverse transform on weights, double reductions | Control |
| 1 | Two adjacent 16-bit words, permuted FP32 level table, same inverse transform and reductions | Bitwise identical to 0 required |
| 2 | Transform inputs, separate gate and up planes, FP32 reductions | Rounding changes |
| 3 | Transform inputs, wave32 gfx1200/1201 WMMA, split FP16 operands with FP32 partial sums | Rounding changes |
| 4 | Same row mapping as 2, fused gate, up and SwiGLU, cached gate/up levels | Rounding changes |

These are alternative paths for routed experts. Variant 4 uses FP32 dot
products. The verifier's [dense INT8 projections](trellis-h64-verify.md#rdna4-verifier-kernels)
can use WMMA with any expert path. Compare 1 against 0 to isolate extraction. Compare 4
against 2 for fusion. A comparison of 2 against 1 changes both data flow
and arithmetic.

**Packed windows.** For word i, shift the previous word right by six bits
and append the current word above the resulting ten bits. At offsets
0, 2, …, 14 the low twelve bits give each six-symbol window. Word zero
wraps to word seven of the same block. Reverse the six pairs in the table
index at build time. The table generator checks the SHA-256 of the original
4,096 levels before writing either header. See
[windows.cuh](../../src/kernels/hip/trellis_h64/windows.cuh).

**Activation reuse.** Let T be the signed, interleaved, normalized
Hadamard operator sending a column vector to packed block order, and C
the scaled level matrix. In real arithmetic, (C T) x = C (T x).
The reference reconstructs C T, rounds weights to FP32 and accumulates
in FP64. Transforming x changes the rounding points. With a single token,
eight experts and 40 layers, the control reconstructs
40 × 8 × 3 × 512 × 2048 / 64 = 15,728,640 blocks.
The alternative transforms 40 × (2048 / 64 + 8 × 512 / 64) = 3,840
activation blocks. It still reads every encoded weight. This count cannot
predict throughput. All routes to the first token reuse one input transform.
Other tokens use per-entry scratch. Down uses a separate SwiGLU vector per
entry. The rotation builds reserve 12,288 bytes per entry, including
intermediate activations. Use the layout-aware scratch query.

**Tiles and fusion.** In [rotated.cuh](../../src/kernels/hip/trellis_h64/rotated.cuh)
four waves stage the 4,096 FP32 levels once in 16 KiB of LDS for gate
and up. Each block processes four tiles of four rows. Each lane loads
eight rotated activation values per token into registers for every
256-channel step. Variant 4 reuses them across gate and up and writes
only the activated product. The shorter down projection reads the level
table directly and reuses activations across two adjacent output rows
per wave, eight rows per block. Each reduction stays within its wave.
The [resident measurements](trellis-h64-verify.md#resident-experts)
compare this mapping to the previous four-token implementation.
Rotated paths still have four kernel launches per layer.

**Matrix instructions.** [wmma.cuh](../../src/kernels/hip/trellis_h64/wmma.cuh)
assigns 16 output channels to a workgroup. Each wave computes one or two
64-channel blocks for up to eight entries. Missing entries use zero
activations and have no stores. Gate/up uses 16 waves and down uses eight.
The Q4 branch assigns one or two complete output rows to each wave.

A separate power of two normalizes each activation block. Both operands
use a half-precision leading value and a rounded half-precision residual
multiplied by 2048. One constant-table lookup provides both halves of
each weight. Each wave writes its scaled products and inverse activation
scales to LDS. After a barrier, 128 threads accumulate the products in
the original block order in FP32. A second barrier protects the next
projection or group when the same storage is reused.

## Reproduction and acceptance

Use a separate HIP build of this worktree with the normal Qwen4 configuration,
the pinned `BASALT_H64_TABLE`, `BASALT_HIP_ARCHES=gfx1201`,
`BUILD_TESTING=ON`, `BASALT_H64_DIAGNOSTICS=ON` and
`BASALT_H64_DECODE=0`. Keep the active evaluation in another worktree
because the engine executable is written into the source tree.

```sh
cmake --build out --target trellis_h64_cpu trellis_h64_parity trellis_h64_grouped basalt
ctest --test-dir out -R "^trellis_h64_(cpu|windows|wmma_layout)$" --output-on-failure
# Optional NumPy replay using the directory containing banks/ and capture/
python tests/kernels/trellis_h64_replay.py /path/to/data out/generated
# Only with exclusive GPU access
ctest --test-dir out -R "^trellis_h64_(grouped|parity|pack|decode_check)$" -j 1 -V
out/trellis_h64_grouped --decode-bench banks/layer-03.bin capture/layer-03.bf16 capture/layer-03.ids
```

Repeat for layers 18 and 33. Use the same bank, BF16 activation and eight
little-endian uint16 expert IDs for each layer. The harness selects the
first captured token. This is a replay of calibration routes. The optional
synthetic case uses fixed seeds. Check the SwiGLU and down vectors against
CPU and the old GPU path. Require finite values and absolute errors at most
`2e-6 + 2e-6 * abs(reference)`, bitwise route invariance, untouched padding
and exact agreement with the old GPU for variant 1. Keep failures even when
timings look attractive. Mixed-token tests include an empty group, sparse
destinations and two grid strides.

Each candidate uses 10 warmups and three ABBA rounds of 100 launches
per leg. HIP events time the whole resident expert pipeline. Packed GB/s
counts logical payload once, including possible cache hits. These are
neither DRAM bandwidth nor generation rates. For full-model comparisons,
check forced scores, greedy generation, paired KL, perplexity and memory
on the complete pack with identical settings and isolated engine binaries.

## Evidence before device execution

On 2026-12-24 the HIP 6.4 compiler produced gfx1201 objects for variants
0–4 and the diagnostic build. Static inspection of the latter showed the
following counts per compiled kernel body.

| Kernel | VGPRs | VGPR spills | 8-bit flat loads | WMMA instructions |
|---|---:|---:|---:|---:|
| Control gate/up | 103 | 0 | 96 | 0 |
| Direct gate/up | 82 | 0 | 0 | 0 |
| Control down | 59 | 0 | 12 | 0 |
| Direct down | 38 | 0 | 0 | 0 |
| Separate gate or up | 52 | 0 | 0 | 0 |
| Fused gate/up | 62 | 0 | 0 | 0 |
| WMMA gate/up | 102 | 0 | 0 | 16 |
| WMMA down | 95 | 0 | 0 | 8 |

All three CPU CTest cases passed in a clean build. A NumPy replay
using one OpenBLAS thread, the generated table and the first eight routed experts
from each of the three Qwen4 layers covered all 4,096 states. All 75,497,472
scaled coefficients matched serial extraction bitwise. Across 73,728 scalar
projection outputs, moving the transform to the input with FP32 GEMV gave
relative L2 error 2.2461e-7 and maximum absolute error 9.5367e-7.
62,576 values changed bits. Down used the control intermediate for both
projections. This NumPy experiment isolates projection error and does not
simulate the GPU reduction, nonlinear error propagation or model quality.

## RX 9070 XT routed replay, 2026-12-24

All seven CTest cases passed, including three CPU and four GPU tests.
The separate pinned-table decoder test checked 6,295,488 FP32 weights
bitwise. The grouped replay used 24 real routes, one token in each of layers
3, 18 and 33. Each row below compares 12,288 SwiGLU values and 49,152 down
values to the old GPU path. Counts are for FP32 values whose representation
changed. Each path passed the numerical tolerance on this sample.

| Variant | Control µs | Trial µs | Speedup | Changed values / 61,440 | Max absolute error |
|---|---:|---:|---:|---:|---:|
| 1 Direct | 1,499.17 | 1,446.30 | 1.037× | 0 | 0 |
| 2 Rotated | 1,500.39 | 138.48 | 10.835× | 53,665 | 3.81e-6 |
| 3 WMMA | 1,499.68 | 174.67 | 8.586× | 54,914 | 7.63e-6 |
| 4 Fused | 1,500.76 | 125.89 | 11.921× | 53,665 | 3.81e-6 |

Times are arithmetic means across the three layer replays. The ratios use
unrounded means. Each candidate has its own interleaved control. The largest
stage-level relative L2 error among the three approximate paths was 2.38e-7
or less. They are excluded from any evaluation requiring exact continuity.
These event timings cover one resident eight-expert group, excluding the
rest of the model. The diagnostic build selected variant 1 for normal calls
and exposed all five variants for the A–B–B–A test. The grouped test binary
had SHA-256 `c020e4723e16e97f1950396f5b5a478a3df80ac393ad4c4e754bfd9471bd73b5`.
