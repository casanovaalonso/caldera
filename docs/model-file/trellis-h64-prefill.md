# Exact H64 prefill on Radeon

Choose either or both options in the [Pumita build script](https://github.com/casanovaalonso/pumita/blob/main/experiments/trellis_hip/build_qwen_caldera.py).
The defaults are OFF. Omit a switch to reset it on the next scripted build.
With CMake directly, explicitly set the corresponding cache entry to OFF.
The model file and decode algorithm stay the same.

| Pack | Build script | CMake |
| --- | --- | --- |
| Uniform 2.25, v7 | `--exact-prefill` | `-DBASALT_H64_PREFILL_EXACT=ON` |
| Mixed 2.75, v8 | `--d275-prefill` | `-DBASALT_H64_PREFILL_D275=ON` |

Both require the HIP backend, a single gfx1201 target, H64 mode 4
(AUTO on this target) and the pinned 4,096-level table. The uniform switch
selects the native v7 H64 layout with
40 layers, 256 experts per layer and 2,048 × 512 projections. For v8 the
[layout check](../../include/basalt/models/qwen4exp/prefill/h64_d275.hpp)
also requires 128 H64 experts, 96 with Q4 down and 32 all-Q4 in **each**
layer, in any order. The loader still validates the original expert data.
Other supported layouts keep their original expansion and ring.

## Packed expert projections

For blocks of up to 4096 tokens, the exact reader dispatches batches of
expert projections from the packed H64 or Q4 blobs. Each workgroup decodes
just the weights it needs for WMMA. A 16-row H64 tile occupies 64 KiB of
shared memory for gate/up or 16 KiB for down. The planner allocates **zero**
global FP16 weight slots. Activations and projection results still use
global memory. A streamed expert stays live until its down projection ends.

On one GPU, use a multiple of 256 for the block limit. At 1024 or 4096 the
reader counts routes per expert in each original 256-token window. For
gate/up, groups of 1–32, 33–64 and 65–256 rows use 8, 4 and 1 contiguous K
ranges respectively. Down uses 4 ranges through 32 rows and 1 above that.
Rows with the same reduction order can share a tile across windows. The
inverse map keeps the original top-8 summation order. A final partial window
is processed separately so that it follows the same dense GEMM path as a
256-token read.

### Automatic block size

For a single user on one gfx1201 GPU, omit `--prefill` or pass
`--prefill auto`. The server caps the packed reader at 4096 tokens and
limits it to the context on the 256-token grid. Smaller prompts use a
smaller layout. For example, append these arguments to the normal
`--serve` launch from the Caldera root.

~~~text
--expert-profile data/profiles/qwen4exp-40x256.prof --kv fp16 --prefill auto
~~~

With a full expert cache, the loader first budgets the actual expert
blobs and the remaining allocations for the verifier, draft head, graphs
and first requests. It tries to place the workspace ahead of the expert
cache, leaving the VRAM reserve intact. It prices smaller blocks in steps
of 256. If an allocation fails despite the reported free memory, it retries
with smaller powers of two before falling back to loans. A change of
pack, DFlash2 or MTP width, context or free VRAM can change the choice.
The loader uses the sizes of the live buffers at startup. It does not time
candidate kernels or continuously resize the reservation between requests.

Look for `H64 prefill auto` in the startup log. It reports the cap, active
drafter and whether the workspace was reserved. The `prompt chunk auto`
line shows the block the cache can fund. Partial caches and configurations
without a reservation retain the regular loan limits. A full slot count
alone does not establish physical VRAM residency under WDDM.

A numeric argument such as `--prefill 1024` keeps the existing manual
policy. The generic `auto:N` modes retain their own ceilings and can
exceed the packed path's limit. An existing command with `--prefill 256`
will still request 256 until that argument is removed.

## Large-block fallback and arithmetic

For blocks above 4096 the exact reader keeps the earlier two-slot path.
Gate/up and down occupy 4 MiB and 2 MiB per temporary FP16 slot.
The H64 and mixed branches serialize these operations and their consumers
on the same stream. Two slots keep the batch count positive and release
180 MiB relative to 32 slots. Both the reservation and the actual allocation
use the same plan. The matrix reader dispatches Q4 before reaching the
split H64 transform. The EXL3 asynchronous path is unchanged.

On the RX 9070 XT under Windows, the large prompt buffer sometimes sustained
only 28.6 GB/s of writes. D275 writes 6 MiB of expanded weights per routed
expert group. In a borrowed layout, the reader attempts a separate 12 MiB
device allocation for those writes once per prefill instance. This allocation
survives prompt relayouts and is released with the instance. The two slots
in the original prompt layout remain available if the device declines the
allocation. Look for `D275 separate FP16 ring` or `D275 FP16 ring in the prompt
buffer` at startup. The former reduces the combined storage request by about
168 MiB at block size 256. The change in peak VRAM use depends on the cache
and allocator. A device allocation failure can also occur during model load,
before either prompt path runs.

For the mixed 2.75 MTP-enabled pack at context 1,024, median first-token
latency over HumanEval fell from 1,904 to 402 ms with calibrated MTP and
from 1,903 to 286 ms with DFlash2. Streaming after the first token changed
by −0.04% and +0.31%, respectively. With speculative decoding off, median
latency fell from 1,840 to 279 ms and streaming slowed by 1.21%.
The paired runs kept every generated ID and finish reason. These are warm
engine results from one card. The 2.25 switch alone keeps the original
reader for mixed packs.

The old expansion rounds the scaled level to FP32 and sums in FP64.
Simply switching the sums to FP32 changes rounded weights. The exact
path factors the positive half scale into a mantissa in [1, 2) and a power
of two. For a scaled mantissa product p, h = (p + 192) − 192 rounds to a
multiple of 2⁻¹⁶. The residual p − h is exact. Each Hadamard butterfly
combines disjoint signed subsets. The two parts can be summed separately
in FP32 for this table.

* All rounded products lie on a 2⁻³⁵ grid. At most 64 residuals of
  magnitude at most 2⁻¹⁷ sum to at most 2²⁴ grid units.
* A level's 12-bit state shares five two-bit symbols with the next state.
  [The codebook check](../../cmake/trellis_h64_table.py) maximizes the sum of
  absolute levels over all 64-state paths, even allowing open paths.
  The maximum is 4,184,590,523,968 / 2³⁵. Doubling for the mantissa and
  adding both rounding bounds gives less than 243.576. Every high-part
  partial sum therefore fits within 2²⁴ units of 2⁻¹⁶.
* Recombining once and restoring the signed power of two reproduces the
  reference rounding to FP32 before conversion to FP16. This depends on
  round-to-nearest-even, unchanged operation order and the checked table.
  The build disables fast math and contraction for this target.

## Small expert projections in the two-slot reader

On gfx1201 the two-slot readers use a single workgroup per
16 × 16 output tile for groups of 1–32 tokens. Each wave computes one
contiguous range of K with FP16 WMMA inputs and an FP32 accumulator.
Gate/up uses eight ranges and down uses four. Their partial sums stay
in shared memory (8 KiB and 4 KiB per workgroup respectively). After
one barrier, the waves add them in the same order as the generic
split-K reducer and write the final rows directly.

This removes two reduction launches per eligible expert. Expansion,
SwiGLU, routing and decode stay unchanged. Larger groups, unaligned
inputs and other layouts retain the generic path. The workspace check
ensures the generic path would have chosen the same split.

On one RX 9070 XT (Windows, HIP 7.2.1), a replay with one layer in
VRAM at a time measured the following mean times per layer and block.
Each layer used two 256-token BF16 calibration captures with fixed
routes. Each ABBA interval timed six runs through stream completion.

| Pack | Generic | Shared reduction | Time saved |
|---|---:|---:|---:|
| Uniform 2.25 | 5.794 ms | 4.762 ms | 17.8% |
| Mixed 2.75 | 5.384 ms | 4.377 ms | 18.7% |

The replay covers expansion, both projections and SwiGLU. All 80 windows
per pack matched bitwise. It excludes transfers, attention, routing and
other model work. A separate short end-to-end run with 3,072 of 10,240
experts cached on a busy card showed no clear improvement. Full-residency
end-to-end performance remains unmeasured for this change.

## Verify on the GPU

From the Pumita build shell, use real hardware and enable the corresponding
build option before running each pack check. Set `$uniform` and `$mixed`
to local model paths.

~~~powershell
& "$b/trellis_h64_parity.exe" "formats/trellis-h64-v1/levels.f32le"
& "$b/trellis_h64_grouped.exe"
& "$b/trellis_h64_grouped.exe" --prefill-pack "$uniform"
& "$b/trellis_h64_grouped.exe" --prefill-d275 "$mixed"
cmake --build "$b" --target h64_gemm h64_tile qwen4exp_h64_chunks_test
& "$b/qwen4exp_h64_chunks_test.exe"
& "$b/h64_tile.exe"
& "$b/h64_gemm.exe" --bench
~~~

The host test checks the 256-token reference partition, chunk tails and
inverse mapping. The tile test compares packed projections, activation
bits and layer outputs against the original expansion followed by GEMM.
It covers H64 and Q4, mixed experts, queue boundaries and groups up to
4096 rows. The grouped test checks the original expansion and the compiled split
path bit for bit against the standalone decoder. The full-pack check
for v7 samples eight experts from each of layers 3, 18 and 33. The v8
test samples the first two experts of each precision tier in every layer
and uses a CPU reference for Q4. Append `--bench` to the v8 check to time
repeated expansions of one expert per tier from layer 18. Cache reuse in
this microbenchmark differs from processing a prompt.

The GEMM test calls the engine's generic and optimized projections at
every group size from 1 to 32. It rotates the same tokens across both
tiles, checks FP32 output bits and guard regions, and reports errors
against CPU FP64. With `--bench` it also times ABBA runs with one
weight matrix and a rotating set of 128 MiB. On Windows include the
HIP SDK's `bin` directory in `PATH` for the runtime libraries.

To compare complete FP32 log-probability rows on a real model, run
`python tests/prefill/h64_parity.py bin/basalt.exe "$mixed"` from the
Caldera root. Repeat with `"$uniform"`. This checks 1024, 4096, the default
and explicit auto against 256 at 14 prompt lengths. Use `--reference` with an earlier executable to
also check the old reader. Use `--slots 4096` to exercise expert transfers.

See the [paired latency and quality measurements](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-results.md).
Those historical runs used one user, context 1,024, block 256 and FP16 KV.
Changing the block size can change greedy outputs even with this option off.

## Interrupting a read

The Qwen4 reader waits for both compute and copy streams on cancellation.
A partial read can otherwise return borrowed buffers while a layer is still
using them. This fix also applies with both prefill options off.

With the same HIP environment, run the following from the Caldera checkout
to exercise this path on a mixed pack. The first two commands force a loan, stop a
688-token read after its first block and compare the next request against
a fresh process. Stop other GPU jobs first.

~~~powershell
python tests/prefill/cancel_reuse.py bin/basalt.exe "$mixed"
python tests/prefill/cancel_reuse.py bin/basalt.exe "$mixed" --direct
python tests/prefill/cancel_reuse.py bin/basalt.exe "$mixed" --prefill 1024 --full-cache
~~~

The last command cancels a 2224-token read after its first block and allows
the early workspace reservation. Omit `--full-cache` to force a loan.
