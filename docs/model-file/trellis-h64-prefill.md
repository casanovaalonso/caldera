# Exact H64 prefill on Radeon

Choose either or both options in the [Pumita build script](https://github.com/casanovaalonso/pumita/blob/main/experiments/trellis_hip/build_qwen_caldera.py).
The defaults are OFF. Omit a switch to reset it on the next scripted build.
With CMake directly, explicitly set the corresponding cache entry to OFF.
The model file and decode algorithm stay the same. Both packs require
the pinned H64 table even when both prefill options are off.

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

For one client on one gfx1201 GPU, enable the matching packed reader,
supply an expert profile and omit `--prefill` or pass `--prefill auto`.
The server rounds the context down to a multiple of 256 and clamps the
block limit to 256–4,096 tokens. Smaller prompts can use a smaller layout.
For the long-prompt results below, the native `--serve` command used these
arguments in addition to `--model` and the pack path.

~~~text
--gpu 0 --expert-profile data/profiles/qwen4exp-40x256.prof --max-running 1
--max-context 66560 --kv fp16 --ple-io direct --eos-ids 248044,248046
--prompt-cache 0 --prompt-cache-every 0 --conversation-cache-mib 0
--spec 0 --suffix-draft 0
~~~

For DFlash2, replace `--spec 0` with `--spec 8 --drafter dflash2`.
For [calibrated MTP](trellis-h64-mtp.md#selecting-mtp-experts), use the
rebuilt model and bank with `--spec 4 --drafter mtp --mtp-max-t 4`.
Keep the block limit automatic and check the new startup log.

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
will still request 256 until that argument is removed. Additional concurrent
slots use the regular cache and prompt planner. A build without the matching
switch uses the expansion path even at a block size of 256.

### Observed limits on RX 9070 XT

The two [Radeon runs](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-radeon.md)
used [34b974a](https://github.com/casanovaalonso/caldera/commit/34b974aca9b96f469eff3a380ab0b5b67aff9e55),
Windows, HIP 7.2.1, a 16 GiB RX 9070 XT and the rebuilt `mtp/` packs.
Both left `--prefill` unset and reported all 10,240 expert slots.
With a 66,560-token context and no speculation, three 65,536-token
retrieval prompts per pack gave the following client times. The request
timer starts after warmup and includes the first generated token.

| Pack | Chosen limit | Reserved workspace | Median time to first token | Range |
|---|---:|---:|---:|---:|
| 2.25 | 4,096 | 1,164 MiB | 11.10 s | 11.10–11.14 s |
| 2.75 | 1,024 | 468 MiB | 18.47 s | 18.42–18.52 s |

A separate development run used a 17,408-token context with the same
two pack variants on this card. Uniform H64 selected 4,096 with plain
generation, DFlash2 at width 8 and MTP at width 4. D275 selected 4,096,
1,792 and 2,560 respectively. These are examples from one startup per
configuration. The [planner](../../src/models/qwen4exp/prefill/h64_workspace.hpp)
evaluates memory costs, so the same command can pick another size as
available memory changes.

### What the 256-token control checks

During development, 157 comparisons against 256-token blocks matched
bit for bit. Each comparison covered one row of 248,320 FP32 log
probabilities. The cases included both packs, explicit 1,024 and 4,096,
an omitted limit, bare auto, boundary lengths and partial expert caches.
In 28 separate generation requests, including warmups, DFlash2 and MTP
matched the IDs and stop reasons of their **own** 256-token controls.
This checks block sizing within a given decoding mode. Equality between
different drafters or quantizations requires a separate test.

The [historical HumanEval runs](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-results.md#prefill)
used the earlier expansion reader at 256 tokens. To reproduce them,
use the corresponding reader revision and configuration. Setting
`--prefill 256` on a packed build changes only the requested block size.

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
buffer` when this fallback runs. The earlier reader also used it at 256.
In that historical configuration the separate allocation left about
168 MiB of savings compared with 32 slots. Peak VRAM use depends on the
cache and allocator.

In the [earlier paired HumanEval tests](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-results.md#prefill)
on 2.75 at context 1,024 and block 256, median first-token latency fell
from 1,904 to 402 ms with calibrated MTP and from 1,903 to 286 ms with
DFlash2. Streaming after the first token changed by −0.04% and +0.31%,
respectively. With speculation off, median latency fell from 1,840 to
279 ms and streaming slowed by 1.21%. The paired runs kept every
generated ID and finish reason. These are warm engine results from one
card. They predate the packed reader.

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

The measurements in this section isolate the earlier expansion path.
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
end-to-end performance was not isolated for this change.

## Verify on the GPU

Use the [H64 build shell](trellis-h64.md#build-and-test) with both
packed options enabled. Start at the Caldera root, with `$b` set to the
build directory, `$q` to the Pumita checkout, and `$uniform` and `$mixed`
to the local model paths.

~~~powershell
& "$b/trellis_h64_parity.exe" "$q/formats/trellis-h64-v1/levels.f32le"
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

The tests compare like-for-like builds and expert placement. Changing
the block size outside the supported layouts or using another numerical
path can still change greedy output.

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
