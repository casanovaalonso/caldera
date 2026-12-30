# Exact H64 prefill on Radeon

Set `-DBASALT_H64_PREFILL_EXACT=ON` at configure time to enable this experiment.
The default is OFF. The [Pumita build script](https://github.com/casanovaalonso/pumita/blob/main/experiments/trellis_hip/build_qwen_caldera.py)
exposes the same option as `--exact-prefill`. Rebuild without the switch to restore
the ordinary reader with the script. For a direct CMake rebuild, set
`-DBASALT_H64_PREFILL_EXACT=OFF` explicitly. The pack and decode algorithm stay the same.

The option requires the HIP backend, a single gfx1201 target, H64 mode 4
(AUTO on this target) and the pinned 4,096-level table. The smaller ring and
the split transform are selected together for native, uniform v7 H64 with
40 layers, 256 experts per layer and 2,048 × 512 projections. A mixed v8
pack keeps its original expansion and ring even in this build.

## Memory and arithmetic

Gate/up and down occupy 4 MiB and 2 MiB per temporary FP16 slot.
The uniform H64 branch serializes these operations and their consumers
on the same stream. Two slots keep the batch count positive and release
180 MiB relative to 32 slots. Both the reservation and the actual allocation
use the same plan. The EXL3 asynchronous path is unchanged.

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

## Verify on the GPU

From the Pumita build shell, use an exact build and a uniform 2.25 pack for the last command.
The HIP tests require real hardware.

~~~powershell
& "$b/trellis_h64_parity.exe" "formats/trellis-h64-v1/levels.f32le"
& "$b/trellis_h64_grouped.exe"
& "$b/trellis_h64_grouped.exe" --prefill-pack "$model"
~~~

The grouped test checks the original expansion and the compiled split
path bit for bit against the standalone decoder. The full-pack check
samples eight experts from each of layers 3, 18 and 33. Ordinary decode
parity alone does not exercise the prefill transform.

See the [paired latency and quality measurements](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-results.md).
The tested deployment uses one user, context 1,024, block 256 and FP16 KV.
Changing the block size can change greedy outputs even with this option off.
