# Sharing H64 weights inside a verification window

This page records the earlier two-entry implementation. The
[current verifier](trellis-h64-verify.md) extends sharing to four entries.
The fixed blocks below belong to these historical controls. For serving,
see [automatic prompt sizing](trellis-h64-prefill.md#automatic-block-size).

On gfx1201 the resident plan already ranks routes by expert and keeps
entries in token order. An expert can have several entries in a single
window. Previously each wave in `rows_stage` loaded the same circular
H64 stream and looked up its levels separately for each entry.

The change processes two adjacent entries of one expert together. Each
half of the 128-thread block stages 256 rotated FP32 activations for
one entry. The four waves share those tiles. Each lane unpacks one
window of eight weights, scales each weight once and accumulates into
two independent sums in the original order. Gate and up reuse the
same activations. Down still scatters through the destination map.
An odd tail runs alone. Q4 matrices retain their original code path.
No weight cache, persistent state or model file change is required.

The double buffer grew from 2 to 4 KiB per block. In the compiled
gfx1201 grouped test, the fused gate/up kernel went from 110 to 112
VGPRs and down from 64 to 66. Both report zero spilled VGPRs and zero
private segment bytes. Extra register use can matter even for single
entries, so plain decode was tested separately.

## Correctness

* The grouped HIP test compares single-entry and grouped SwiGLU and
  down results bitwise for widths 1 to 8, including odd tails, permuted
  inputs, scattered outputs and untouched padding. Grid-stride, empty
  group, mixed H64/Q4, FP16 prompt and malformed-block tests passed.
* On the deterministic H64 fixture, both builds had the same maximum
  absolute / relative error against the CPU path with double dot
  accumulation. SwiGLU measured 1.90735e-6 / 7.36736e-3 and down
  7.15256e-7 / 2.33232e-3. Relative L2 was 2.616e-7 and 2.914e-7.
* Both binaries replayed the same 4,096 unweighted output rows from
  all 256 experts in layer 0 of Pumita 2.25 through `--routes`.
  All 8,388,608 finite FP32 outputs matched byte for byte. Maximum
  absolute and relative differences were zero. The test used synthetic
  activations and top-eight routes with actual weights. For reproduction,
  use NumPy `default_rng(42)`, draw a normal array of shape (2,256,2048)
  divided by sqrt(2048), cast to little-endian FP32, then use routes
  `(t + 17*j) % 256` for the first 256 tokens and 256 successive
  `rng.choice(256,8,replace=False)` for the rest as little-endian int32.
  Each group had eight entries in the first window and 1–17 in the
  second. Both output files had SHA-256
  `8e7f7c5b615515570ed50cfbbde3e23d60046708bfca1c83cea78ded52f25b79`.

## Isolated timings

`trellis_h64_grouped --bench`, HIP events after 10 warmups, 100
iterations per process. Two synthetic experts have three and two
entries. The group widths favor reuse. Timing covers grouped
execution, not full-model generation.

| Build | Mean µs per launch, three runs | Median µs |
| --- | --- | ---: |
| Control | 96.032 / 90.319 / 90.854 | 90.854 |
| Paired | 60.633 / 59.099 / 61.753 | 60.633 |

## Five-task verification

Windows 11 x64, RX 9070 XT 16 GiB, gfx1201, HIP 7.2.1, Release,
H64 AUTO (4), CPU AVX2 off. The power limit was unavailable. The
original executable was built from `bcdb7e5738` and the paired build
from `e30671867a`. Both ran the same direct PLE profile on GPU 0,
all 10,240 experts resident, zero spills. The benchmark used a
1,024-token context, FP16 KV, 256-token prefill chunks and no prompt cache.

| Pack | Original MTP | Paired H64 MTP | Gain, tok/s | Change |
| --- | ---: | ---: | ---: | ---: |
| Pumita 2.25 | 123.90 | **140.96** | +17.06 | +13.8% |
| Pumita 2.75 | 135.46 | **145.86** | +10.40 | +7.7% |

The table gives median stream tok/s across three launches per arm
(A B B A A B). We used the Qwen4-HIP greedy evaluation IDs and limits.
For each process divide total visible tokens after each first token
by total seconds between the first token and DONE per task.
Stop tokens are excluded. The paired build's three runs exceeded
all three controls on each pack, over the 2% improvement threshold.
Native decode rates improved too. All greedy IDs matched each pack's
plain reference. Accepted / offered totals were unchanged at 343/711
and 327/655. This is a short-input latency test on one GPU.

For exact prompts, raw per-task counters, timings and output hashes,
use Pumita commit `4d06487d50457ee9a76c85a1565c341b9bba8ce2`,
`experiments/trellis_hip/QWEN_LIVE.md` and
`results/qwen4-caldera/live-reuse-{uniform,d275}.json`. Follow its
runner instructions with the two engine paths and their SHA-256 hashes
from the [measurement record](trellis-h64-pairs.json). Use
`--spec 8 --drafter mtp` for both builds.

## Single-token control

The separate `basalt-bench` check used A B B A with a fresh process
per run and the shipped conversation fixture. This test samples at
temperature 0.6 with a fixed seed. The numbers use the benchmark's
native clock. They should only be compared within this table.

```text
basalt-bench --fixtures data/bench --model PACK --engine ENGINE --spec 0 -t conv --seed 42 -o json --logs RUN -- --gpu 0 --expert-profile data/profiles/qwen4exp-40x256.prof --max-context 2048 --prefill 256 --prompt-cache 0 --ple-io direct
```

| Pack | Tokens | A1 | B1 | B2 | A2 | Change in mean tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.25 | 871 | 105.894 | 106.292 | 106.395 | 105.659 | +0.567 |
| 2.75 | 1103 | 103.942 | 104.128 | 104.193 | 104.060 | +0.160 |

No plain-decode regression appeared in this small sample. These differences
are below 1% and do not establish a general speedup. Token counts matched.
The separate greedy panel above checks full output IDs.
