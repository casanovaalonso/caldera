# Verifying Pumita drafts on Radeon

The HIP Qwen4 verifier handles DFlash2, MTP and single-token decoding.
The changes use the existing packed expert tables and the DFlash2 tensors
in the model. They require no conversion or new checkpoints.

## What executes

* **DFlash2.** An eight-row block contains the anchor and up to seven
  proposals. On HIP, a greedy shortlist of at most 16 candidates follows
  the selected predecessor in one workgroup. The solo graph records that
  operation after the draft head. The graph key separates these replays
  from draws with a per-round position and seed. The full target still
  verifies the proposed prefix, stopping at the first mismatch.
* **Prompt processing.** The optional [packed reader](trellis-h64-prefill.md)
  decodes H64 and Q4 weights directly into tiles for blocks up to 4,096.
  The fallback expands them into an FP16 weight buffer. The decode kernels
  read packed weights directly. Folding prompts of up to 128
  tokens into decode for DFlash2 alone could change the first target
  prediction. The H64 session now delegates that choice to the same
  short-read policy as plain generation and MTP.
* **Attention.** In a single resident HIP window, if every possible
  replay fits the selection width, the first QSA layer writes the causal
  identity indices for each row. Subsequent eligible layers reuse them.
  The index query, its normalization and scores are unnecessary. Keys,
  position state and rollback data are still written. With this model
  the bound is 2,048 + 4 − 1 = 2,051. A larger context uses regular
  selection even during the first short request. Segmented batches and
  streamed KV keep their own selection paths.
* **Experts.** The rows kernels consume groups of four entries, then a
  tail of one to three. A three-entry tail reads the last valid row
  twice and suppresses the fourth store. Activations stay in registers
  while the wave evaluates a pair of products. The dot products
  retain the FP32 accumulation order. Q4 uses the original inputs and
  keeps its own arithmetic, including mixed-down layers.

The [Radiance DFlash2 path](https://github.com/ErikBAndersen/radiance/blob/acd90986892f8c6da16342989a24fc4850191d2a/arch/common/rad_block_dflash2.h)
and [attention dispatch](https://github.com/ErikBAndersen/radiance/blob/acd90986892f8c6da16342989a24fc4850191d2a/arch/common/rad_block_attn_gated_q.h)
informed these choices. Caldera retains its selector tables, window
policy, causal attention, prefix commit and GDN rollback.

## Checking your build

Use the [H64 build](trellis-h64.md) with `BASALT_H64_DECODE=AUTO` on
gfx1201. Run `trellis_h64_grouped`, `trellis_h64_parity` and
`gdn_hip_rounding`. For the matrix comparison build the grouped test
in a separate tree with `-DBASALT_H64_DIAGNOSTICS=ON` and run
`trellis_h64_grouped --bench`. Variant 3 uses RDNA4 WMMA with split
FP16 operands and FP32 accumulation for groups of one to eight entries.
Larger groups use successive tiles. This is a separate numerical path.
It must match single-entry WMMA exactly and pass the CPU tolerance.
AUTO continues to use variant 4 on gfx1201.

For a greedy comparison use the same pack, profile, prompt IDs, EOS
set and limits. Use a fresh process for each mode. For one client, leave
`--prefill` unset to exercise [automatic sizing](trellis-h64-prefill.md#automatic-block-size).
Record the block limits and cache slots selected in each run.

To reproduce the earlier fixed-size comparison, use the corresponding
build and `--max-context 1024 --prefill 256 --prompt-cache 0 --ple-io direct --suffix-draft 0`.

| Mode | Additional arguments |
|---|---|
| Plain | `--spec 0` |
| DFlash2 | `--spec 8 --drafter dflash2` |
| [Calibrated MTP](trellis-h64-mtp.md) | `--spec 4 --drafter mtp --mtp-max-t 4` |

Set the calibrated bank only for the MTP child process. Compare token
IDs before comparing throughput. Include cases on both sides of 64
and 128 prompt tokens. Check a 2,047-token prompt plus 16 generated
tokens at context 2,112 to exercise a replay past the selection bound.
The server reserves eight positions when admitting each request.
The [optional GPU parity test](../../tests/models/qwen4exp/h64_verify_parity.py)
exercises these boundaries on a local pack.
Use `--profile` in a separate run. On exit it prints the verifier's
accumulated stage times, which can include short prompt windows.

## RDNA4 verifier kernels

The shared verifier uses two optimizations on gfx1200 and gfx1201.
Neither requires a new model or a runtime flag.

* [Dense projections](../../src/models/qwen4exp/kernels/dense_sk.cu)
  use signed INT8 WMMA for I8ROW matrices with output counts divisible
  by 16. In an eight-token tile or its tail, the threshold is five
  columns at input width 2048 and three at 4096. Smaller tiles retain
  the original dot products. The tile computes each Q8_1 block's 32
  products as two exact integer matrix products. The application of
  block scales, the order of the FP32 sums and the final row scale
  follow the same reduction tree as single-token decoding.
* [Hyper-connection reads](../../src/models/qwen4exp/kernels/hc_fp8_mix.cu)
  process two adjacent 16-channel tiles together. A wave now owns the
  complete 32 values needed for a Q8_1 block. When the caller asks for
  quantized rows, the epilogue writes them alongside the FP32 rows.
  The shared expert can reuse that output for up to eight tokens when
  the routed experts take FP32 inputs and the branches use one stream.

For GPU regression tests, build `dense_tc_parity` and
`hc_fp8_mix_parity` as well as the H64 tests. Run
`dense_tc_parity --cases I8ROW` for single and paired matrices,
column position, window widths and the FP64 reference. Run
`hc_fp8_mix_parity --bench` for the one-to-eight-token timings and
byte checks against standalone Q8_1 quantization, including partial
tiles and unused output space. Compare checksums between builds.

## Initial RX 9070 XT measurements

The following tables document earlier verifier experiments. Their fixed
prefill sizes are controls. See the [historical decoder results](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-results.md#decoding)
and the [Radeon comparison](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-radeon.md)
for the separate measurements of client latency and long prompts.

These measurements predate the [resident update](#resident-experts).
The control was Caldera `28db1e3` with the prompt processing correction
on both sides. The candidate used AUTO (4), HIP 7.2.1, FP16 KV, 10,240
resident slots, the standard `qwen4exp-40x256.prof` and no suffix lookup.
Each fresh process ran the same five [Qwen4-HIP prompts](https://github.com/casanovaalonso/pumita/blob/d8286a390c95226f875cb071bd464a0e14f55456/experiments/trellis_hip/qwen4_live_ids.txt)
at temperature zero. The table shows streaming tokens/s for the timed
visible tokens after each first token. The last column subtracts the
mean of the A runs from the mean of the B runs before rounding.

| Model and mode | A1 | B1 | B2 | A2 | Change in tokens/s |
|---|---:|---:|---:|---:|---:|
| 2.25 DFlash2 | 213.10 | 233.10 | 232.68 | 205.91 | +23.39 |
| 2.25 MTP | 191.25 | 202.53 | 203.62 | 194.06 | +10.42 |
| 2.75 DFlash2 | 208.79 | 197.95 | 196.99 | 188.26 | −1.06 |
| 2.75 MTP | 201.63 | 207.96 | 198.93 | 186.01 | +9.62 |

Within each row the output IDs, window widths and acceptance counts
matched across all four runs. The 2.75 DFlash2 controls bracket both
candidate times, so the short panel does not establish a speedup there.
These small samples do not establish parity for sampling or other GPUs.

In the diagnostic build, the eight-token WMMA test agreed bitwise with
independent WMMA calls. A synthetic batch of eight experts receiving
eight tokens each took 261.84 µs with WMMA and 182.31 µs in the FP32
rows kernel (HIP events, 10 warmups, 100 calls). The maximum absolute
down difference was 1.20e-6 or less. This is a deliberately dense
distribution. Real verification windows also contain many small groups.

## Resident experts

The [FP32 rows kernels](../../src/kernels/hip/trellis_h64/rotated.cuh)
now read activation vectors directly into registers. Gate/up stages
4,096 levels in 16 KiB of LDS once per block and uses them across 16
rows. Down computes two adjacent output rows per wave with the same
activations. Its shorter dot products use the original table directly.
Neither the model nor the per-entry scratch size changes.

The control here already includes the four-token reader, DFlash2
prompt correction, captured selector and QSA changes above. The only
engine change between A and B is the resident rows implementation.
Streaming tokens/s on the same five prompts, RX 9070 XT, one process
per cell. Each pair of means uses the unrounded rates.

| Pumita | Mode | A1 | B1 | B2 | A2 | Mean change |
|---|---|---:|---:|---:|---:|---:|
| 2.25 | Plain | 107.06 | 120.40 | 120.17 | 107.19 | +13.16 |
| 2.25 | MTP | 204.81 | 242.40 | 243.65 | 205.00 | +38.12 |
| 2.25 | DFlash2 | 233.83 | 286.15 | 283.45 | 232.66 | +51.56 |
| 2.75 | Plain | 106.32 | 116.41 | 115.50 | 95.83 | +14.88 |
| 2.75 | MTP | 207.91 | 241.52 | 239.86 | 209.19 | +32.14 |
| 2.75 | DFlash2 | 185.29 | 227.48 | 222.14 | 199.49 | +32.42 |

All 120 responses matched the reference token IDs for their pack. For
each speculative mode the window widths, acceptance counts and logged
confidences also matched. The slower 2.75 plain control increases its
mean gain. The two candidate runs still beat both controls in every
row. This short greedy panel does not measure prefill or concurrency.

For an isolated check run `trellis_h64_grouped --bench`. The additional
resident cases use synthetic H64 weights, eight routes per token and
windows of 1, 4 and 8 tokens spread over 8, 21 and 33 experts. Each
case also checks every output bit against the same routes split into
single entries. With the layer-0 replay described in the
[paired kernel test](trellis-h64-pairs.md), the previous and current
AUTO paths produced the same 8,388,608 FP32 values. Expect rounding
differences against the original FP64 reader (variant 0).

## Verifier measurements on RX 9070 XT

Source revisions for the [resident control](https://github.com/casanovaalonso/caldera/tree/44eaaf034919fb7fe592de62afea86c969d4f1e2)
and the [shared verifier](https://github.com/casanovaalonso/caldera/tree/9e96993a71435873b9560f974cb3a2f945b13ca4)
are available separately. Use the complete [rebuilt models](trellis-h64-mtp.md)
from the `mtp/` folders in every mode. Load `cal.bin` only for MTP.

The control is the resident build above. The candidate adds INT8
WMMA and fused Q8_1 output in the shared verifier. Both use AUTO
(variant 4) for routed experts. Each cell represents a new process
on Windows with HIP 7.2.1, the same profiles, KV, prompts and limits
as the preceding table. Power settings were left unchanged. The power
limit in watts was unavailable.

| Pumita | Mode | A1 | B1 | B2 | A2 | Mean change in streaming tokens/s |
|---|---|---:|---:|---:|---:|---:|
| 2.25 | DFlash2 | 281.97 | 294.74 | 289.47 | 281.19 | +10.53 |
| 2.75 | DFlash2 | 254.06 | 227.60 | 227.50 | 228.10 | -13.53 |
| 2.25 | MTP | 243.44 | 243.07 | 243.50 | 240.21 | +1.46 |
| 2.75 | MTP | 240.47 | 241.43 | 241.20 | 241.16 | +0.50 |
| 2.25 | Plain | 119.82 | 120.97 | 121.09 | 120.56 | +0.84 |
| 2.75 | Plain | 116.74 | 115.18 | 117.13 | 115.87 | -0.15 |

The 120 responses matched the reference IDs. With four 128-token
prompts and 512 new tokens per prompt, native DFlash2 decode changed
from 230.56 to 235.50 tokens/s for 2.25 and from 211.17 to 206.99 for
2.75. All 16,384 IDs in these eight processes matched. The comparison
supports a DFlash2 gain on 2.25. For 2.75, the short DFlash2 panel
regressed, with a large spread between controls. A separate B-A-A-B
check gave 222.64 versus 223.12 tokens/s. Across both orders the mean
change was −2.81%. In the first series Windows reported 13.93 GiB of
local usage against a 12.32 to 12.39 GiB budget despite all 10,240
slots being populated. These observations do not identify a cause.

With eight tokens and 20 rotating weight sets, the 2048 × 12288
projection pair took 63.11 µs before and 44.47 µs after the change,
about 566 GB/s of useful INT8 codes. The hyper-connection read with
Q8_1 output went from 14.33 to 10.50 µs. Its output checksum matched
across builds, with zero byte differences against independent Q8_1
quantization at widths 1 through 17.

The experimental H64 WMMA reader went from 275.48 to 90.61 µs on
eight synthetic experts each receiving eight tokens. In the same
candidate, variant 4 took 114.74 µs there. The old and new WMMA readers
returned identical bits on 8,388,608 values in the routed layer-0
replay. A separate end-to-end run forcing variant 3 changed one of
the five greedy responses on each pack relative to AUTO. Keep these
numerical paths separate when reporting performance.

### Caldera benchmark at a longer context

This verifier control predates the packed prompt reader. Its explicit
`--prefill 1024` reproduces the block size on the corresponding builds.
For `Pumita-2.25-official-MTP.basalt`, run the following command from the
repository root after setting `$model` to the local path of the pack.
Use fresh processes in the same order as above. The prefill cases
contain 4,191 and 16,676 prompt tokens with the chat template.

```powershell
./bin/basalt-bench.exe --engine ./bin/basalt.exe --model $model --fixtures ./data/bench --seed 4242 --gpu 0 -t conv,struct -p 4096,16384 --spec 8 -o json -- --expert-profile ./data/profiles/qwen4exp-40x256.prof --max-context 16896 --prefill 1024 --prompt-cache 0 --ple-io direct --suffix-draft 0 --drafter dflash2
```

| Test | A1 | B1 | B2 | A2 | Control | Candidate | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| tg conv | 189.67 | 197.09 | 194.13 | 197.10 | 193.38 | 195.61 | +1.15% |
| tg struct | 382.55 | 399.88 | 398.69 | 385.37 | 383.96 | 399.29 | +3.99% |
| pp4096 | 322.06 | 326.27 | 326.00 | 332.12 | 327.09 | 326.14 | -0.29% |
| pp16384 | 351.20 | 350.97 | 358.47 | 350.95 | 351.07 | 354.72 | +1.04% |

A Blender process overlapped part of pp16384 in A2, after the other
three requests finished. Keep this timing as an observation only.

Rates are native decode tokens/s for the two tg rows and engine
prompt tokens/s for the pp rows. The conversation uses temperature
0.6. Structured output uses greedy decoding. The benchmark reports
counts and draft decisions. Use the separate greedy tests for ID
parity. The four runs matched in window widths, acceptance counts and
logged confidences for both tasks.
