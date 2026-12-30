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
* **Prompt processing.** H64 prefill uses FP16 weights and the decode
  kernels read packed weights directly. Folding prompts of up to 128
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
FP16 operands and FP32 accumulation for groups of four to eight entries.
Smaller remainders use single-row WMMA. This is a separate numerical
path. It must match single-row WMMA exactly and pass the CPU tolerance.
AUTO continues to use variant 4 on gfx1201.

For a greedy comparison use the same pack, profile, prompt IDs, EOS
set and limits with `--max-context 1024 --prefill 256 --prompt-cache 0
--ple-io direct --suffix-draft 0`. Use a fresh process for each mode.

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

## Initial RX 9070 XT measurements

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
