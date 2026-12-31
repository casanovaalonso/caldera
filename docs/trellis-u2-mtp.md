# Experimental U2 reader for Qwen4 35B MTP

The same HIP executable can use either a calibrated H64 bank or a U2 L15
bank for the MTP layer. The base model, dense MTP tensors, shared expert,
router, and verifier remain unchanged. The external bank only replaces
the 256 routed draft experts. This is a timing and acceptance experiment.

## Selecting a bank

Build a Release HIP Qwen4 reader with the H64 table as usual and enable
`BUILD_TESTING`. Add the `mtp_u2_parity` target alongside `basalt`. The
test requires a wave32 HIP GPU. Pass an optional path to the raw bank
to check every expert against a serial FP64 CPU implementation. With no
argument the test builds eight synthetic experts with random local scales.
Exit code 77 indicates no available HIP device.

Use the same MTP pack and generation arguments for both runs. Set exactly
one of the following environment variables in the process running Basalt.

| Selection | Variable | Expected log text |
| --- | --- | --- |
| H64 control | `BASALT_QWEN4_MTP_BANK` | `external H64 expert bank, 884736 bytes per expert` |
| U2 candidate | `BASALT_QWEN4_MTP_U2_BANK` | `external U2 L15 expert bank, 884736 bytes per expert` |

For U2 also check for `U2 L15 packed, FWHT128, FP32 block scales`.
Without either variable the ordinary pack is used. U2 needs an exact file
size of 226,492,416 bytes and positive finite scales. The bank is headerless.
Check the file hash against the encoder output before running.

## File layout

Experts are contiguous in router ID order. Each expert contains two
matrices. All offsets are relative to the expert in bytes.

| Matrix | Rows | Columns | Labels start | Scales start | End (exclusive) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gate followed by up | 1024 | 2048 | 0 | 524288 | 589824 |
| Down | 2048 | 512 | 589824 | 851968 | 884736 |

Each row stores four consecutive two-bit labels per byte, low bits first.
For each column and tile of 128 rows, the recurrence
`state = (4 * state + label) & 32767` wraps within the tile. Seed it from
the last eight labels of that tile. Compute
`h = (state * 0xB5297B + 0x2545F491) mod 2^32`. The decoded integer
is the sum of the low six bits of each byte of `h`, minus 126. Scales are
little-endian FP32, one per output row and contiguous group of 128
columns, in row-major order.

## Device path and measurement

The device transposes labels in place once at model binding. Every eight
rows become a 16-bit stream per input column, oldest label in the high
bits. A projection fetches that stream and its predecessor within the
128-row tile. For each group of 128 input features the kernel applies the
unnormalized Walsh-Hadamard transform divided by 128 to the activation.
Symmetry makes this equivalent to transforming the scaled weights.
The hidden activation is SiLU(gate) times up. The existing router combine
weights the resulting down projections.

The parity test checks all 2048 output channels per route, enforces an
absolute peak error below 0.00005 times the CPU peak for each vector,
and checks exact agreement across batch widths 1, 2 and 4. A separate
microbenchmark reuses the same routes for 100 iterations after ten warmups.
Logical GB/s counts one full expert per route. Caches and repeated labels
make this distinct from physical memory throughput. Compare actual generation
throughput and acceptance on matched prompts to judge the drafter.
