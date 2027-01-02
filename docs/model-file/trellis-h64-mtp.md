# Serial MTP state on Radeon

The first proposal uses the row selected by the verifier. Later proposals
consume the previous draft's token **and** residual. Reusing the token
while normalizing a row of the target window gives an inconsistent pair.

## Selecting MTP experts

The default MTP path reads Q2_0 experts from the pack. With the HIP
H64 build, an absolute path in `BASALT_QWEN4_MTP_BANK` selects a
separate bank for the draft layer only. Leave it unset for the original
root-level packs. The published `mtp/` downloads pair the rebuilt layer
with `cal.bin`. Plain generation and DFlash2 require only the complete
model. Calibrated MTP uses both files.
[Download the ready-made pair and start chat](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-mtp.md).
The [Pumita replay tool](https://github.com/casanovaalonso/pumita/blob/main/experiments/trellis_hip/QWEN_MTP.md)
checks SHA-256 for the pack and bank, then sets the variable for its
child process. Clear any manual override before using another model.

The reader expects 256 consecutive gate, up and down triples for
hidden width 2,048 and intermediate width 512. H64 uses 226,492,416
bytes. Full Q4 uses 256 × 3 matrices of 16 + 16,384 × 34 bytes, each
with a role-specific header. The reader accounts for the selected
stride in VRAM planning, checks sizes, Q4 headers and scale bounds at
load time and uses grouped native expert dispatch. These format checks
cannot establish provenance. Verify the digest before manual use.

For one client on gfx1201, enable the matching [packed prefill option](trellis-h64-prefill.md)
at build time and let the server choose the block limit. The workspace
budget changes when MTP is active. The [Radeon comparison](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-radeon.md)
labels runs by decoding mode. A file named `official-MTP.basalt` can
also run with `--spec 0`.

## Where the state lives

[record_round and record_step](../../src/models/qwen4exp/decode/mtp/graphs.cpp)
stage the target rows in `Rin_`. Catch-up computes the K/V rows and the
first full pass takes the selected row. The draft block writes its resulting
residual to `R_`. The overlapping path prepares the next hidden projection
from that buffer. HIP disables the second stream, so the projection must
run on the main stream before the next broadcast overwrites `R_`.

[record_forward](../../src/models/qwen4exp/decode/mtp/forward.cpp) now
uses `Rin_` for catch-up and `R_` for a serial chain step. The first
proposal still reuses the selected row. The token, position, KV indexing,
joint normalization across 8,192 channels and target verification are
unchanged. A window with only one proposal never takes this branch.

## Regression check

Use greedy decoding on the five short Qwen4-HIP prompts with
`--spec 4 --drafter mtp --mtp-max-t 4 --suffix-draft 0`, 1,024 context,
FP16 KV and fully resident experts. Check all emitted IDs including stop
tokens against the same target without speculation. For a diagnostic
build, snapshot the previous residual and the first staged target row
before each serial step, then compare the normalized hidden input against
both references. For each vector x compute
`x * gamma / sqrt(mean(x²) + 1e-6)` in double precision. Check the
relative L2 difference against the previous residual reference (< 1e-5)
and check the position and the ID left for the next step against the
proposal just emitted. Omit these copies for performance measurements.

On RX 9070 XT, the uniform 2.25 pack matched the staged target row in
388/388 steps before the fix (maximum error 9.25e-8). The error against
the previous residual was at least 0.766. With the fix, 372/372 steps
matched the previous residual (maximum error 1.04e-7). The step count
changes because the scheduler and verifier see different proposals.

## Five-prompt results

This historical experiment isolates the serial-state correction. See the
[earlier decoder results](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-results.md#decoding)
for related tests.

Both executions of each build gave the same proposal counts. The second
and third position columns count matches only where all earlier proposals
matched and the corresponding position was offered.

| Target | Build | Accepted / offered | Second | Third | Windows | Stream tokens/s, two runs |
|---|---|---:|---:|---:|---:|---:|
| 2.25 | Before | 334/579 (57.69%) | 86/204 | 9/45 | 267 | 139.99, 146.31 |
| 2.25 | Fixed | 359/516 (69.57%) | 115/188 | 29/62 | 242 | 155.50, 162.45 |
| 2.75 | Before | 330/543 (60.77%) | 87/190 | 15/42 | 254 | 152.44, 154.61 |
| 2.75 | Fixed | 342/495 (69.09%) | 108/183 | 21/46 | 244 | 158.00, 165.93 |

The two builds reached different windows. Restricting the comparison
to the same prompt and generated position with the second proposal
reached on both sides gives 45 to 63 hits over 95 common positions for
2.25 and 46 to 53 over 94 for 2.75. This subset is selected by both
policies. It does not estimate an unconditional acceptance rate.

All 40 responses matched the reference IDs. Timings use visible tokens
after the first, excluding EOS, divided by elapsed streaming time after
the first token. Runs were in A–B–B–A order with separate processes,
pauses for desktop activity and possible concurrent graphics load.
Treat throughput as indicative. This small panel does not establish
performance on longer contexts or other sampling policies.
