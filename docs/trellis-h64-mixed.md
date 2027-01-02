# Pumita 2.75 for Qwen4 with per-expert Q4 projections

[Build and run D275 on Windows](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-amd-windows.md) · [Uniform H64](model-file/trellis-h64.md)

The optional HIP reader recognizes the v8 marker
`trellis-h64-mixed-down-v1` with the same table SHA-256 as circular H64.
The base layer line has types 224/224/224. Each of its 256 expert lines
sets gate, down and up types, followed by the exact payload byte count.
Keep the order of the three type fields distinct from the physical order
of the matrices (gate, up, down).

| Types (gate, down, up) | Bytes | Contents |
|---|---:|---|
| 224 224 224 | 884736 | Three H64 projections |
| 224 225 224 | 1146896 | H64 gate/up, scalar Q4 down |
| 225 225 225 | 1671216 | Three scalar Q4 projections |

Expert offsets are cumulative. The layer slot width is the largest blob
in the layer. The layout binds the byte count to the allowed type tuple.
The GPU checks a matrix tag within the routed expert. The loader verifies
all tags, sizes, scales and boundaries before making the payload available.

Each type 225 matrix starts with two zero bytes, ASCII `H64Q4G`, `H64Q4U`
or `H64Q4D` according to its role, and eight zero bytes. The next 16384
blocks are row-major in the original activation basis. One block contains
a positive, little-endian binary16 scale at most 8188 and 32 bytes holding
64 codes. Low nibble first. The weight equals (code − 8) × scale. Neither
Q4_K nor STQ-PAIR1 data can be substituted for these blocks.

## D275 release

The [D275 pack](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.75bpw/blob/main/Qwen4-35B-A3B-Pumita-2.75bpw.basalt)
uses 128 H64 experts, 96 down-only Q4 experts and 32 full Q4 experts per
layer. Its routed section occupies 11,073,085,440 bytes. It needs this
mixed v8 reader and the circular H64 level table. Use the same HIP 7.2.1
build as for the uniform pack, then check the downloaded file locally.

```powershell
$pack = (Resolve-Path ./Qwen4-35B-A3B-Pumita-2.75bpw.basalt).Path
if ((Get-FileHash $pack).Hash -ne 'e1eed0da8419714b5cfad3271d80eaf62e1b830138e1f6350db9f32d417bce23') { throw 'Unexpected D275 file' }
& "$build/trellis_h64_cpu.exe" --verify-mixed $pack
if ($LASTEXITCODE) { throw 'Mixed layout validation failed' }
```

Set `$build` to the directory containing the compiled test executables.
For the encoder use `--premium 128 --full 32`. Pass `--premium 128` to
the converter. The assembly example below uses the D275 quotas.

## Prompt processing on Radeon

The mixed reader requires the pinned H64 table. To read packed H64 and
Q4 projections directly on gfx1201, add `--d275-prefill` to the
[build recipe](model-file/trellis-h64.md#build-and-test) or set
`-DBASALT_H64_PREFILL_D275=ON`. The uniform `--exact-prefill` option
covers 2.25 only. Both default to OFF and can be enabled together.

For one client, provide `data/profiles/qwen4exp-40x256.prof` via
`--expert-profile` and omit `--prefill`. See [automatic sizing](model-file/trellis-h64-prefill.md#automatic-block-size).
The [long-context run](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-radeon.md)
used the rebuilt `mtp/Pumita-2.75-official-MTP.basalt` with speculation
off. Its hash differs from the original release checked above. For
[calibrated MTP](model-file/trellis-h64-mtp.md), use the matching
draft bank with that rebuilt file.

## Assembly and verification

Use the H64-enabled build with the pinned table. First produce a directory
of Q4 exports and a manifest using the matching quantizer. The converter
checks the uniform base identity and export hashes. It preserves untouched
matrices and the router order. Use new paths for output files.

```text
python tools/convert/trellis_h64_mixed.py --base UNIFORM.basalt --source EXPORT --premium 128 --out MIXED.basalt
BUILD/trellis_h64_cpu --verify-mixed MIXED.basalt
BUILD/trellis_h64_grouped
```

The example requires 128 down replacements per layer. The manifest's
`full` count chooses how many of those replacements include gate and up.
With 32 full replacements, the expert section is 11,073,085,440 bytes.
The encoder chooses IDs per layer. The placement profile remains independent.

For the comparison kernels configure a separate test build with
`-DBASALT_H64_DIAGNOSTICS=ON` and run `trellis_h64_grouped --decode-check`.
To test the converter without a GPU run
`python -m unittest discover -s tools/convert -p "test_trellis_h64*.py"`.
