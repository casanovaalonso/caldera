# Qwen4 H64 with per-expert Q4 projections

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

## Assembly and verification

Use the H64-enabled build with the pinned table. First produce a directory
of Q4 exports and a manifest using the matching quantizer. The converter
checks the uniform base identity and export hashes. It preserves untouched
matrices and the router order. Use new paths for output files.

```text
python tools/convert/trellis_h64_mixed.py --base UNIFORM.basalt --source EXPORT --premium 64 --out MIXED.basalt
BUILD/trellis_h64_cpu --verify-mixed MIXED.basalt
BUILD/trellis_h64_grouped
```

The example requires 64 down replacements per layer. The manifest's
`full` count chooses how many of those replacements include gate and up.
With 16 full replacements, the expert section is 10066391040 bytes.
The encoder chooses IDs per layer. The placement profile remains independent.

For the comparison kernels configure a separate test build with
`-DBASALT_H64_DIAGNOSTICS=ON` and run `trellis_h64_grouped --decode-check`.
To test the converter without a GPU run
`python -m unittest discover -s tools/convert -p "test_trellis_h64*.py"`.
