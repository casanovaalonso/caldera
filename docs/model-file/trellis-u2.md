# Experimental U2 reader for Qwen4 35B

This branch adds a uniform expert format for **Pumita 2.25**. The regular
H64 and mixed H64/Q4 packs keep their own readers. There is also a separate
[U2 draft bank](../trellis-u2-mtp.md) for experiments on the MTP layer of
either published pack. A raw draft bank cannot be used as a model layer.

## Build and test

Use the [matching Pumita experiment](https://github.com/casanovaalonso/pumita/tree/experiment/trellis-u2/experiments/trellis_u2).
Use a fresh build directory, HIP 7.2.1, gfx1201 and the pinned H64 table.
In an x64 Visual Studio developer shell with both repositories side by side,
run these commands from Pumita. The Python build helper checks the SDK and runs
five CPU tests. The last two commands require a HIP GPU.

~~~bat
python experiments\trellis_hip\build_qwen_caldera.py --caldera ..\caldera --out build\u2 --sdk "%HIP_PATH%"
cmake --build build\u2 --target mtp_u2_parity
build\u2\mtp_u2_parity.exe
build\u2\mtp_u2_parity.exe build\draft\mtp-u2.bin
~~~

The synthetic test needs no model. The real-bank test needs the output of
the MTP encoder. For the trunk, run the projection and grouped reader
checks in Pumita against a raw half-layer. Load the complete converted
Basalt file through the usual Qwen4 command and look for the
`experts U2 MAD15` diagnostic. Do not select an external draft bank
when checking the trunk alone.

## Layout

The model uses a v7 expert layout with a single marker before layer 0.

~~~text
# format trellis-u2-mad15-vertical8-fwht128-f32-v1
0 226 226 0 884736 226
1 226 226 226492416 884736 226
~~~

Private type 226 is required for all three projections of every routed
expert. There are 40 layers of 256 experts, in router order. Each expert
contains gate, up and down in that order. Gate and up have 512 rows by
2048 columns. Down has 2048 rows by 512 columns.

Each matrix has 262,144 label bytes and 32,768 scale bytes. Every
little-endian 16-bit word stores eight labels from consecutive rows
of one column, earliest label in bits 15 and 14. Words are stored by
row group then column. The previous word wraps inside each 128-row
tile. Concatenate the previous and current word, shift right by
`14 - 2 * (row % 8)` and take the low 15 bits. The [MAD mapping](../trellis-u2-mtp.md)
uses this circular state. Apply the row-major FP32 scale for each group
of 128 columns, then the 128-point Walsh-Hadamard transform divided by 128.

The HIP reader handles grouped decoding and FP16 prefill. The CPU path
decodes FP32 rows for experts in host memory. The optional exact H64
prefill path is restricted to uniform H64 layouts.

## Scope of verification

The Windows RX 9070 XT check used 16 real trunk experts for FP16 prefill
and 21 grouped decode cases with a NumPy reference. The separate MTP
test used 256 real experts, batch widths 1, 2 and 4 and a CPU FP64 reference.
The [paired results](https://github.com/casanovaalonso/pumita/tree/experiment/trellis-u2/results/trellis-u2)
predate the combined reader. They are measurements of separate trials.
No joint U2 trunk plus U2 draft speedup, Linux coverage or other GPU
support is claimed. Full BF16 quality and performance qualification
remains open.
