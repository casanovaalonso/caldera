# Export Pumita MoE matrices

`tools/convert/pumita_moe.py` replaces the routed expert sections of a local
Qwen4 `.basalt` pack with Pumita's already encoded matrices. It uses the
existing Caldera pack reader, atomic writer and H64/Q4 wire formats. The
conversion runs on CPU and copies preserved sections sequentially; it does
not encode weights or load a GPU.

Required inputs:

- `--source`: a Pumita output directory with `manifest.json` in
  `pumita-moe-v1` format. Its `table_sha256` must identify the exact H64 codebook used by the encoder. Its `spec` has integer `layers`, `experts`, `width`,
  `mid` and `top_k`. Its `experts` list is complete, in layer-major router
  order. Each entry has integer `layer`/`expert` and `matrices` with `gate`,
  `up` and `down`; every matrix has `codec` (`h64` or `q4`), a relative POSIX
  `path`, lowercase `sha256` and integer `bytes`.
- `--base`: a complete `.basalt` pack from the **same checkpoint and router
  order**. This provides dense weights, attention, embeddings, tokenizer and
  optional sections. Dimensions and `top_k` must match the source. Publication
  requires the pinned STQ3 base. The converter replaces its expert sections
  and checks the hashes of all preserved sections during copying.
- `--table`: Pumita's `formats/trellis-h64-v1/levels.f32le`, exactly 16,384
  bytes, SHA-256
  `ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f`.
- `--out`: a new `.basalt` filename. Existing output is refused. The output's
  parent directory must exist when calling the converter directly.

```powershell
python tools/convert/pumita_moe.py --publishable --source ../pumita/output --base models/base.basalt --table ../pumita/formats/trellis-h64-v1/levels.f32le --out models/pumita.basalt
```

Install the matching Pumita package in the converter's Python environment.
Use `--publishable` for both calibration and quantization in Pumita. The
converter verifies the run, plan, capture identity, BF16 checkpoint,
router, block format, encoder and HIP runtime receipts. It requires the
STQ3 base header SHA-256 over the first 65,536 bytes to be
`e4a5e833d00a5ab76a8179b61ea30707bae0999deb68bd9b3a9ca4d1a17d2700`.
These checks establish consistency. Keep trusted artifact hashes separately.

The Pumita Python bridge requests publication checks by default.

```python
from pathlib import Path
from pumita.exporters.caldera import export

pack = export(Path("output"), Path("models/pumita.basalt"),
              caldera=Path("../caldera"), base=Path("models/base.basalt"),
              table=Path("formats/trellis-h64-v1/levels.f32le"))
```

Publication requires `router_sha256`. The converter checks it for
an exact match against the concatenation of the base's original BF16
`blk.0.ffn_gate_inp.weight` through the final layer's router tensor, in layer
order with padding excluded. The ranges and shapes come from the verified
v3 `dense.index`; wrong dtype, missing/duplicate routers, invalid ranges or a
hash mismatch are refused. For the Qwen4 adapter this binds all 40 routers
to the source checkpoint's expert order.

For legacy or experimental artifacts only, omit `--publishable` when calling
the converter directly, or use `pumita export ... --experimental` or
`export(..., experimental=True)`. This path accepts an absent router pin
and checks it when supplied. The caller must select a matching checkpoint.
The resulting pack records experimental usage.

Caldera's existing H64 runtime supports Qwen4 projections with width 2048 and
expert intermediate width 512. Each raw H64 matrix is 294,912 bytes; each raw
Q4 matrix is 557,056 bytes. Both store 64-value blocks, with an FP16 scale
followed by 16 H64 symbol bytes or 32 scalar Q4 bytes. Source matrices do
**not** have Q4 headers; the converter adds the correct 16-byte gate/up/down
header. Unsafe or zero scales and mismatched matrix hashes are refused.

Uniform H64 exports use the existing v7 layout. Mixed v8 exports support
H64 gate/up/down, H64 gate/up with Q4 down, and full Q4 gate/up/down. Mixed
exports require 256 experts per layer and at least one Q4 expert in every
layer, matching the existing runtime validator. Other projection selections
and H64-only layers inside a mixed model are refused before output is written.
The Pumita quantizer's wider geometry support does not imply runtime support.

Synthetic CPU verification:

```powershell
python -m unittest discover -s tools/convert -p test_pumita_moe.py -v
python -m unittest discover -s tools/convert -p 'test_trellis_h64*.py' -v
```

These tests verify packing, headers, offsets, copied section identity, hash
and scale refusal, all 40 router pins, and cleanup. They do not establish model quality or GPU
inference parity.

`.github/workflows/pumita-cpu.yml` runs standalone converter, H64, Nano format
and tokenizer, and release packaging tests on Windows with Python 3.12. The
separate Pumita-dependent Nano orchestration and publication integration job
runs only when repository variable `PUMITA_REV` is set to a full lowercase
40-character SHA of an accessible compatible companion commit. An unset
variable skips that job; a passing standalone job does not cover it. The
checks use synthetic CPU inputs and no GPU, SDK or model download. See
[CONTRIBUTING](../CONTRIBUTING.md#pumita-fork-checks) for local commands.

# Windows H64 release profile

Build the H64-enabled `basalt` and `basalt-device` targets using the pinned
table, then package the source tree whose `bin/` contains those executables:

```powershell
cmake --build build --target basalt basalt-device
python tools/package_release.py --tag v0.7.3 --platform windows-x64 --profile h64 --out dist
```

The ZIP is `dist/basalt-v0.7.3-windows-x64-h64.zip`. Its single top directory
contains `bin/basalt.exe`, `bin/basalt-device.exe`, the existing Python server
and web UI, Python import helpers, profiles, draft vocabularies, requirements,
licenses and docs. It requires neither `basalt-bench.exe` nor
`basalt-vision.exe` and excludes benchmark fixtures. The default `full`
profile is unchanged. The profile is packaging only: it does not compile or
verify H64 support in the supplied executables.

Extract the ZIP, install `requirements.txt` with Python 3.12 or newer, keep
the HIP runtime available as described in the Windows build guide, and run
`./bin/basalt.exe serve <model.basalt> --python <python.exe>` from the extracted
directory. Model weights, a Python environment, and HIP runtime libraries
are supplied separately. No claim of a Windows runtime smoke test follows
from creating an archive with synthetic binaries.

```powershell
python -m unittest discover -s tools -p test_package_release.py -v
```
