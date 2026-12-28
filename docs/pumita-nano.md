# Mistral 5 Nano on one Radeon

Experimental text-only path for the NemoChonk Nano 95B A7B Preview checkpoint at
`001e8a39c5a0559a4da5683056bcc5547f0a2a18`. Use the Pumita adapter and
its matching calibration captures. The 2.25 bits per weight apply to the routed
target matrices. The resulting pack is about 31.06 GiB.
This is a distinct reader and conversion path from the two official Qwen4
Pumita packs. The Qwen4 kit's registered-model CLI and regression panel do not
validate a Nano pack. Use the commands below with a compatible Pumita source
checkout and a Caldera build containing `mistral5`; record both revisions.

## Build and convert

Use an x64 Visual Studio developer shell with Ninja, Python, CMake and the
ROCm 7.2.1 SDK on PATH. Set HIP_PATH and ROCM_PATH to the SDK root. The
example assumes Pumita is checked out beside Caldera and the Python
environment includes Pumita and NumPy. Use a fresh build directory.

```powershell
$sdk = $env:HIP_PATH.Replace('\','/')
$llvm = "$sdk/lib/llvm/bin"
$env:HIPFLAGS = "--rocm-path=$sdk --hip-path=$sdk --rocm-device-lib-path=$sdk/lib/llvm/amdgcn/bitcode"
$table = (Resolve-Path ../pumita/formats/trellis-h64-v1/levels.f32le).Path
cmake -S . -B build/nano -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON `
  -DBASALT_MODELS=mistral5 -DBASALT_BACKEND=HIP -DBASALT_H64_CPU_AVX2=ON `
  "-DBASALT_H64_TABLE=$table" -DBASALT_HIP_ARCHES=gfx1201 -DCMAKE_HIP_ARCHITECTURES=gfx1201 `
  "-DCMAKE_C_COMPILER=$llvm/clang.exe" "-DCMAKE_CXX_COMPILER=$llvm/clang++.exe" `
  "-DCMAKE_HIP_COMPILER=$llvm/clang++.exe" "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$sdk" "-DCMAKE_PREFIX_PATH=$sdk"
cmake --build build/nano --target basalt basalt-device trellis_nano_cpu trellis_nano_gpu `
  mistral5_kernels_parity mistral5_sdsa_parity pool_native_test expert_plan_width_test
```

Select the RX 9070 XT using HIP_VISIBLE_DEVICES. Check the actual card in
`bin/basalt-device.exe --selftest` and the architecture in the GPU test.
The ordinal can change between HIP installations. With the intended card selected:

```powershell
ctest --test-dir build/nano -R '^(trellis_nano_cpu|trellis_nano_gpu|mistral5_kernels_parity|mistral5_sdsa_parity|pool_native_test|expert_plan_width_test)$' --output-on-failure
python -m unittest discover -s tools/convert -p 'test_mistral5_*.py'
```

Supply the original snapshot directory (including Tekken), the completed
Nano H64 export directory and the original **fit** captures used to encode it.
The writer checks the source identity, matrices and codebook. Reserve at
least 32 GiB of additional disk space. The destination must be new.

```powershell
$model = 'Nano-Pumita.basalt'
python tools/convert/mistral5_nano.py --checkpoint $checkpoint --experts $experts `
  --captures $captures --table $table --out $model
```

Each of the 28 routed layers has 512 experts. A pair of matrices consists of
an up projection (4096 by 768) followed by a down projection (768 by 4096).
Each uses 18 bytes per 64 weights. The activation is squared ReLU after a
tanh clamp of 16. The optional draft layer retains MXFP4. The dense path
rounds unscaled matrices to MXFP8 where the reader requires it. This can
change logits relative to an evaluation that kept those tensors in BF16.

## Decode a fixture

This is a diagnostic placement for 16 GiB VRAM and 32 GiB host RAM. It
keeps 200 experts per layer on the card and 210 in the host tier. The other
102 are file-backed. Leave the file available. Adjust the placement if
the memory guard refuses to load. Verify the device, placement, AVX2
decoder and host/GPU counts in stderr. Prompt reads use small windows
because the large-chunk expert staging path expects MXFP4.

```powershell
$ids = ((Get-Content data/bench/mistral5/conv.ids) -join ',')
foreach ($spec in 0,4) {
  @("GEN 128 temperature=0 $ids", "QUIT") | bin/basalt.exe --serve --model $model `
    --gpu 0 --expert-profile data/profiles/mistral5-72x512.prof --max-context 1024 `
    --prompt-cache 0 --eos-ids 2 --reproducible --spec $spec `
    --diag-tier-vram 200 --diag-tier-ram 210 --diag-tier-frozen
}
```

Use `--spec 0` as the greedy control. With `--spec 4`, Caldera can propose
up to three drafts per window and use suffix lookup. The draft model
may omit off-card experts. The target verifies the window with the hybrid
path. Check the draft counts in `DONE` and compare every emitted `T` ID,
including thought tokens. Use the same input IDs and temperature zero.

The Mistral routing observer keeps RAM slots stable while CPU workers
read them. File-backed misses use the mapped pack and the OS page cache.
`--diag-tier-frozen` alone does not protect RAM slots against refills.

For a smaller RAM allocation, replace 210 with 86 in both commands.
With that placement (200 GPU, 86 RAM, 226 file), a local RX 9070 XT
check ran four fresh processes in order 0, 4, 4, 0. Each emitted the same
24 warm-up IDs and three sets of 128 generated IDs. A separate pair also
matched through the stop token. Repeat the check after changing placement,
drivers or sampling. Matching greedy IDs does not establish logit equality.

For a separate diagnostic run, add `--decode-timing --draft-log windows.log`
to the serve command. Use a fresh log path for each process. The file is
opened in append mode. The timing line on stderr separates verification,
commit and drafting in milliseconds per window. Each `R` starts a request.
For each `W`, the first three numbers are the number of verified rows
(including the anchor), accepted drafts and whether suffix lookup supplied
the proposals. Divide the total generated tokens by the total decode time
from `DONE` to compare modes. A higher acceptance fraction alone does not
imply faster generation. Keep timing diagnostics out of headline speed runs.
`--reproducible` disables the timing-based window policy. Measure interactive
settings separately without that flag and recheck all output IDs.
