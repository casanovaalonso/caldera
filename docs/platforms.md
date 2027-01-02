# Platforms

## AMD Radeon

Caldera uses HIP on Linux and Windows x64. Pick the build for your pack.

| Pack | Build and hardware |
| --- | --- |
| Pumita Qwen4 2.25 (H64) or 2.75 (D275) | Follow the [Windows walkthrough](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-amd-windows.md). The reference setup uses Windows 11 x64, one RX 9070 XT (`gfx1201`, 16 GiB), 32 GiB of RAM, Python 3.12 and the ROCm/HIP 7.2.1 development SDK. |
| General Caldera packs, including Qwen4 STQ | See the [Radeon targets](caldera.md#supported-gpus) and [Linux and Windows quick start](caldera.md#quick-start). The install scripts check for CMake 3.30 or later. |

Both Pumita packs require the [H64 reader](model-file/trellis-h64.md#build-and-test)
with the matching 16 KiB level table. The general HIP presets omit this table.
On gfx1201 the [packed reader](model-file/trellis-h64-prefill.md) is optional.
Its single-client planner can choose blocks up to 4,096 tokens within a
larger context. The [fork guide](../README.md#long-prompts-on-rx-9070-xt)
reports measurements at 66,560 tokens of configured context.

For manual builds, select `-DBASALT_BACKEND=HIP` explicitly. A fresh CMake
configuration defaults to CUDA. See [building and testing](building.md)
for model selection and executable paths.

## Container image

This fork's [Dockerfile](https://github.com/casanovaalonso/caldera/blob/main/Dockerfile) builds a general ROCm/HIP image
without the H64 table. The host needs a compatible Radeon and ROCm driver.
For example, to build for `gfx1201` and serve a configured model locally,
place `basalt_config.json` in `appdata/basalt/` and the pack in `models/`.
Use an absolute path such as `/models/pack.basalt` in the configuration.

```sh
docker build --build-arg BASALT_HIP_ARCHES=gfx1201 -t caldera-hip .
docker run --rm --device=/dev/kfd --device=/dev/dri \
    -v "$PWD/appdata/basalt:/data" -v "$PWD/models:/models:ro" \
    -p 127.0.0.1:8080:8080 caldera-hip
```

The entrypoint starts `basalt serve --config /data/basalt_config.json --host 0.0.0.0`.
The example publishes port 8080 on the host's loopback interface. Match
the container port to `server.port` if you change the default.

## Platform code

OS code lives only behind the [platform layer](architecture/platform-code.md).

## FFmpeg for video

[Video input](running.md#video) loads FFmpeg 6, 7, 8 or 9 shared libraries at
run time (`libavformat`, `libavcodec`, `libavutil` and `libswscale`). On Linux
install the distribution's runtime packages. On Windows put the shared DLLs
beside `basalt.exe` or in a `PATH` directory. The server reports why video
is off if libraries are missing. HIP uses CPU frame decoding. NVDEC applies
to NVIDIA builds.

## Upstream Basalt CUDA reference

The remaining sections describe the upstream NVIDIA builds and their
release archives. For Caldera on Radeon, use the [HIP instructions](#amd-radeon).

Basalt's CUDA configurations target Linux x64 and Windows x64 with NVIDIA
Blackwell (sm_120), and Arm64 with an integrated Blackwell GPU (sm_121)
on Linux DGX Spark and Windows RTX Spark laptops. See [Arm64](arm64.md).

These CUDA builds require a Blackwell primary card. With `-DPEER_ADA=ON` or
`-DPEER_AMPERE=ON`, a second card of sm_89 (Ada) or sm_86 / sm_80 (Ampere) can
hold and compute experts for Flash-Next, GLM-5.3-Flash, DeepSeek or Hy4-flash
in [peer mode](configuration/gpus.md#an-older-peer-card).

| | Linux | Windows | Linux Arm64 | Windows Arm64 |
| --- | --- | --- | --- | --- |
| OS | x86-64, AVX2 (AVX-512 used when present) | Windows 10 1903+ x64 | Armv8.2 with the dot product, an integrated sm_121 GPU | Windows 11 Arm64, the same integrated sm_121 GPU |
| Compiler, build | GCC 13+, CMake 3.24+, Ninja | MSVC 19.44 (VS 2022), CMake 3.24+, Ninja | GCC 13+, CMake 3.24+, Ninja | MSVC 19.44+ (VS 2022 or newer), CMake 3.24+, Ninja |
| CUDA, Python | 13, 3.12+ | 13, 3.12+ | 13, 3.12+ | 13.4+, 3.12+ |

### Release archives

Upstream Basalt's CUDA archives are `basalt-vX.Y.Z-linux-x64.tar.gz`, `basalt-vX.Y.Z-linux-arm64.tar.gz` (the DGX Spark's, built for 12.1),
`basalt-vX.Y.Z-windows-x64.zip` and `basalt-vX.Y.Z-windows-arm64.zip` (the RTX Spark's, likewise built for 12.1):
`bin/` (`basalt`, `basalt-bench`, `basalt-device`, `basalt-vision`), `serve/`, `tools/` (what the server imports), `data/`,
`docs/`, `requirements.txt` and the licences.
They hold no CUDA libraries and no Python environment. Needs:

- An NVIDIA driver of the R580 branch or newer. The x64 and Linux Arm64 archives are built with CUDA 13.0.2, whose Linux minimum is
  580.95.05; NVIDIA publishes no Windows minimum since 13.0, so use a current driver there. The `windows-arm64` archive is built
  with CUDA 13.5.0 and needs a Windows-on-Arm driver of the R616 branch or newer (616.41 is what CUDA 13.4 names), the first with
  CUDA support for RTX Spark devices.
  On Linux, 615 builds before 615.71.09 make every reply loop endlessly: if output loops or looks garbled,
  update the driver before anything else.
- The CUDA 13 runtime libraries (cudart, cuBLAS) on the library path (`PATH` on Windows, where a Windows-on-Arm toolkit keeps
  them in its `bin\arm64` and a CUDA 13.5 x64 toolkit in its `bin\x64`). Without them `basalt.exe` exits at once with no
  message and exit code -1073741515 (0xC0000135, a DLL not found).
- glibc 2.38 and a libstdc++ that provides `GLIBCXX_3.4.32` (GCC 13's), on the Linux archives. Both are built on
  Ubuntu 24.04, so they will not start on Ubuntu 22.04 (glibc 2.35) and fail with
  `version 'GLIBC_2.38' not found` and `version 'GLIBCXX_3.4.32' not found`. Build from source on such a host, or use a
  container image; there is no older-baseline archive. A source build on Ubuntu 22.04 needs GCC 13+ and CMake 3.24+,
  which that release does not ship (it has GCC 11.4 and CMake 3.22), so the toolchain has to be raised first.
- Python 3.12+ with the requirements in a `.venv` at the archive's top directory, which `bin/basalt serve` uses when it is there:

```sh
cd basalt-vX.Y.Z-linux-x64                   # tar xzf the archive first; on Windows unzip it
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

On Windows, run `py -3.12 -m venv .venv` then `.venv\Scripts\pip install -r requirements.txt`. With a configured model,
run `bin/basalt serve --config basalt_config.json`. `bin/basalt-bench` starts the `basalt` beside it and
reads the archive's `data/bench`.

### WSL2

The Linux archive runs under WSL2 on the Windows driver's CUDA libraries (`/usr/lib/wsl/lib`, which forwards to the driver store
under `/usr/lib/wsl/drivers/`).

- A Linux NVIDIA driver package inside the distribution (Ubuntu's `libnvidia-compute-*`, which a CUDA meta-package or unattended
  upgrades can pull in) puts its own `libnvidia-ptxjitcompiler.so.1` in `/usr/lib/x86_64-linux-gnu`. `/usr/lib/wsl/lib` has none,
  so the Windows driver's `libcuda` loads that copy, whose version does not match it, and the engine dies at start with `SIGSEGV`
  inside `cudaGetDeviceCount` (`__cuda_CallJitEntryPoint` in the stack). Remove the package (NVIDIA's WSL guide says not to install
  a Linux driver inside WSL), or put the driver store folder, which holds the matching library, first on the library path:

```sh
export LD_LIBRARY_PATH="$(dirname "$(ls /usr/lib/wsl/drivers/nv_dispi.inf_amd64_*/libnvidia-ptxjitcompiler.so.1 | head -1)"):$LD_LIBRARY_PATH"
```

- WSL2 reports every disk as rotational (`lsblk -d -o NAME,ROTA` shows 1 for SSDs too), so the start-up warning that the n-gram
  table is on a rotational disk appears there whatever the drive is.

### Windows limitations

These notes and measurements apply to upstream CUDA builds on Windows.

- Portable host registrations stay within the visible adapters' DXGI non-local allowances, leaving driver headroom.
  Whole-expert slices retain their own device aliases; the unregistered tail is locked in the working set.
  Qwen and DeepSeek's resident RAM tiers share CUDA host VMM when supported, with ordinary registration as the fallback.
  Allocation-backed pins stay in RAM across SLEEP/WAKE; the expert caches can still return their VRAM.
- The driver charges every GPU allocation and all page-locked RAM to the commit charge (RAM plus page file), so a model
  with experts in RAM can need more commit than it uses RAM. A load that cannot pin its memory says how much commit was
  free; when that is near zero, a larger page file lets it load.
- Large pages need "Lock pages in memory" (Administrators). Without it the engine uses 4 KiB pages and says so at start.
- No shared arena files and no cgroup limits. `--ple-io direct` reads through the file cache.
- `basalt serve` runs the Python server as a child.
- A display-attached GPU can hit the driver's timeout (TDR). Raise `TdrDelay` under `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers`.
- A card that drives the desktop has VRAM that moves between starts, so greedy output can differ run to run. Pin `expert-cache` and raise
  `vram-reserve-mib` for reproducible output.
- Quality is not measured on Windows, and there are no headline benchmark numbers for it. Report Windows problems as issues labelled `windows`.
- CI has no card, so it never runs a `gpu`-labelled test and sees none of the ones that fail everywhere. On the Windows-on-Arm machine
  the archive is built for, the CPU suite passes in full, and the GPU suite's failures are these: three tests weigh output against
  hashes recorded on another machine from inputs drawn with `std::normal_distribution`, whose numbers belong to the standard
  library, and `prefill_mmq_mxfp4_test`'s gate/up check on IQ2_XS and IQ2_S sits at 1.5e-5 against its 1e-5 tolerance; neither is
  re-recorded or retuned from one machine. `gqa_attn_parity`'s frozen hashes have a set for each library's draws and take the MSVC
  one on this machine, so its difference is not the draws: the runs that read the int8 cache answer the recorded bits and the ones
  that read the fp16 cache do not. What looked like an engine failure here was the check's own: `dense_tc_parity`'s
  swiglu-down uploaded its weights and its gate and up with `cudaMemcpy`, which is the legacy stream, and launched them on
  the non-blocking stream the file uses everywhere else, so a pageable copy still in flight raced the launch; the file's
  other two launch sites put a device synchronize first for that reason. #2085 queued the three copies on the launch's own
  stream and the check passes; no engine path was involved.

### Building on Windows

For a Radeon build, use the [AMD Radeon section](#amd-radeon). The upstream
CUDA build uses the following procedure.

From a Developer command prompt for the architecture being built (or after `vcvarsall.bat x64`, `vcvarsall.bat arm64` on an Arm64
machine):

```bat
cmake -S . -B build -G Ninja -DBASALT_BACKEND=CUDA -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DBASALT_MODELS=all
cmake --build build
ctest --test-dir build -L cpu -j 8 --output-on-failure
```

On Arm64 the CUDA architecture defaults to 121 and CUDA 13.4 or newer is needed, the first with Windows-on-Arm support
([arm64](arm64.md)). An x64 prompt on an Arm64 machine builds an x86-64 binary, which then refuses that GPU at start.

The executables land in `bin/` whatever the generator is (a Visual Studio generator would otherwise put them in `bin/Release`, away from `data/`).

`-DBASALT_MODELS` is required here as everywhere: `all`, or the ids of the models you want ([building](building.md#building-only-some-models)).

If tests fail to create fixtures, point `TEMP` and `TMP` into the build tree. CUDA 13.2+ headers need `/Zc:preprocessor`; the CMakeLists
passes it to nvcc's host compiler.

### Numerics across the two builds

The CPU expert kernels are compiled by MSVC on Windows and GCC on Linux, AVX2 and AVX-512 on x86-64 and NEON on Arm64. On one
commit, `expert_parity` and `pool_test` give 0 failures on both, and the pool output matches the serial run bit for bit.

Greedy tokens can differ across the builds. One build matches itself run to run, so the difference is the host compiler's CPU expert code. Quality of the Windows build has not been run ([quality](precision/quality-suite.md)).
