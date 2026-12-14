# Caldera

Caldera is a local LLM inference engine for AMD Radeon RDNA 2, RDNA 3, RDNA 3.5, and RDNA 4 GPUs on Linux (ROCm) and Windows (HIP SDK). It is ported and optimized from [jesdga95/basalt](https://github.com/jesdga95/basalt) (MIT) with native HIP and WMMA kernels.

Caldera runs dense and mixture-of-experts (MoE) `.basalt` packs on a single Radeon GPU, keeping experts that do not fit in VRAM in system RAM, and optionally across multiple GPUs in peer or split mode. The server exposes OpenAI-compatible (`/v1/chat/completions`, `/v1/models`) and Anthropic-compatible (`/v1/messages`) HTTP APIs alongside a built-in web UI.

## Supported GPUs

| Target | Architecture | Products | Typical VRAM |
| --- | --- | --- | --- |
| `gfx1201` | RDNA 4 | Radeon RX 9070 XT, Radeon RX 9070, Radeon AI PRO R9700 | 16 GB / 32 GB |
| `gfx1200` | RDNA 4 | Radeon RX 9060 XT | 8 GB / 16 GB |
| `gfx1151` | RDNA 3.5 | Ryzen AI Max+ 395 (Radeon 8060S) | Up to 96 GB unified |
| `gfx1150` | RDNA 3.5 | Ryzen AI 9 HX 370 (Radeon 890M) | Unified |
| `gfx1100` | RDNA 3 | Radeon RX 7900 XTX, Radeon RX 7900 XT, Radeon PRO W7900 | 20 GB / 24 GB / 48 GB |
| `gfx1101` | RDNA 3 | Radeon RX 7800 XT, Radeon RX 7700 XT | 12 GB / 16 GB |
| `gfx1102` | RDNA 3 | Radeon RX 7600 XT, Radeon RX 7600 | 8 GB / 16 GB |
| `gfx1030` | RDNA 2 | Radeon RX 6900 XT, Radeon RX 6800 XT, Radeon RX 6800, Radeon PRO V620 | 16 GB / 32 GB |
| `gfx1031` | RDNA 2 | Radeon RX 6700 XT, Radeon RX 6750 XT | 12 GB |
| `gfx1032` | RDNA 2 | Radeon RX 6600 XT, Radeon RX 6600 | 8 GB |

## Requirements

- **Linux x86-64**: ROCm 7.x or newer (`hipcc`, `rocblas`, `hipblaslt`), CMake 3.30+, Ninja, GCC 13+ or Clang 18+, and `uv` (or let CMake fetch `uv`).
- **Windows 10/11 x64**: AMD HIP SDK 7.x or newer (`HIP_PATH` set), CMake 3.30+, Ninja or Visual Studio 2022+ (C++ workload), and `uv`.
- **System RAM**: Enough host RAM to hold MoE experts that spill out of VRAM (32 GB+ recommended for 35B MoE models, 64 GB+ for Flash-Next and DeepSeek).

## Quick start

### One-command install (Linux)

Auto-detects your Radeon GPU target via `rocm_agent_enumerator`, builds all models, creates `bin/caldera` and `bin/caldera-bench` symlinks, and runs `doctor`:

```sh
git clone https://github.com/yassinsolim/caldera && cd caldera
./scripts/install.sh
```

Build a fat binary covering all RDNA 2, RDNA 3, RDNA 3.5, and RDNA 4 targets:

```sh
./scripts/install.sh --all-rdna
```

### One-command install (Windows PowerShell)

```powershell
git clone https://github.com/yassinsolim/caldera
cd caldera
.\scripts\install.ps1
```

Specify a target explicitly or build for all supported RDNA targets:

```powershell
.\scripts\install.ps1 -Arch gfx1201
.\scripts\install.ps1 -AllRdna
```

### CMake workflow presets

You can also invoke CMake presets directly without the install scripts:

```sh
cmake --workflow --preset hip-release    # default HIP release build (gfx1201;gfx1100;gfx1101)
cmake --workflow --preset hip-rdna4      # gfx1200;gfx1201
cmake --workflow --preset hip-rdna35     # gfx1150;gfx1151
cmake --workflow --preset hip-rdna3      # gfx1100;gfx1101;gfx1102
cmake --workflow --preset hip-rdna2      # gfx1030;gfx1031;gfx1032
cmake --workflow --preset hip-all-rdna   # all supported RDNA 2 / 3 / 3.5 / 4 targets
```

To build a single model architecture instead of all models:

```sh
cmake --preset hip-release -DBASALT_MODELS=qwen4exp && cmake --build --preset hip-release
```

## Verify your setup

Run `doctor` to verify the GPU, ROCm/HIP runtime, BLAS libraries, and Python server environment:

```sh
bin/caldera doctor
```

`bin/basalt doctor` is identical (`bin/caldera` is a symlink/wrapper to `bin/basalt`).

## Download a model

Caldera uses standard `.basalt` packs from Hugging Face. Download Qwen4-35B-A3B into `models/`:

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

Other recommended packs:

```sh
# Gemma 4 26B A4B (MoE, vision)
uv tool run --from huggingface-hub hf download jesdga/Gemma-4-Basalt Gemma-4-26B-A4B-it-NVFP4-F8.basalt --local-dir models

# Qwen3.8 27B (dense, vision)
uv tool run --from huggingface-hub hf download jesdga/Qwen3.8-27B-Basalt Qwen3.8-27B-QUASAR-NVFP4.basalt --local-dir models

# Qwen3.8 Flash-Next (MoE, vision)
uv tool run --from huggingface-hub hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-NVFP4-DQ6_K.basalt --local-dir models

# DeepSeek V4.1 Flash (MoE, vision)
uv tool run --from huggingface-hub hf download jesdga/DeepSeek-V4.1-Flash-1017-Basalt DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt --local-dir models
```

## Run the server

Ready-to-use Basalt v2 configs live in `examples/`:

- `examples/config-16gb.json` (RX 9070 XT, RX 9070, RX 9060 XT 16 GB, RX 7800 XT)
- `examples/config-20gb.json` (RX 7900 XT)
- `examples/config-24gb.json` (RX 7900 XTX, PRO W7900, AI PRO R9700, PRO V620)
- `examples/config-strix-halo.json` (Ryzen AI Max+ 395 / Radeon 8060S unified memory)

Start the server on Linux:

```sh
bin/caldera serve --config examples/config-16gb.json
```

Start the server on Windows:

```powershell
.\bin\caldera.cmd serve --config examples\config-16gb.json
```

Wait for `loaded` in the console log, or poll `http://127.0.0.1:8080/health`.

### Test the OpenAI API

Linux / macOS (`curl`):

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

Windows (PowerShell):

```powershell
$body = '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

### Test the Anthropic API

```sh
curl -sS http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"qwen4","max_tokens":32,"messages":[{"role":"user","content":"Reply with the word ready."}]}'
```

Interactive API docs are served at `http://127.0.0.1:8080/docs` (Swagger UI) and `http://127.0.0.1:8080/redoc` (ReDoc).

## Supported models

| Model | Type | Context | Drafter | Images | Pack |
| --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | MoE | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) |
| Gemma 4 (26B A4B, 31B, 12B) | MoE / Dense | 262K | Assistant | 26B A4B, 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) |
| Qwen3.8-27B | Dense | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) |
| Qwen3.8-Flash-Next | MoE | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) |
| DeepSeek-V4.1-Flash | MoE | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) |
| Qwen3.6-35B-A3B | MoE | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) |
| Inkling 2 Mini | MoE | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) |
| Hy4-flash | MoE | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) |
| ERNIE-5.5-Flash | MoE | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) |
| GLM-5.3-Flash | MoE | Pack native | next-n (off) | no | Convert from GGUF |

## Verified Multi-GPU Benchmarks

All numbers below were measured on real AMD Radeon hardware with `bin/caldera-bench` (tokens/second). Columns report prompt processing at 4K and 16K (`pp4096`, `pp16384`) and token generation on conversational and structured fixtures (`tg conv`, `tg struct`).

```sh
bin/caldera-bench models/Qwen4-35B-A3B-NVFP4.basalt
```

### RDNA 4 (`gfx1201`) - AMD Radeon RX 9070 XT 16 GB (Windows 11, HIP SDK)

| Model | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) | tg struct (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-4-12B-it-F8 | 5,377 (pk 5,501) | 4,721 | - | - |
| Gemma-4-26B-A4B-it-NVFP4-F8 | 7,762 (pk 7,806) | 6,777 | 166 (pk 184.4) | - |
| Inkling-2-Mini-NVFP4-MX8 | 4,376 | 4,292 | 84 | - |
| Qwen4-35B-A3B-STQ-3.000bpw-16GB | - | 7,041 | - | 385 |
| Qwen4-35B-A3B-NVFP4 | - | 8,213 | - | 367 |

### RDNA 4 (`gfx1201`) - AMD Radeon RX 9070 XT 16 GB (Linux, ROCm 7.2)

| Model | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) | tg struct (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-4-12B-it-F8 | 4,867 | 4,293 | 89.3 | 155.3 |
| Gemma-4-26B-A4B-it-NVFP4-F8 | 6,181 | 5,581 | 155.8 | 139.5 |
| Inkling-2-Mini-NVFP4-MX8 | 3,872 | OOM (16K KV) | 81.7 | 152.3 |
| Qwen4-35B-A3B-STQ-3.000bpw-16GB | 3,838 | 5,886 | 155.1 | 307.4 |
| Qwen4-35B-A3B-NVFP4 | 6,870 | 7,657 | 142.0 | 295.1 |

### RDNA 4 (`gfx1201`) - AMD Radeon AI PRO R9700 32 GB (Linux, ROCm 7.2)

| Model | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) | tg struct (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-4-12B-it-F8 | 4,821 | 4,256 | 89.4 | 148.8 |
| Gemma-4-26B-A4B-it-NVFP4-F8 | 6,969 | 6,155 | 142.3 | 144.2 |
| Inkling-2-Mini-NVFP4-MX8 | 4,105 | 4,114 | 90.7 | 188.9 |
| Qwen3.8-27B-QUASAR-NVFP4 | 1,139 | 1,133 | 58.6 | 173.2 |
| Qwen4-35B-A3B-STQ-3.000bpw-16GB | 1,456 | 4,266 | 127.7 | 303.8 |
| Qwen4-35B-A3B-NVFP4 | 7,189 | 7,241 | 161.3 | 318.4 |

### RDNA 4 (`gfx1200`) - AMD Radeon RX 9060 XT 16 GB (Linux, ROCm 7.x)

| Model | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) | tg struct (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-4-12B-it-F8 | 2,624 | 2,286 | 52.2 | 88.4 |
| Gemma-4-26B-A4B-it-NVFP4-F8 | 3,784 | 3,379 | 68.8 | 89.7 |
| Inkling-2-Mini-NVFP4-MX8 | 1,373 | 2,230 | 49.9 | 131.8 |
| Qwen4-35B-A3B-STQ-3.000bpw-16GB | 2,435 | 3,556 | 79.0 | 186.6 |
| Qwen4-35B-A3B-NVFP4 | 4,034 | 4,196 | 75.0 | 122.9 |

### RDNA 3 (`gfx1100`) - AMD Radeon RX 7900 XTX 24 GB (Linux, ROCm 7.2)

| Model | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) | tg struct (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-4-12B-it-F8 | 2,698 | 2,295 | 74.5 | 68.0 |
| Gemma-4-26B-A4B-it-NVFP4-F8 | 5,538 | 4,543 | 158.6 | 138.4 |
| Inkling-2-Mini-NVFP4-MX8 | 3,993 | 4,004 | 97.7 | 222.3 |
| Qwen3.8-27B-QUASAR-NVFP4 | 1,113 | 1,137 | 55.5 | 173.1 |
| Qwen4-35B-A3B-STQ-3.000bpw-16GB | 4,069 | 5,833 | 169.6 | 347.0 |
| Qwen4-35B-A3B-NVFP4 | 537 | 525 | 172.8 | 368.6 |

### RDNA 3 (`gfx1100`) - AMD Radeon RX 7900 XT 20 GB (Linux, ROCm 7.1)

| Model | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) |
| --- | ---: | ---: | ---: |
| Gemma-4-12B-it-F8 | 2,597 | 2,175 | - |
| Gemma-4-26B-A4B-it-NVFP4-F8 | 5,413 | 4,323 | 146.4 |
| Inkling-2-Mini-NVFP4-MX8 | 3,918 | 3,620 | - |
| Qwen3.8-27B-QUASAR-NVFP4 | 1,188 | - | - |
| Qwen4-35B-A3B-STQ-3.000bpw-16GB | 3,852 | 5,269 | 181 (pk 189.4) |

### RDNA 3 (`gfx1101`) - AMD Radeon RX 7800 XT 16 GB (Linux, ROCm 7.x)

| Model | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) | tg struct (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-4-12B-it-F8 | 1,697 | 1,426 | 51.1 | 47.4 |
| Gemma-4-26B-A4B-it-NVFP4-F8 | 3,604 | 2,867 | 105.6 | 92.8 |
| Inkling-2-Mini-NVFP4-MX8 | 1,983 | 2,589 | 81.1 | 171.4 |
| Qwen4-35B-A3B-STQ-3.000bpw-16GB | 2,867 | 3,644 | 135.1 | 268.8 |
| Qwen4-35B-A3B-NVFP4 | 322 | 293 | 131.3 | 273.7 |

### RDNA 3.5 (`gfx1150`) - AMD Ryzen AI 9 HX 370 / Radeon 890M (15.35 GB HSA pool, Linux, ROCm 7.x)

| Model | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) | tg struct (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-4-12B-it-F8 | 369 | 313 | 12.2 | 11.3 |

### RDNA 2 (`gfx1030`) - AMD Radeon PRO V620 32 GB (Linux, ROCm 7.0.1)

Same RDNA 2 ISA as Radeon RX 6700 XT, RX 6800, RX 6800 XT, and RX 6900 XT.

| Model | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) | tg struct (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-4-12B-it-F8 | 224 | 243 | 16 | 19 |
| Gemma-4-26B-A4B-it-NVFP4-F8 | 704 | 633 | 37 | 45 |
| Inkling-2-Mini-NVFP4-MX8 | - | - | 43.4 | - |

## Credits

Caldera builds directly on the work of the open-source local inference community:

- **[Basalt](https://github.com/jesdga95/basalt)** (MIT): upstream inference engine, `.basalt` pack format, server, and model adapters.
- **[Strata](https://github.com/Niko1221/Strata)** (MIT): the project Basalt forked.
- **[Infernix](https://github.com/Wallawalla47/Infernix)** (Apache-2.0): adapted inference kernels.
- **[ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT): quantization formats and foundational kernels.
- **[NInfer](https://github.com/Neroued/ninfer)** (Apache-2.0): adapted FP8, int8, and expert kernels.

Model checkpoints and packs belong to their respective authors (Qwen, Google, DeepSeek, Tencent, Thinking Machines Lab, Baidu, Unsloth, NVIDIA, QUASAR-QAT, z-lab) under the licenses on their model cards. See `THIRD_PARTY_LICENSES` for full third-party notices.

## License

MIT License. See [LICENSE](LICENSE).
