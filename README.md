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

Caldera uses standard `.basalt` packs from Hugging Face. Verified packs are hosted in the [Caldera Models](https://huggingface.co/collections/yassinsolim/caldera-models-6b207be73ce4a32cf3c4767b) collection across four family repositories:

- [yassinsolim/Gemma-4-Caldera](https://huggingface.co/yassinsolim/Gemma-4-Caldera) (`Gemma-4-12B-it-F8.basalt`, `Gemma-4-26B-A4B-it-NVFP4-F8.basalt`)
- [yassinsolim/Qwen4-35B-A3B-Caldera](https://huggingface.co/yassinsolim/Qwen4-35B-A3B-Caldera) (`Qwen4-35B-A3B-NVFP4.basalt`, `Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt`)
- [yassinsolim/Qwen3.8-27B-Caldera](https://huggingface.co/yassinsolim/Qwen3.8-27B-Caldera) (`Qwen3.8-27B-QUASAR-NVFP4.basalt`)
- [yassinsolim/Inkling-2-Mini-Caldera](https://huggingface.co/yassinsolim/Inkling-2-Mini-Caldera) (`Inkling-2-Mini-NVFP4-MX8.basalt`)

Download Qwen4-35B-A3B into `models/`:

```sh
uv tool run --from huggingface-hub hf download yassinsolim/Qwen4-35B-A3B-Caldera Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

Other recommended packs:

```sh
# Gemma 4 26B A4B (MoE, vision)
uv tool run --from huggingface-hub hf download yassinsolim/Gemma-4-Caldera Gemma-4-26B-A4B-it-NVFP4-F8.basalt --local-dir models

# Gemma 4 12B (dense)
uv tool run --from huggingface-hub hf download yassinsolim/Gemma-4-Caldera Gemma-4-12B-it-F8.basalt --local-dir models

# Qwen3.8 27B (dense, vision)
uv tool run --from huggingface-hub hf download yassinsolim/Qwen3.8-27B-Caldera Qwen3.8-27B-QUASAR-NVFP4.basalt --local-dir models

# Inkling 2 Mini (MoE, vision)
uv tool run --from huggingface-hub hf download yassinsolim/Inkling-2-Mini-Caldera Inkling-2-Mini-NVFP4-MX8.basalt --local-dir models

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
| Qwen4-35B-A3B | MoE | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/yassinsolim/Qwen4-35B-A3B-Caldera) |
| Gemma 4 (26B A4B, 31B, 12B) | MoE / Dense | 262K | Assistant | 26B A4B, 31B | [Hugging Face](https://huggingface.co/yassinsolim/Gemma-4-Caldera) |
| Qwen3.8-27B | Dense | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/yassinsolim/Qwen3.8-27B-Caldera) |
| Qwen3.8-Flash-Next | MoE | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) |
| DeepSeek-V4.1-Flash | MoE | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) |
| Qwen3.6-35B-A3B | MoE | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) |
| Inkling 2 Mini | MoE | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/yassinsolim/Inkling-2-Mini-Caldera) |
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

Same RDNA 2 ISA as Radeon RX 6700 XT, RX 6800, RX 6800 XT, and RX 6900 XT. Uses native `v_dot2_f32_f16` register-tiled prefill GEMMs, NVFP4 MoE, direct LDS FlashAttention, and coalesced 4-lane FP8 decode kernels.

| Model | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) | tg struct (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-4-12B-it-F8 | 944 | - | 41.8 | 53.2 |
| Gemma-4-26B-A4B-it-NVFP4-F8 | 2,029-2,146 | 1,298 | - | 84.1 |
| Inkling-2-Mini-NVFP4-MX8 | - | - | 43.4 | - |

### Comparison vs llama.cpp (ROCm/HIP)

Measured against `llama.cpp` (`2b4e7f6`, `-DGGML_HIP=ON`, `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 4096,16384 -n 128`, with `-ot ".ffn_.*_exps.=CPU"` where `-ngl 99` OOMs) on identical hardware using matching GGUF quantizations (`Gemma-4-12B-it Q8_0` vs `F8`, `Gemma-4-26B-A4B Q4_K_M` vs `NVFP4-F8`, `Qwen4-35B-A3B IQ3_XXS` vs `STQ-3.0bpw-16GB`, `Qwen4-35B-A3B Q4_K_M` vs `NVFP4`).

#### RDNA 4 (`gfx1201` / `gfx1200`)

RDNA 4 (`gfx1201` / `gfx1200`) prefill kernels (`fp8_gemm`, `moe_fp4`, `attn_mma`) include a +1.2% to +1.7% prefill optimization pass over the baseline numbers below.

| GPU | Model | llama.cpp (pp4096 / pp16384 / tg) | Caldera (pp4096 / pp16384 / tg conv-struct) | Speedup (pp4096 / pp16384 / tg) |
| --- | --- | --- | --- | --- |
| Radeon AI PRO R9700 32 GB | Gemma-4-12B | 2,785 / 1,989 / 36.1 | 4,821 / 4,256 / 89.4-148.8 | 1.73x / 2.14x / 2.48x-4.12x |
| Radeon AI PRO R9700 32 GB | Gemma-4-26B-A4B | 4,042 / 2,998 / 93.9 | 6,969 / 6,155 / 142.3-144.2 | 1.72x / 2.05x / 1.52x-1.54x |
| Radeon AI PRO R9700 32 GB | Qwen4-35B 3-bit | 208 / 308 / 57.9 | 1,456 / 4,266 / 127.7-303.8 | 7.0x / 13.9x / 2.20x-5.24x |
| Radeon AI PRO R9700 32 GB | Qwen4-35B 4-bit | 240 / 279 / 42.1 | 7,189 / 7,241 / 161.3-318.4 | 30.0x / 26.0x / 3.83x-7.56x |
| RX 9070 XT 16 GB (Linux) | Gemma-4-12B | 2,808 / 2,011 / 37.9 | 4,867 / 4,293 / 89.3-155.3 | 1.73x / 2.14x / 2.35x-4.09x |
| RX 9070 XT 16 GB (Linux) | Gemma-4-26B-A4B | OOM at -ngl 99; 1,411 / 1,300 / 27.2 CPU exps | 6,181 / 5,581 / 155.8-139.5 | 4.38x / 4.29x / 5.72x |
| RX 9070 XT 16 GB (Linux) | Qwen4-35B 3-bit | 100 / 199 / 57.4 GTT | 3,838 / 5,886 / 155.1-307.4 | 38.4x / 29.5x / 2.70x-5.35x |
| RX 9070 XT 16 GB (Linux) | Qwen4-35B 4-bit | OOM at -ngl 99; 166 / 245 / 15.2 CPU exps | 6,870 / 7,657 / 142.0-295.1 | 41.4x / 31.3x / 9.3x-19.4x |
| RX 9060 XT 16 GB | Gemma-4-12B | 1,507 / 1,083 / 22.2 | 2,624 / 2,286 / 52.2-88.4 | 1.74x / 2.11x / 2.35x-3.98x |
| RX 9060 XT 16 GB | Gemma-4-26B-A4B | OOM at -ngl 99; 806 / 715 / 23.1 CPU exps | 3,784 / 3,379 / 68.8-89.7 | 4.69x / 4.72x / 2.98x-3.89x |
| RX 9060 XT 16 GB | Qwen4-35B 3-bit | 1,886 / 1,734 / 47.1 GTT | 2,435 / 3,556 / 79.0-186.6 | 1.29x / 2.05x / 1.68x-3.96x |
| RX 9060 XT 16 GB | Qwen4-35B 4-bit | OOM at -ngl 99; 747 / 733 / 21.4 CPU exps | 4,034 / 4,196 / 75.0-122.9 | 5.40x / 5.73x / 3.51x-5.76x |

#### RDNA 3 (`gfx1100` / `gfx1101`)

RDNA 3 (`gfx1100` / `gfx1101` / `gfx1102`) FP8 prefill kernels (`fp8_gemm`) include an adaptive `BN=256` WMMA tiling pass (+1.3% to +1.4% on Gemma-4-12B, +0.5% to +0.8% on Gemma-4-26B-A4B, and up to +27% on standalone `[5120 x 6144]` FP8 GEMM) over the baseline numbers below.

| GPU | Model | llama.cpp (pp4096 / pp16384 / tg) | Caldera (pp4096 / pp16384 / tg conv-struct) | Speedup (pp4096 / pp16384 / tg) |
| --- | --- | --- | --- | --- |
| RX 7900 XTX 24 GB | Gemma-4-12B | 2,042 / 1,676 / 50.2 | 2,698 / 2,295 / 74.5-68.0 | 1.32x / 1.37x / 1.48x |
| RX 7900 XTX 24 GB | Gemma-4-26B-A4B | 3,321 / 2,725 / 111.5 | 5,538 / 4,543 / 158.6-138.4 | 1.67x / 1.67x / 1.42x |
| RX 7900 XTX 24 GB | Qwen4-35B 3-bit | 199 / 212 / 67.6 GTT | 4,069 / 5,833 / 169.6-347.0 | 20.5x / 27.5x / 2.51x-5.14x |
| RX 7900 XTX 24 GB | Qwen4-35B 4-bit | 218 / 161 / 49.9 GTT | 537 / 525 / 172.8-368.6 | 2.46x / 3.25x / 3.46x-7.38x |
| RX 7800 XT 16 GB | Gemma-4-12B | 1,279 / 1,049 / 32.1 | 1,697 / 1,426 / 51.1-47.4 | 1.33x / 1.36x / 1.59x |
| RX 7800 XT 16 GB | Gemma-4-26B-A4B | OOM at -ngl 99; 807 / 755 / 23.1 CPU exps | 3,604 / 2,867 / 105.6-92.8 | 4.47x / 3.80x / 4.58x |
| RX 7800 XT 16 GB | Qwen4-35B 3-bit | 116 / 160 / 46.7 GTT | 2,867 / 3,644 / 135.1-268.8 | 24.8x / 22.8x / 2.89x-5.75x |
| RX 7800 XT 16 GB | Qwen4-35B 4-bit | OOM at -ngl 99; 111 / 140 / 15.5 CPU exps | 322 / 293 / 131.3-273.7 | 2.91x / 2.09x / 8.5x-17.7x |

#### RDNA 3.5 (`gfx1150`) & RDNA 2 (`gfx1030`)

| GPU | Model | llama.cpp (pp4096 / pp16384 / tg) | Caldera (pp4096 / pp16384 / tg conv-struct) | Speedup / Notes |
| --- | --- | --- | --- | --- |
| Ryzen AI 9 HX 370 / Radeon 890M | Gemma-4-12B | 243 / 200 / 7.05 | 369 / 313 / 12.2-11.3 | 1.52x / 1.56x / 1.73x |
| Radeon PRO V620 32 GB (RDNA 2) | Gemma-4-12B | 1,141 / 976 / 27.9 | 944 / - / 41.8-53.2 | 0.83x / - / 1.50x-1.91x (`v_dot2_f32_f16` + LDS FlashAttention + coalesced FP8 decode) |
| Radeon PRO V620 32 GB (RDNA 2) | Gemma-4-26B-A4B | 2,005 / 1,756 / 80.4 | 2,029-2,146 / 1,298 / 84.1 (struct) | 1.01x-1.07x / 0.74x / 1.05x (`v_dot2_f32_f16` + NVFP4 MoE + coalesced FP8 decode) |

### Comparison vs Strata (ROCm/HIP, Qwen4-35B-A3B on 32 GB Radeon AI PRO R9700)

Measured live on a 32 GB Radeon AI PRO R9700 (`gfx1201`):

| Engine / Config | VRAM | pp4096 (tok/s) | pp16384 (tok/s) | tg (tok/s) |
| --- | ---: | ---: | ---: | --- |
| Caldera (`NVFP4.basalt`) | 19.6 GiB | 6,227 | 6,746 | 107.9 (conv) / 309.9 (struct) (speculative ON); 40.7 (conv) / 88.6 (struct) (`--spec 0`) |
| Caldera (`STQ-3.000bpw-16GB.basalt`) | 14.1 GiB | 4,526 | 6,213 | 112.2 (conv) / 314.4 (struct) (speculative ON); 88.1 (conv) / 39.8 (struct) (`--spec 0`) |
| Strata `0.1.79` (HIP `rx9070`, `UD-Q4_K_XL` `q4_lite` + `--ple-gguf`, 100% VRAM expert cache, `experts_streamed=0`) | ~28.6 GiB | 5,722 - 6,230 | 6,030 | 185.1 - 185.2 (`struct`, `--spec 2`) |
| `llama.cpp` (ROCm/HIP, `IQ3_XXS.gguf`) | 26.0 GiB | 2,614 | 2,456 | 30.2 |

Caldera leads on prefill (`6,227 / 6,746` vs `5,722 - 6,230 / 6,030` tok/s), beats Strata by `1.67x - 1.70x` on speculative structured decode (`310 - 314` vs `185` tok/s), and uses `9 GiB` less VRAM (`19.6 GiB` vs `28.6 GiB`, or `14.1 GiB` for STQ 3-bit).

### Quantization Quality vs Speed (Qwen4-35B-A3B, WikiText-2)

Evaluated on `wiki.test.raw` (20 chunks x 512 tokens = 10,240 tokens, 5,120 scored) on a 32 GB Radeon AI PRO R9700:

| Engine / Quant | PPL | KLD vs `Q4_K_M` | Top-1 | Footprint / Placement |
| --- | ---: | ---: | ---: | --- |
| `llama.cpp Q4_K_M` (reference) | `7.3780` | `0.0000` | `100.0%` | Spills to CPU (`91.4 s/pass`) |
| **Caldera `NVFP4`** | **`7.4048`** (`+0.45%`) | **`0.0922`** (half of `IQ3_XXS`) | **`87.78%`** | Fits 100% in VRAM (`19.6 GiB`) |
| **Caldera `STQ-3.0bpw` (16 GB)** | `7.6582` | **`0.1442`** (`-21%` vs `IQ3_XXS`) | **`85.00%`** | Fits in 16 GB (`14.1 GiB`) |
| `llama.cpp IQ3_XXS` | `7.6187` | `0.1821` | `83.31%` | `26.0 GiB` VRAM |

### Concurrent Serving Throughput (N = 1, 2, 4, 8 on 32 GB Radeon AI PRO R9700)

Aggregate output tok/s (`~600`-token prompt, `128` output tokens, `basalt serve` with HTTP/1.1 chunked SSE vs `llama-server` ROCm/HIP `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -np 8`):

| Model (`Caldera` vs `llama-server`) | N=1 | N=2 | N=4 | N=8 | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`Gemma-4-12B`** (`F8` vs `Q8_0`) | **`66.5`** vs `33.0` (`2.02x`) | **`99.7`** vs `58.8` (`1.70x`) | **`132.8`** vs `58.0` (`2.29x`) | **`155.7`** vs `147.2` (`1.06x`) | `13.1-14.1` vs `13.8-13.9 GiB` |
| **`Gemma-4-26B-A4B`** (`NVFP4-F8` vs `Q4_K_M`) | **`94.9`** vs `78.4` (`1.21x`) | **`146.2`** vs `118.6` (`1.23x`) | **`135.9`** vs `110.4` (`1.23x`) | `160.4` vs **`209.2`** (`0.77x`) | **`15.9-16.6`** vs `17.5-17.6 GiB` |

`basalt serve` leads across all concurrencies on dense 12B and at `N=1..4` on 26B-A4B with `1.1-1.5 GiB` less VRAM, while `llama-server` scales ahead at `N=8` on MoE.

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
