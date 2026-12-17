# Caldera vs Strata (ROCm/HIP)

Head-to-head comparison on `Qwen4-35B-A3B` across AMD Radeon RDNA 4, RDNA 3, RDNA 3.5, and RDNA 2 GPUs, measuring prompt throughput (`pp4096`, `pp16384`), speculative decode throughput, **Peak VRAM**, and **Peak DRAM**.

- **Caldera**: `basalt-bench` (`NVFP4` on 24-32 GB GPUs, `STQ-3.000bpw-16GB` on 16 GB GPUs and iGPU). Reports conversational (`tg conv`) and structured (`tg struct`) speculative decode rates and acceptance.
- **Strata `0.1.83` (`q4_lite` HIP build)** / **`0.1.79`**: `UD-Q4_K_XL` native pack (`--spec` enabled; Strata's native IQ pack requires `--spec >= 2`). Reports 128-token decode after 4096 (`tg_4k`) and 16384 (`tg_16k`) prompt tokens.

## Multi-GPU Head-to-Head (`Qwen4-35B-A3B`)

| GPU | Arch | Engine & Pack | pp4096 (tok/s) | pp16384 (tok/s) | Decode (spec ON) | Peak VRAM (GiB) | Peak DRAM (GiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Radeon AI PRO R9700 (32 GB) | `gfx1201` | **Caldera** `NVFP4` | **6,478** | **7,081** | **115-320** | **22.86** | **7.76** |
| Radeon AI PRO R9700 (32 GB) | `gfx1201` | Strata `0.1.79` `UD-Q4_K_XL` | 5,722-6,230 | 6,030 | 185.2 | 28.6 | - |
| Radeon RX 9070 XT (16 GB) | `gfx1201` | **Caldera** `STQ-3.000bpw-16GB` | **4,435** | **6,309** | **159-322** | **15.54** | **9.38** |
| Radeon RX 9070 XT (16 GB) | `gfx1201` | Strata `0.1.83` `UD-Q4_K_XL` | 3,080 | 3,768 | 92.6-95.8 | 15.72 | 24.08 |
| Radeon RX 7900 XTX (24 GB) | `gfx1100` | **Caldera** `NVFP4` | **4,113** | **5,831** | **158-336** | **19.77** | **9.05** |
| Radeon RX 7800 XT (16 GB) | `gfx1101` | **Caldera** `STQ-3.000bpw-16GB` | **2,734** | **3,603** | **131-254** | **15.51** | **8.08** |
| Radeon RX 7800 XT (16 GB) | `gfx1101` | Strata `0.1.83` `UD-Q4_K_XL` | 1,881 | 2,256 | 69.4-69.7 | 15.68 | 23.89 |
| Radeon RX 9060 XT (16 GB) | `gfx1200` | **Caldera** `STQ-3.000bpw-16GB` | **2,301** | **3,236** | **60-181** | **15.34** | **8.64** |
| Ryzen AI 9 HX 370 / 890M | `gfx1150` | **Caldera** `STQ-3.000bpw-16GB` | **439** | **507** | **29-57** | UMA | **8.19** |
| Radeon PRO V620 (32 GB) | `gfx1030` | Strata `0.1.83` `UD-Q4_K_XL` | 1,440 | 1,546 | 107.4-143.9 | 25.33 | 23.53 |

## Key Takeaways

- **16 GB consumer Radeon cards (`RX 9070 XT`, `RX 7800 XT`)**: Caldera delivers **+44% to +67% faster prefill**, **1.7x to 3.7x faster speculative decode**, and **2.6x to 3.0x lower Peak DRAM** (`8.1-9.4 GiB` vs Strata's `23.9-24.1 GiB`) because Caldera's `STQ-3.000bpw-16GB` pack fits cleanly in 16 GB VRAM without streaming experts from host memory.
- **32 GB workstation (`R9700`)**: Caldera `NVFP4` leads on prefill (`6,478 / 7,081` vs `5,722-6,230 / 6,030` tok/s), runs **1.7x faster** on structured speculative decode (`320` vs `185.2` tok/s), and uses **5.7 GiB less VRAM** (`22.86` vs `28.6 GiB`).
- **RDNA 2 (`gfx1030`)**: Strata `0.1.83` supports `Qwen4-35B-A3B` on `gfx1030` (`1,440 / 1,546` pp, `107-144` tg). Caldera currently targets `gfx1030` on Gemma 4 and Inkling 2 via `v_dot2_f32_f16` kernels; `Qwen4-35B-A3B` on `gfx1030` requires RDNA 3+ WMMA and `dot8` instructions.

Back to [Multi-GPU Benchmarks](index.md).
