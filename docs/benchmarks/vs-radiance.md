# Caldera vs Radiance (ROCm)

Head-to-head comparison on `Qwen4-35B-A3B` across AMD Radeon RDNA 4 and RDNA 3 GPUs (Linux, ROCm 7.2), measuring prompt processing (`pp4096` / `pp4060`, `pp16384` / `pp16219`), speculative and non-speculative decode throughput, **Peak VRAM**, and **Peak DRAM**.

- **Caldera (`0.7.3`)**: `basalt-bench` (`NVFP4` on 32 GB `R9700`, `STQ-3.000bpw-16GB` on 16 GB `RX 9070 XT` and `RX 7800 XT`), tested with MTP speculative decoding ON and `--spec 0`. Reports conversational (`tg conv`) and structured (`tg struct`) speculative decode rates.
- **Radiance (`2.10.1`, commit `fb0b4a3`)**: `radiance --config ...` with built-in `diagnose` mode (`davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4`, `40 GiB` `.rad` container, `ROCm 7.2` AQL backend), tested with default MTP speculative decoding ON and `spec-max-draft: 0`. Reports 1-stream concurrency decode (`conc=1`), per-category decode medians (`code`, `reasoning`, `prose`, `json`, `file_edit`, `summarization`), and prefill + decode at `4,060` and `16,219` prompt tokens.

> **Upstream `v2.10.1` RDNA 4 patch disclosure:** Stock Radiance `2.10.1` (`fb0b4a3`) failed startup on RDNA 4 (`libr4d`) with `qwen4-35b-a3b-iq4r-v4.rad` because `arch/common/rad_block_moe_q.h:1998` emitted `moe_gemm_q_gated` (int8-only) for IQR trellis experts (`fmt == 11`). To benchmark Radiance fairly on RDNA 4 instead of disqualifying it on a bug, we applied a 1-line guard (`co.s[0].f == 10 && ...`) so `libr4d` falls back cleanly to `moe_gemm_iqr` + `gated_had_quant_i8g`. On 16 GB cards (`RX 9070 XT`, `RX 7800 XT`), we also set `host-pool-mib: 16384` under the model config so Radiance could spill overflow experts (`4.28 GiB`) to pinned host RAM instead of failing startup with OOM. RDNA 3 (`RX 7800 XT`, `libr3d`) ran without needing the RDNA 4 code patch.

## Multi-GPU Head-to-Head (`Qwen4-35B-A3B`, Speculative Decode ON)

| GPU | Arch | Engine & Pack | pp4K (tok/s) | pp16K (tok/s) | Decode (tok/s) | Peak VRAM (GiB) | Peak DRAM (GiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Radeon AI PRO R9700 (32 GB) | `gfx1201` | **Caldera** `NVFP4` | 6,478 | 7,081 | 115 conv / **320 struct** | 22.86 | **7.76** |
| Radeon AI PRO R9700 (32 GB) | `gfx1201` | Radiance `2.10.1` `IQ4R-V4` | **11,700** | **11,200** | **212** (191-254 cat; 190 @4K, 184 @16K) | **18.96** | 38.81 |
| Radeon RX 9070 XT (16 GB) | `gfx1201` | **Caldera** `STQ-3.000bpw-16GB` | 4,435 | 6,309 | 159 conv / **322 struct** | 15.54 | **9.38** |
| Radeon RX 9070 XT (16 GB) | `gfx1201` | Radiance `2.10.1` `IQ4R-V4` | **11,900** | **11,300** | **224** (200-269 cat; 198 @4K, 190 @16K) | **15.06** | 38.64 |
| Radeon RX 7800 XT (16 GB) | `gfx1101` | **Caldera** `STQ-3.000bpw-16GB` | 2,734 | 3,603 | 131 conv / **254 struct** | 15.51 | **8.08** |
| Radeon RX 7800 XT (16 GB) | `gfx1101` | Radiance `2.10.1` `IQ4R-V4` | **4,090** | **3,830** | **136** (130-158 cat; 115 @4K, 111 @16K) | **15.09** | 38.61 |

## Non-Speculative Baseline (`--spec 0` / `spec-max-draft: 0`)

| GPU | Arch | Engine & Pack | pp4K (tok/s) | pp16K (tok/s) | Decode (tok/s) | Peak VRAM (GiB) | Peak DRAM (GiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Radeon AI PRO R9700 (32 GB) | `gfx1201` | **Caldera** `NVFP4` | 6,265 | 7,016 | 90-91 | 22.16 | **7.50** |
| Radeon AI PRO R9700 (32 GB) | `gfx1201` | Radiance `2.10.1` `IQ4R-V4` | **11,800** | **11,400** | **144** (138 @4K, 136 @16K) | **18.32** | 38.80 |
| Radeon RX 9070 XT (16 GB) | `gfx1201` | **Caldera** `STQ-3.000bpw-16GB` | 4,170 | 5,242 | 87-89 | **14.96** | **9.10** |
| Radeon RX 9070 XT (16 GB) | `gfx1201` | Radiance `2.10.1` `IQ4R-V4` | **12,100** | **11,600** | **154** (147 @4K, 145 @16K) | 15.04 | 38.63 |
| Radeon RX 7800 XT (16 GB) | `gfx1101` | **Caldera** `STQ-3.000bpw-16GB` | 2,574 | 3,448 | 79-80 | **14.85** | **7.77** |
| Radeon RX 7800 XT (16 GB) | `gfx1101` | Radiance `2.10.1` `IQ4R-V4` | **4,180** | **3,990** | **99.1** (94.1 @4K, 93.0 @16K) | 15.08 | 38.61 |

## Architecture Coverage Notes

- **RDNA 2 (`gfx1030`, Radeon PRO V620 32 GB):** Radiance `2.10.1` (`libr2d`) failed startup on `qwen4-35b-a3b-iq4r-v4.rad` with `173 device band(s) resolved to no kernel` (`libr2d` lacks `group=128` trellis kernels and `gdn_conv_recurrent_update_had` with `state_form=anchor`). Caldera also does not run `Qwen4-35B-A3B` on `gfx1030` (it targets `gfx1030` for Gemma 4 and Inkling 2 via `v_dot2_f32_f16` kernels).

## Key Takeaways

- **Raw RDNA 4 throughput (`R9700`, `RX 9070 XT`):** Radiance `2.10.1` is substantially faster on RDNA 4 prompt processing (`11,200-12,100` vs Caldera's `4,435-7,081 tok/s`, roughly `1.6x-2.7x`) and non-speculative / general-category decode (`144-154` vs `87-91 tok/s` with spec OFF; `212-224` vs `115-159 tok/s` conversational with spec ON). Radiance's AQL/trellis `libr4d` backend is clearly the faster option when you are on Linux with 64 GB+ of system RAM.
- **Host RAM footprint (`4.1x-5.0x` lower on Caldera):** Radiance's `40 GiB` `IQ4R-V4` container uses `38.6-38.8 GiB` Peak DRAM across all three GPUs (and needs `host-pool-mib` on 16 GB cards to start), putting it out of reach on 16 GB or 32 GB RAM machines. Caldera uses `7.8-9.4 GiB` Peak DRAM (`5.0x` less on `R9700`, `4.1x` less on `RX 9070 XT`, `4.8x` less on `RX 7800 XT`) and fits `Qwen4-35B-A3B` (`STQ-3.000bpw-16GB`) completely in 16 GB VRAM.
- **RDNA 3 (`RX 7800 XT`) parity:** On `gfx1101`, the throughput gap narrows sharply. At 16K context, prefill is within `6%` (`3,830` vs `3,603 tok/s`) and 1-stream speculative decode is nearly tied (`136` vs `131 tok/s` conversational), while Caldera reaches `254 tok/s` on structured decode and uses `4.8x` less host DRAM.
- **Platform and packaging:** Caldera ships as a single zero-dependency binary for both Linux and Windows HIP without requiring source patches on RDNA 4.

Back to [Multi-GPU Benchmarks](index.md).
