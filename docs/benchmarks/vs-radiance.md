# Caldera vs Radiance (ROCm)

Head-to-head comparison on `Qwen4-35B-A3B` across Radeon RDNA 4 and RDNA 3 GPUs (Linux, ROCm 7.2), measuring prompt processing (`pp4096` / `pp4060`, `pp16384` / `pp16219`), speculative and non-speculative decode throughput, **Peak VRAM**, and **Peak DRAM**.

- **Caldera (`perf/unified-v1`)**: `basalt-bench` (`NVFP4` on 32 GB `R9700`, `STQ-3.000bpw-16GB` on 16 GB `RX 9070 XT`, 20 GB `RX 7900 XT`, and 16 GB `RX 7800 XT`), tested with MTP speculative decoding ON and `--spec 0`. Reports conversational (`tg conv`) and structured (`tg struct`) speculative decode rates. On hosts with abundant free system memory, `ple-io: auto` automatically loads the `10.73 GiB` n-gram table into host RAM (yielding ~`18.9-19.8 GiB` Peak DRAM); on lower-RAM hosts or with `--ple-io ssd`, Peak DRAM stays at `7.8-9.4 GiB`.
- **Radiance (`2.10.1`, commit `fb0b4a3`)**: `radiance --config ...` with built-in `diagnose` mode (`davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4`, `40 GiB` `.rad` container, `ROCm 7.2` AQL backend), tested with default MTP speculative decoding ON and `spec-max-draft: 0`. Reports 1-stream concurrency decode (`conc=1`), per-category decode medians (`code`, `reasoning`, `prose`, `json`, `file_edit`, `summarization`), and prefill + decode at `4,060` and `16,219` prompt tokens.

> **Upstream `v2.10.1` RDNA 4 patch disclosure:** Stock Radiance `2.10.1` (`fb0b4a3`) failed startup on RDNA 4 (`libr4d`) with `qwen4-35b-a3b-iq4r-v4.rad` because `arch/common/rad_block_moe_q.h:1998` emitted `moe_gemm_q_gated` (int8-only) for IQR trellis experts (`fmt == 11`). To benchmark Radiance fairly on RDNA 4 instead of disqualifying it on a bug, we applied a 1-line guard (`co.s[0].f == 10 && ...`) so `libr4d` falls back cleanly to `moe_gemm_iqr` + `gated_had_quant_i8g`. On 16 GB cards (`RX 9070 XT`, `RX 7800 XT`), we also set `host-pool-mib: 16384` under the model config so Radiance could spill overflow experts (`4.28 GiB`) to pinned host RAM instead of failing startup with OOM. RDNA 3 (`RX 7800 XT`, `libr3d`) ran without needing the RDNA 4 code patch.

## Multi-GPU Head-to-Head (`Qwen4-35B-A3B`, Speculative Decode ON)

| GPU | Arch | Engine & Pack | pp4K (tok/s) | pp16K (tok/s) | Decode (tok/s) | Peak VRAM (GiB) | Peak DRAM (GiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Radeon AI PRO R9700 (32 GB) | `gfx1201` | **Caldera** `NVFP4` | 6,478 | 7,081 | 115 conv / **320 struct** | 22.86 | **7.76** |
| Radeon AI PRO R9700 (32 GB) | `gfx1201` | Radiance `2.10.1` `IQ4R-V4` | **11,700** | **11,200** | **212** (191-254 cat; 190 @4K, 184 @16K) | **18.96** | 38.81 |
| Radeon RX 9070 XT (16 GB) | `gfx1201` | **Caldera** `STQ-3.000bpw-16GB` (`unified-v1`) | 4,641 | 6,692 | 152 conv / **316 struct** | 15.54 | **19.84** (`ple-io: ram`) / **9.38** (`ssd`) |
| Radeon RX 9070 XT (16 GB) | `gfx1201` | Radiance `2.10.1` `IQ4R-V4` | **11,900** | **11,300** | **224** (200-269 cat; 198 @4K, 190 @16K) | **15.06** | 38.64 |
| Radeon RX 7900 XT (20 GB) | `gfx1100` | **Caldera** `STQ-3.000bpw-16GB` (`unified-v1`) | 3,793 | 4,915 | 144 conv / **319 struct** | 15.55 | **8.14** |
| Radeon RX 7800 XT (16 GB) | `gfx1101` | **Caldera** `STQ-3.000bpw-16GB` (`unified-v1`) | 2,654 | 3,591 | 132 conv / **249 struct** | 15.51 | **18.90** (`ple-io: ram`) / **8.08** (`ssd`) |
| Radeon RX 7800 XT (16 GB) | `gfx1101` | Radiance `2.10.1` `IQ4R-V4` | **4,090** | **3,830** | **136** (130-158 cat; 115 @4K, 111 @16K) | **15.09** | 38.61 |

## Non-Speculative Baseline (`--spec 0` / `spec-max-draft: 0`)

| GPU | Arch | Engine & Pack | pp4K (tok/s) | pp16K (tok/s) | Decode (tok/s) | Peak VRAM (GiB) | Peak DRAM (GiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Radeon AI PRO R9700 (32 GB) | `gfx1201` | **Caldera** `NVFP4` | 6,265 | 7,016 | 90-91 | 22.16 | **7.50** |
| Radeon AI PRO R9700 (32 GB) | `gfx1201` | Radiance `2.10.1` `IQ4R-V4` | **11,800** | **11,400** | **144** (138 @4K, 136 @16K) | **18.32** | 38.80 |
| Radeon RX 9070 XT (16 GB) | `gfx1201` | **Caldera** `STQ-3.000bpw-16GB` (`unified-v1`) | 4,093 | 6,312 | 88 struct | **14.96** | **19.55** (`ple-io: ram`) / **9.10** (`ssd`) |
| Radeon RX 9070 XT (16 GB) | `gfx1201` | Radiance `2.10.1` `IQ4R-V4` | **12,100** | **11,600** | **154** (147 @4K, 145 @16K) | 15.04 | 38.63 |
| Radeon RX 7900 XT (20 GB) | `gfx1100` | **Caldera** `STQ-3.000bpw-16GB` (`unified-v1`) | 3,654 | 4,775 | 86-87 | 15.55 | **7.88** |
| Radeon RX 7800 XT (16 GB) | `gfx1101` | **Caldera** `STQ-3.000bpw-16GB` (`unified-v1`) | 2,507 | 3,426 | 77 | **14.85** | **18.60** (`ple-io: ram`) / **7.77** (`ssd`) |
| Radeon RX 7800 XT (16 GB) | `gfx1101` | Radiance `2.10.1` `IQ4R-V4` | **4,180** | **3,990** | **99.1** (94.1 @4K, 93.0 @16K) | 15.08 | 38.61 |

## Architecture Coverage Notes

- **RDNA 2 (`gfx1030`, Radeon PRO V620):** Radiance `2.10.1` (`libr2d`) failed startup on `qwen4-35b-a3b-iq4r-v4.rad` with `173 device band(s) resolved to no kernel` (`libr2d` lacks `group=128` trellis kernels and `gdn_conv_recurrent_update_had` with `state_form=anchor`). Caldera targets `gfx1030` for Gemma 4 and Inkling 2 via `v_dot2_f32_f16` kernels (`Gemma-4-12B-it-F8`: `pp4096 = 856 tok/s`, `tg = 52.5 conv / 56.2 struct tok/s`, `14.21 GiB` Peak VRAM, `5.45 GiB` Peak DRAM).

## Key Takeaways

- **Raw RDNA 4 throughput (`R9700`, `RX 9070 XT`):** Native FP8 grouped expert prefill GEMM on `gfx1201` raises `RX 9070 XT` `pp16K` to `6,692 tok/s` (`+6.1%` spec ON, `+20.4%` spec OFF at `6,312 tok/s`) with zero extra VRAM (`15.54 / 14.96 GiB`). Radiance `2.10.1` remains faster on RDNA 4 prompt processing (`11,200-12,100 tok/s`) and non-speculative / general-category decode (`144-154` vs `88-91 tok/s` spec OFF; `212-224` vs `115-152 tok/s` conversational spec ON).
- **Host RAM footprint (`2.0x-5.0x` lower on Caldera):** Radiance uses `38.6-38.8 GiB` Peak DRAM across all three GPUs (and needs `host-pool-mib` on 16 GB cards to start), putting it out of reach on 16 GB or 32 GB RAM machines. Caldera uses `7.8-9.4 GiB` Peak DRAM with SSD-backed PLE (`18.9-19.8 GiB` when `ple-io: auto` promotes the `10.73 GiB` n-gram table to RAM on high-memory hosts) and fits `Qwen4-35B-A3B` (`STQ-3.000bpw-16GB`) completely in 16 GB VRAM.
- **RDNA 3 (`RX 7900 XT`, `RX 7800 XT`):** On `gfx1100`, Caldera reaches `3,793 tok/s` at `pp4K`, `4,915 tok/s` at `pp16K`, and `144 conv / 319 struct tok/s` decode in `8.14 GiB` Peak DRAM. On `gfx1101`, `pp16K` is within `6%` of Radiance (`3,830` vs `3,591 tok/s`) and 1-stream conversational decode is nearly tied (`136` vs `132 tok/s`), while structured decode reaches `249 tok/s`.
- **Platform and packaging:** Caldera ships as a single zero-dependency binary for both Linux and Windows HIP without requiring source patches on RDNA 4.

Back to [Multi-GPU Benchmarks](index.md).
