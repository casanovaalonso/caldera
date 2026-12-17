# Caldera vs llama.cpp (ROCm/HIP)

Measured against `llama.cpp` (`2b4e7f6`, `-DGGML_HIP=ON`, `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 4096,16384 -n 128`, with `-ot ".ffn_.*_exps.=CPU"` where `-ngl 99` OOMs) on identical hardware using matching GGUF quantizations:

- `Gemma-4-12B-it`: `Q8_0` vs Caldera `F8`
- `Gemma-4-26B-A4B`: `Q4_K_M` vs Caldera `NVFP4-F8`
- `Qwen4-35B-A3B` 3-bit: `IQ3_XXS` vs Caldera `STQ-3.000bpw-16GB`
- `Qwen4-35B-A3B` 4-bit: `Q4_K_M` vs Caldera `NVFP4`

## RDNA 4 (`gfx1201` / `gfx1200`)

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

## RDNA 3 (`gfx1100` / `gfx1101`)

RDNA 3 (`gfx1100` / `gfx1101` / `gfx1102`) FP8 prefill kernels (`fp8_gemm`) include an adaptive `BN=256` WMMA tiling pass (+1.3% to +1.4% on Gemma-4-12B, +0.5% to +0.8% on Gemma-4-26B-A4B, and up to +27% on standalone `[5120 x 6144]` FP8 GEMM) over the baseline numbers below.

| GPU | Model | llama.cpp (pp4096 / pp16384 / tg) | Caldera (pp4096 / pp16384 / tg conv-struct) | Speedup (pp4096 / pp16384 / tg) |
| --- | --- | --- | --- | --- |
| RX 7900 XTX 24 GB | Gemma-4-12B | 2,042 / 1,676 / 50.2 | 2,698 / 2,295 / 74.5-68.0 | 1.32x / 1.37x / 1.48x |
| RX 7900 XTX 24 GB | Gemma-4-26B-A4B | 3,321 / 2,725 / 111.5 | 5,538 / 4,543 / 158.6-138.4 | 1.67x / 1.67x / 1.42x |
| RX 7900 XTX 24 GB | Qwen4-35B 3-bit | 199 / 212 / 67.6 GTT | 4,069 / 5,833 / 169.6-347.0 | 20.5x / 27.5x / 2.51x-5.14x |
| RX 7900 XTX 24 GB | Qwen4-35B 4-bit | 218 / 161 / 49.9 GTT | 4,113 / 5,831 / 158.0-336.0 | 18.9x / 36.2x / 3.17x-6.73x |
| RX 7800 XT 16 GB | Gemma-4-12B | 1,279 / 1,049 / 32.1 | 1,697 / 1,426 / 51.1-47.4 | 1.33x / 1.36x / 1.59x |
| RX 7800 XT 16 GB | Gemma-4-26B-A4B | OOM at -ngl 99; 807 / 755 / 23.1 CPU exps | 3,604 / 2,867 / 105.6-92.8 | 4.47x / 3.80x / 4.58x |
| RX 7800 XT 16 GB | Qwen4-35B 3-bit | 116 / 160 / 46.7 GTT | 2,867 / 3,644 / 135.1-268.8 | 24.8x / 22.8x / 2.89x-5.75x |
| RX 7800 XT 16 GB | Qwen4-35B 4-bit | OOM at -ngl 99; 111 / 140 / 15.5 CPU exps | 322 / 293 / 131.3-273.7 | 2.91x / 2.09x / 8.5x-17.7x |

## RDNA 3.5 (`gfx1150`) & RDNA 2 (`gfx1030`)

| GPU | Model | llama.cpp (pp4096 / pp16384 / tg) | Caldera (pp4096 / pp16384 / tg conv-struct) | Speedup / Notes |
| --- | --- | --- | --- | --- |
| Ryzen AI 9 HX 370 / Radeon 890M | Gemma-4-12B | 243 / 200 / 7.05 | 369 / 313 / 12.2-11.3 | 1.52x / 1.56x / 1.73x |
| Radeon PRO V620 32 GB (RDNA 2) | Gemma-4-12B | 1,141 / 976 / 27.9 | 944 / - / 41.8-53.2 | 0.83x / - / 1.50x-1.91x (`v_dot2_f32_f16` + LDS FlashAttention + coalesced FP8 decode) |
| Radeon PRO V620 32 GB (RDNA 2) | Gemma-4-26B-A4B | 2,005 / 1,756 / 80.4 | 2,029-2,146 / 1,298 / 84.1 (struct) | 1.01x-1.07x / 0.74x / 1.05x (`v_dot2_f32_f16` + NVFP4 MoE + coalesced FP8 decode) |

Back to [Multi-GPU Benchmarks](index.md).
