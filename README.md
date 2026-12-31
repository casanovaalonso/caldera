# Caldera · Pumita for Qwen4 on Radeon

This fork of [Caldera](https://github.com/yassinsolim/caldera) runs the
two [Pumita](https://github.com/casanovaalonso/pumita)
Qwen4-35B-A3B packs on a single AMD GPU. One HIP build loads either pack
and exposes Caldera's chat interface and OpenAI-compatible API.

**[Build, download and chat on Windows](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-amd-windows.md)** ·
[Pumita 2.25 files](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw) · [Pumita 2.75 files](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.75bpw) ·
[General Caldera documentation](docs/caldera.md)

## Continuous integration

[CI](.github/workflows/ci.yml) covers pull requests and pushes to main.
Linux checks the server, tools, converters and migrations. Windows x64
builds the gfx1201 Qwen4 reader with the pinned Pumita H64 table and
ROCm 7.2.1 in all four combinations of uniform and mixed prefill.
Each build checks imports, the strict-residency flag and six CPU tests.
The hosted runner compiles GPU parity tests. Running them or measuring
throughput requires a Radeon. No model download is needed for CI.

The upstream [CUDA diagnostic](.github/workflows/cuda-diagnostic.yml)
is available under Actions → CUDA diagnostic → Run workflow. It checks
the NVIDIA builds separately and reports their failures independently
of the HIP reader.

## Require all Qwen4 experts

Use the [paired Windows release candidate](https://github.com/casanovaalonso/pumita/blob/pumita-2026.12-rc1/docs/qwen4-release.md)
or pass `--require-full-experts --expert-cache auto --adapt-every 0 --adapt-swaps 0`
to the single-GPU reader. A shortfall now stops a strict load. Check the
engine log for `10240/10240 unique expert slots populated on GPU 0` after
the first load. This verifies logical placement by reading back the slot
map. Windows can still page device memory. Compare generated IDs and scores
separately before relying on a new build. The general CLI keeps its existing
automatic cache policy when you omit the flag.

## Which reader do I need?

| Model file | What this fork reads | Expert section |
| --- | --- | ---: |
| `Qwen4-35B-A3B-Pumita-2.25bpw.basalt` | [Uniform circular H64](docs/model-file/trellis-h64.md), 2.25 bits per routed weight | 8.44 GiB |
| `Qwen4-35B-A3B-Pumita-2.75bpw.basalt` | [D275](docs/trellis-h64-mixed.md), H64 and scalar Q4 selected per expert and projection | 10.31 GiB |
| [Caldera STQ packs](docs/models/qwen4-35b-a3b.md#community-stq-packs) | Existing STQ PAIR1 path | Varies by pack |

Caldera already provides AMD inference, expert caching, model tokenization and
the server. **Use this fork for the H64 formats.** It checks the layout,
codebook and scales, and dispatches HIP kernels that read the compressed
experts. The companion repository supplies the BF16 quantizer, the required
16 KiB level table and the [regression tests](https://github.com/casanovaalonso/pumita/blob/main/experiments/trellis_hip/QWEN_H64_WINDOWS.md).
A generic build without the H64 table cannot load these files.

## Run the Pumita packs

Choose one complete file from the [download and launch guide](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-mtp.md).
Use one user, context 1,024, `--prefill 256`, FP16 KV and `--ple-io direct`.
The original files above remain supported. The measurements below use
the rebuilt files in `mtp/`.

| Goal on RX 9070 XT | Model | Build | Decode |
| --- | --- | --- | --- |
| Lower time to first token | 2.25 | Optional `-DBASALT_H64_PREFILL_EXACT=ON` | DFlash2, width 8 |
| Closer match to BF16 | 2.75 | Optional `-DBASALT_H64_PREFILL_D275=ON` | DFlash2, width 8 for code, or plain for brief replies |
| Check greedy output | Either | Standard | `--spec 0` |

[Exact prefill](docs/model-file/trellis-h64-prefill.md) has two independent
build switches. The uniform switch above targets 2.25. For the 2.75 pack
use `-DBASALT_H64_PREFILL_D275=ON`. Both default to OFF. Each reduces the
prompt allocation by 180 MiB on the tested GPU. D275 also tries to keep a
separate 12 MiB expansion ring for the session. Q4 arithmetic is unchanged.

For 2.75, add `--mmap-experts` to avoid a second resident copy in system
RAM. Keep all 10,240 expert slots on the GPU. On 164 warm HumanEval
requests with DFlash2, enabling mixed prefill reduced median first-token
latency from **1,985.8 to 283.5 ms** and total request time from **401.93
to 100.62 s**. All generated IDs and stop reasons matched. Streaming
changed from 252.66 to 252.89 tok/s. Calibrated MTP remains available at
width 4 with `cal.bin`. See the [mapped measurements and optional 64K
profile](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-d275.md)
for memory limits, direct generation and prefix reuse.

In a paired experiment on 164 HumanEval prompts with 2.25 and DFlash2,
median first-token latency fell from **1,881.21 to 281.50 ms**. Streaming after
the first token was 328 vs 327 tok/s. All generated IDs matched. These are
warm engine measurements on one card. See the [experiment, separate
public build checks and limitations](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-results.md#prefill).

### Shared verifier on Radeon

The [verifier](docs/model-file/trellis-h64-verify.md) shares work across
draft tokens during generation. The [decoder comparison](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-results.md#decoding)
uses five short tasks and excludes prefill. The [earlier measurements](https://github.com/casanovaalonso/caldera/blob/dadebf8f428ba0d88175a63fa46690981017ae3a/README.md#earlier-reader-with-the-serial-mtp-fix)
cover previous readers.

## Quality

| Qwen4-35B-A3B | Routed bpw | KL from BF16 ↓ | Perplexity ↓ | HumanEval pass@1 ↑ | MMLU subset ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 reference | 16 | 0 | 4.88856 | — | — |
| Pumita H64 | 2.25 | 0.16817 | 4.99997 | 139/164 (84.76%) | 369/456 (80.92%) |
| Pumita D275 | 2.75 | 0.10889 | 4.97541 | 141/164 (85.98%) | 372/456 (81.58%) |
| Caldera STQ | 3.038 | 0.07902 | 4.94361 | — | 373/456 (81.80%) |

KL is in nats. Perplexity and KL use 8,128 scored positions. MMLU covers
eight questions per subject. HumanEval uses separate greedy runs with the
rebuilt packs. A dash means we lack a matched result.
[Evaluation methods, external comparisons and data](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-results.md#quality).

## Start a local chat server

The [Windows walkthrough](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-amd-windows.md)
sets up Python 3.12, the ROCm/HIP **7.2.1 development SDK**, the H64 build and
a verified pack. The tested host had an RX 9070 XT (gfx1201, 16 GiB) and
32 GiB of RAM. Use the walkthrough first. For subsequent launches, from
this checkout with the same SDK in PATH and the walkthrough's sibling folders,
use the following example for an original pack.

```powershell
$python = (Resolve-Path ../pumita/.venv/Scripts/python.exe).Path
$model = (Resolve-Path ../pumita/weights/Qwen4-35B-A3B-Pumita-2.75bpw.basalt).Path
$experts = (Resolve-Path data/profiles/qwen4exp-40x256.prof).Path
$env:HIP_VISIBLE_DEVICES = '0' # Replace with the physical HIP ordinal of the Radeon.
& ./bin/basalt.exe serve $model --python $python --host 127.0.0.1 --port 8080 --gpu 0 --expert-profile $experts --max-context 1024 --prefill 256 --prompt-cache 0 --spec 0 --ple-io direct --alias qwen4
```

For uniform H64, change the model filename to the first row above.
If you [reused an existing download](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-amd-windows.md#existing-installations),
set `$model` to the verified absolute path, even if the file still has its original name.
Keep the executable under `bin` and the Python server sources in place.
Once the weights load, open [localhost](http://127.0.0.1:8080/) or send a
request to [the chat API](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-amd-windows.md#chat-over-http).
Stop with Ctrl+C. The separate `--serve` flag starts the engine's internal
stdio protocol.

## What to check on a 16 GiB GPU

- **Residency.** Both packs have run with all 10,240 experts resident at
  1,024 tokens of context. Leave room for other weights, attention state
  and scratch buffers. Direct PLE reads keep a 10.73 GiB table on SSD.
  Larger contexts or other desktop apps can change the memory budget.
- **Placement.** Start with the shipped profile above. The optional
  [frequency profile](docs/model-file/trellis-h64-decode.md#frequency-profile-for-uniform-h64)
  changes expert placement. D275's precision choices are already in the file.
- **Scope.** The H64 path uses one GPU. The optional
  [AVX2 CPU decoder](docs/model-file/trellis-h64.md#build-and-test) is relevant
  when experts run on the host. It is off in the reference build. General
  Caldera GPU support and multi-GPU benchmarks describe other configurations.

## Where the fork changes the code

| Concern | Implementation | Check |
| --- | --- | --- |
| Read and validate expert bytes | [Layout contract](include/basalt/core/trellis_h64.hpp) · [mixed converter](tools/convert/trellis_h64_mixed.py) | [Mixed layout tests](tools/convert/test_trellis_h64_mixed.py) |
| Run on AMD | [HIP kernels](src/kernels/hip/trellis_h64/) · [kernel selection](cmake/trellis_h64_mode.cmake) | [Decode parity](tests/kernels/trellis_h64_parity.hip) · [grouped experts](tests/kernels/trellis_h64_grouped.hip) |
| Expand H64 for prefill | [HIP transform](src/kernels/hip/trellis_h64/circular.hip) · [buffer sizing](src/models/qwen4exp/prefill/layout.cpp) | [Exactness and checks](docs/model-file/trellis-h64-prefill.md) |
| Fit the host memory budget | [PLE planner](src/models/qwen4exp/load/pin_plan.hpp) · [CPU decoder](src/kernels/cpu/trellis_h64_avx2.cpp) | [Memory limits](tests/models/qwen4exp/pin_plan_test.cpp) · [CPU parity](tests/kernels/trellis_h64_cpu.cpp) |

[Quality and timing evidence](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-results.md)
· [Build internals](docs/model-file/trellis-h64.md)
· [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## Credits

Caldera builds directly on the work of the open-source local inference community:

- **[Basalt](https://github.com/jesdga95/basalt)** (MIT): upstream inference engine, `.basalt` pack format, server, and model adapters.
- **[Strata](https://github.com/Niko1221/Strata)** (MIT): the project Basalt forked.
- **[Infernix](https://github.com/Wallawalla47/Infernix)** (Apache-2.0): adapted inference kernels.
- **[ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT): quantization formats and foundational kernels.
- **[NInfer](https://github.com/Neroued/ninfer)** (Apache-2.0): adapted FP8, int8, and expert kernels.

Model checkpoints and packs belong to their respective authors under the licenses on their model cards. See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) for full third-party notices.

## License

MIT License. See [LICENSE](LICENSE).
