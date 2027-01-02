# Caldera · Pumita for Qwen4 on Radeon

This fork of [Caldera](https://github.com/yassinsolim/caldera) runs the
two [Pumita](https://github.com/casanovaalonso/pumita)
Qwen4-35B-A3B packs on a single AMD GPU. One HIP build loads either pack
and exposes Caldera's chat interface and OpenAI-compatible API.

**[Build, download and chat on Windows](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-amd-windows.md)** ·
[Pumita 2.25 files](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw) · [Pumita 2.75 files](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.75bpw) ·
[RX 9070 XT measurements](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-radeon.md) ·
[General Caldera documentation](docs/caldera.md)

## Choosing a pack on the RX 9070 XT

| Pack | One client, output tok/s | Four clients, total tok/s | First token at 65,536 input | HumanEval pass@1 |
|---|---:|---:|---:|---:|
| 2.25 · H64 | 101.69 | 194.88 | 11.10 s | 139/164 |
| 2.75 · D275 | 83.87 | 124.41 | 18.47 s | 141/164 |

On one 16 GiB card, **2.25** gave faster replies. **2.75** reduced
mean KL divergence from BF16 by 35.25%. The gap on HumanEval was
inconclusive. Each rate includes prefill for 12 short requests with
speculation off. The long lookup and the coding evaluation with
calibrated MTP were separate tests. On the same STQ3 file, the fork
trailed upstream by 3.3–7.5% in the service test.
[Workloads and comparisons](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-radeon.md#serving-one-or-more-users)
· [GPU profile](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-radeon-hardware.md).

## Continuous integration

Each pull request and push to main runs [ci](.github/workflows/ci.yml).
Linux checks the server, tools, converters and migrations. Windows x64
builds the gfx1201 Qwen4 reader with the pinned Pumita H64 table and
ROCm 7.2.1, checks the executable imports and runs six CPU tests,
including the H64 chunk and workspace planner.
The hosted runner compiles GPU parity tests. Running them or measuring
throughput requires a Radeon. No model download is needed for CI.

The upstream [CUDA diagnostic](.github/workflows/cuda-diagnostic.yml)
is available under Actions → CUDA diagnostic → Run workflow. It checks
the NVIDIA builds separately and reports their failures independently
of the HIP reader.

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

The pinned H64 table lets one HIP build load both packs. To process prompts
directly from packed weights on **gfx1201**, enable the option for each pack
you need. Both switches default to OFF. The [build recipe](docs/model-file/trellis-h64.md#build-and-test)
shows how to enable both in one executable.

| Pack | Pumita build script | CMake |
|---|---|---|
| 2.25, uniform H64 | `--exact-prefill` | `-DBASALT_H64_PREFILL_EXACT=ON` |
| 2.75, mixed D275 | `--d275-prefill` | `-DBASALT_H64_PREFILL_D275=ON` |

For **one client on one GPU**, use `data/profiles/qwen4exp-40x256.prof`,
FP16 KV and `--ple-io direct`. Omit `--prefill` or pass `--prefill auto`.
With the matching build option, the server budgets the context, expert cache,
draft buffers and free VRAM before choosing a block limit up to 4,096 tokens.
Check `H64 prefill auto` and `prompt chunk auto` in the startup log.
A fixed `--prefill 256` still requests the old control size.
See [how the reservation works](docs/model-file/trellis-h64-prefill.md#automatic-block-size).

### Calibrated MTP downloads

Choose one complete model from the [Pumita download and launch guide](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-mtp.md).
The rebuilt files in `mtp/` support plain generation and DFlash2 on their
own. Calibrated MTP also needs the matching `cal.bin`. Leave
`BASALT_QWEN4_MTP_BANK` unset for the original packs listed above.

### Speculative decoding on RX 9070 XT

| Mode | Engine arguments | Additional file |
|---|---|---|
| Plain | `--spec 0` | None |
| DFlash2 | `--spec 8 --drafter dflash2 --suffix-draft 0` | None |
| Embedded MTP | `--spec 4 --drafter mtp --mtp-max-t 4 --suffix-draft 0` | None with a rebuilt pack and no bank override |
| Calibrated MTP | `--spec 4 --drafter mtp --mtp-max-t 4 --suffix-draft 0` | [Draft expert bank](docs/model-file/trellis-h64-mtp.md#selecting-mtp-experts) |

The [shared verifier](docs/model-file/trellis-h64-verify.md) checks each
proposed prefix. Measure time to first token and generation speed separately.
The draft mode can change the memory available to prefill.

### Long prompts on RX 9070 XT

The table shows **median time to first token** in seconds for three retrieval
prompts per length, with the key at 10%, 50% or 90% of the input. One warm
engine served one request at a time with the rebuilt packs, FP16 KV,
a 66,560-token context and speculation off. The server selected different
block limits for the same context on the same 16 GiB card.

| Pack | Block limit | 4,096 tokens | 16,384 tokens | 32,768 tokens | 65,536 tokens |
|---|---:|---:|---:|---:|---:|
| 2.25 | 4,096 | 0.72 s | 2.64 s | 5.31 s | **11.10 s** |
| 2.75 | 1,024 | 1.19 s | 4.41 s | 8.94 s | **18.47 s** |

Both packs retrieved the key in all 12 cases. These measurements cover a
specific task on Windows with HIP 7.2.1, [Caldera 34b974a](https://github.com/casanovaalonso/caldera/commit/34b974aca9b96f469eff3a380ab0b5b67aff9e55).
See the [Radeon comparison](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-radeon.md)
for test conditions, concurrency and other engines. The [earlier paired
latency tests](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-results.md#prefill)
used a two-slot reader with 256-token blocks. On 164 warm HumanEval
requests with DFlash2, that reader reduced median first-token latency
from 1,881.21 to 281.50 ms for 2.25 and from 1,985.8 to 283.5 ms for
2.75 in separate paired tests. See [the D275 setup](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-d275.md)
for memory mapping and prefix reuse.

### Shared verifier on Radeon

In a [separate power and decoder test](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-radeon.md#how-fast-will-a-reply-feel)
on the AU2 development build, DFlash2 delivered 185.20 output tok/s on
2.25 and 128.94 on 2.75, including prefill. Embedded MTP delivered 159.66
and 117.07 respectively. Each mode used 18 warmed, single-client requests
with 112 output tokens each. All output IDs matched direct generation
within each pack.

The [historical decoder comparison](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-results.md#decoding)
covers five short tasks and excludes prefill. The [earlier measurements](https://github.com/casanovaalonso/caldera/blob/dadebf8f428ba0d88175a63fa46690981017ae3a/README.md#earlier-reader-with-the-serial-mtp-fix)
cover previous readers.

## Quality

These earlier evaluations used separate quality datasets. The long-prompt
retrieval check above covers a different task.

| Qwen4-35B-A3B | Routed bpw | KL from BF16 ↓ | Perplexity ↓ | HumanEval pass@1 ↑ | MMLU subset ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 reference | 16 | 0 | 4.88856 | — | — |
| Pumita H64 | 2.25 | 0.16817 | 4.99997 | 139/164 (84.76%) | 369/456 (80.92%) |
| Pumita D275 | 2.75 | 0.10889 | 4.97541 | 141/164 (85.98%) | 372/456 (81.58%) |
| Caldera STQ | 3.038 | 0.07902 | 4.94361 | — | 373/456 (81.80%) |

KL is in nats. Perplexity and KL use 8,128 scored positions. MMLU covers
eight questions per subject. HumanEval uses separate greedy runs with the
rebuilt packs. A dash means we lack a matched result.
[Historical evaluation methods and data](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-results.md#quality).

In the [fresh 1,424-question comparison](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-radeon.md#how-close-was-answer-quality),
2.25 answered 85.39% correctly and 2.75 scored 85.60%. This used one
generated answer letter per question on MMLU and ARC-Challenge.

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
& ./bin/basalt.exe serve $model --python $python --host 127.0.0.1 --port 8080 --gpu 0 --expert-profile $experts --max-running 1 --max-context 4608 --kv fp16 --prompt-cache 0 --spec 0 --ple-io direct --alias qwen4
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

- **Residency.** Both long-prompt runs reported 10,240 expert slots and zero
  spills. Windows can still move allocations to system RAM. Check the
  [memory budget](docs/model-file/trellis-h64-decode.md#checking-expert-placement-on-windows)
  after loading the weights. Direct PLE reads keep a 10.73 GiB table on SSD.
  Larger contexts or other desktop apps can change the available memory.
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
| Process packed H64 and Q4 prompts | [Expert tiles](src/models/qwen4exp/prefill/h64_tile.cuh) · [workspace planner](src/models/qwen4exp/prefill/h64_workspace.hpp) | [Exactness and checks](docs/model-file/trellis-h64-prefill.md) |
| Fit the host memory budget | [PLE planner](src/models/qwen4exp/load/pin_plan.hpp) · [CPU decoder](src/kernels/cpu/trellis_h64_avx2.cpp) | [Memory limits](tests/models/qwen4exp/pin_plan_test.cpp) · [CPU parity](tests/kernels/trellis_h64_cpu.cpp) |

[Radeon measurements](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-radeon.md)
· [Earlier quality and timing evidence](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-results.md)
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
