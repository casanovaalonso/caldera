# Caldera · Pumita for Qwen4 on Radeon

This fork of [Caldera](https://github.com/yassinsolim/caldera) runs the
two [Pumita](https://github.com/casanovaalonso/pumita)
Qwen4-35B-A3B packs on a single AMD GPU. One HIP build loads either pack
and exposes Caldera's chat interface and OpenAI-compatible API.

**[Build, download and chat on Windows](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-amd-windows.md)** ·
[Pumita 2.25 files](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw) · [Pumita 2.75 files](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.75bpw) ·
[General Caldera documentation](docs/caldera.md)

## Continuous integration

Each pull request and push to main runs [ci](.github/workflows/ci.yml).
Linux checks the server, tools, converters and migrations. Windows x64
builds the gfx1201 Qwen4 reader with the pinned Pumita H64 table and
ROCm 7.2.1, checks the executable imports and runs five CPU tests.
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

## Speculative decoding on RX 9070 XT

### Shared verifier on Radeon

| Pumita | Plain | Calibrated MTP | DFlash2 | DFlash2, 512 new tokens |
| --- | ---: | ---: | ---: | ---: |
| 2.25 | 121.03 | 243.28 | **292.11** | 235.50 |
| 2.75 | 116.16 | **241.31** | 227.55 | 206.99 |

Tokens/s on one RX 9070 XT, Windows, HIP 7.2.1, FP16 KV, context 1,024
and all 10,240 expert slots populated. Each rate averages two fresh
processes. The first three columns measure streaming after the first
token on the five Qwen4-HIP tasks. The last measures engine decode on
four fixed 128-token inputs. Both tests exclude prefill.

We used the complete `mtp/Pumita-*-official-MTP.basalt` file in all modes.
Only calibrated MTP needs `cal.bin`. For DFlash2 select
`--spec 8 --drafter dflash2 --suffix-draft 0` with the bank unset.
All 120 short responses matched the reference token IDs for their pack.

Compared with the [resident reader](https://github.com/casanovaalonso/caldera/tree/44eaaf034919fb7fe592de62afea86c969d4f1e2),
DFlash2 gained 10.53 tok/s on 2.25 in the short test. On 2.75 it lost
13.53 tok/s, with wide variation between controls. A second test in
reverse order was nearly flat (+0.22%). Start with DFlash2 for 2.25
and calibrated MTP for 2.75 on this setup.

See the [verifier, per-run results and parity tests](docs/model-file/trellis-h64-verify.md)
and [Windows launch instructions](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-mtp.md).

### Earlier reader with the serial MTP fix

| Pack | Plain tok/s | Built-in MTP tok/s | Gain in tok/s | Drafts accepted |
| --- | ---: | ---: | ---: | ---: |
| Pumita 2.25 | 106.77 | **165.57** | +58.79 | 359/516 (69.57%) |
| Pumita 2.75 | 107.76 | **167.61** | +59.85 | 342/495 (69.09%) |

These are local RX 9070 XT results with the paired H64 kernel and the
serial MTP state fix. We ran the five Qwen4-HIP tasks once per mode,
greedy, with natural stopping, context 1,024 and all experts resident.
Rates exclude prefill, the first visible token and stop IDs. Gains use
unrounded rates. Every generated ID matched plain decoding within each pack.

Use `--spec 4 --drafter mtp --mtp-max-t 4 --suffix-draft 0` for this
test. Both downloads already contain a drafter. Rebuilding the MTP
layer from Qwen BF16 and loading a separately calibrated H64 bank
gave **195.23** and **208.51 tok/s** respectively in the same check.
The [ready-to-run MTP downloads](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-mtp.md)
include the complete rebuilt model and a separate 216 MiB bank.
See [commands, hashes, acceptance and held-out results](https://github.com/casanovaalonso/pumita/blob/main/experiments/trellis_hip/QWEN_MTP.md).

### Earlier paired-kernel comparison

Median decode tok/s for the five Qwen4-HIP greedy tasks, with natural
stopping and three fresh processes per build. MTP preserved all greedy
output IDs. Sharing weights across pairs of entries of one H64 expert
improved speed on all five tasks with both packs.

| Pack | Original MTP | Paired H64 MTP | Gain, tok/s | Change |
| --- | ---: | ---: | ---: | ---: |
| Pumita 2.25 | 123.90 | **140.96** | +17.06 | +13.8% |
| Pumita 2.75 | 135.46 | **145.86** | +10.40 | +7.7% |

See the [kernel, validation and reproduction details](docs/model-file/trellis-h64-pairs.md).
The original build on these prompts with speculation off measured
106.39 tok/s for 2.25 and 107.71 for 2.75 in a separate series.

### Earlier fixed-length regression

The older 512-token runs include repeated output that favors speculation.
Use the five-task test above to estimate performance with natural stopping.

Qwen4-35B-A3B, Windows 11, HIP 7.2.1, gfx1201 (16 GiB), 32 GiB RAM.
Each rate pools two fresh processes, four 128-token inputs per process,
512 greedy tokens per input, one request at a time. Both modes used direct
PLE reads, context 1,024 and all 10,240 experts on the GPU.

| Pack | Decode tok/s, off | Decode tok/s, MTP (spec 8) | Gain in tok/s | Change |
| --- | ---: | ---: | ---: | ---: |
| Pumita 2.25 · H64 | 108.44 | **150.16** | +41.72 | +38.5% |
| Pumita 2.75 · D275 | 108.15 | **182.22** | +74.07 | +68.5% |

**MTP matched all greedy output IDs on these four prompts for both packs.**
To use it, replace `--spec 0` in the server command below with
`--spec 8 --drafter mtp`. The weights are already in each pack.
Keep `--spec 0` for the published regression. The earlier reader selected
DFlash2 with `--spec 8` alone and changed seven of eight continuations.
The [new reader](docs/model-file/trellis-h64-verify.md) aligns prompt
processing across modes.
See the [paired measurements and replay instructions](https://github.com/casanovaalonso/pumita/blob/main/experiments/trellis_hip/QWEN_SPEC.md).

## Calibrated MTP downloads

Choose [Pumita 2.25](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw/tree/5e4038829f3f8d83bb398ef0e1d9bfaf59db66f0/mtp)
or [Pumita 2.75](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.75bpw/tree/09ecdc699bf9fc3da37c81871ecc34e1f95c0733/mtp).
Download both files from that folder. Use the rebuilt `.basalt` and set
`BASALT_QWEN4_MTP_BANK` to the absolute path of `cal.bin` for the
server process. The [Windows instructions](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-mtp.md) verify
both files, set the draft flags and show how to check the engine log.
The standard launch below is for the original downloads.

## Start a local chat server

The [Windows walkthrough](https://github.com/casanovaalonso/pumita/blob/main/docs/qwen4-amd-windows.md)
sets up Python 3.12, the ROCm/HIP **7.2.1 development SDK**, the H64 build and
a verified pack. The tested host had an RX 9070 XT (gfx1201, 16 GiB) and
32 GiB of RAM. Use the walkthrough first. For subsequent launches, from
this checkout with the same SDK in PATH and the walkthrough's sibling folders:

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
| Fit the host memory budget | [PLE planner](src/models/qwen4exp/load/pin_plan.hpp) · [CPU decoder](src/kernels/cpu/trellis_h64_avx2.cpp) | [Memory limits](tests/models/qwen4exp/pin_plan_test.cpp) · [CPU parity](tests/kernels/trellis_h64_cpu.cpp) |

[Quality and timing evidence](https://github.com/casanovaalonso/pumita/blob/main/experiments/trellis_hip/QWEN_D275.md#development-measurements)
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
