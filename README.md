# Caldera · Pumita for Qwen4 on Radeon

This fork of [Caldera](https://github.com/yassinsolim/caldera) runs the
two [Pumita](https://github.com/casanovaalonso/pumita)
Qwen4-35B-A3B packs on a single AMD GPU. One HIP build loads either pack
and exposes Caldera's chat interface and OpenAI-compatible API.

For the experimental [Mistral 5 Nano text path](docs/pumita-nano.md),
use a Mistral-enabled build. The guide covers conversion, AVX2 + HIP
generation and how to verify speculative decoding against greedy output.

**[Pumita companion repository](https://github.com/casanovaalonso/pumita)** ·
[Pumita 2.25 files](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.25bpw) · [Pumita 2.75 files](https://huggingface.co/casanovalonso/Qwen4-35B-A3B-Pumita-2.75bpw) ·
[General Caldera documentation](docs/caldera.md)

For an extracted Pumita Windows kit, start with `docs/pumita-windows.md`
in the matching Pumita checkout. For a source build, use its
`docs/qwen4-amd-windows.md`; for Python callers and model identities, see
`docs/pumita-api.md` and `docs/pumita-models.md` in that checkout. These
paths describe the accompanying source tree, not availability of a published kit.

## Which reader do I need?

| Model file | What this fork reads | Expert section |
| --- | --- | ---: |
| `Qwen4-35B-A3B-Pumita-2.25bpw.basalt` | [Uniform circular H64](docs/model-file/trellis-h64.md), 2.25 bits per routed weight | 8.44 GiB |
| `Qwen4-35B-A3B-Pumita-2.75bpw.basalt` | [D275](docs/trellis-h64-mixed.md), H64 and scalar Q4 selected per expert and projection | 10.31 GiB |
| [Caldera STQ packs](docs/models/qwen4-35b-a3b.md#community-stq-packs) | Existing STQ PAIR1 path | Varies by pack |

`qwen4:2.25` and `qwen4:2.75` are the CLI names; the numeric aliases still
work. The catalog in Pumita records the full pack sizes, pinned SHA-256 values,
download revisions and tested engine requirements. The table above describes
only the routed expert sections, not the size of the full model files.
Nano is a separate experimental text path, not one of these official Qwen4
packs; it needs the [Mistral-enabled reader and conversion](docs/pumita-nano.md).

Caldera already provides AMD inference, expert caching, model tokenization and
the server. **Use this fork for the H64 formats.** It checks the layout,
codebook and scales, and dispatches HIP kernels that read the compressed
experts. The companion repository supplies the BF16 quantizer, the required
16 KiB level table and regression fixtures.
A generic build without the H64 table cannot load these files.
This guide describes the fork's H64 reader. General upstream Caldera build
instructions and other GPU targets do not by themselves establish support for
these packs. Use compatible Pumita and Caldera revisions together, and record
both revisions when reporting a result; an arbitrary `main` or upstream build
is not an interoperability guarantee.

For new quantizations, see [Pumita export and the Windows H64 release profile](docs/pumita-export.md).

## Start a local chat server

With an extracted kit, follow the companion kit guide above and use its
`pumita.cmd`; setup installs the chat dependencies and keeps the SDK path and
state with that kit unless `PUMITA_HOME` is explicitly set. For the standalone
CLI, install its chat dependencies, configure HIP 7.2.1, and register this
built checkout from its root:

```powershell
pumita install qwen4:2.75 --caldera .
pumita verify --mode integrity
pumita verify --mode load
pumita verify
pumita chat
```

Use `--offline --file PATH` with `install` for an existing official pack.
`models` reports registration and file presence/size, not a verified hash.
`verify --mode integrity` checks the pinned bytes without a GPU; `--mode load`
starts and stops the engine; bare `verify` runs the pinned greedy regression.
Local custom packs support integrity and load checks but have no pinned
regression oracle. `benchmark` reports the verified panel's timings, not a
comparison. See the companion API and models guides for details.

The manual walkthrough sets up Python 3.12, the ROCm/HIP **7.2.1 development
SDK**, the H64 build and a verified pack. The tested host had an RX 9070 XT
(gfx1201, 16 GiB) and 32 GiB of RAM. After following its manual download steps,
use the actual path of that downloaded file below. A CLI download instead lives
under `PUMITA_HOME/weights` (or `~/.pumita/weights` for the standalone CLI);
`pumita models` shows the registered path. From this checkout:

```powershell
$python = (Resolve-Path ../pumita/.venv/Scripts/python.exe).Path
$model = (Resolve-Path ../pumita/weights/Qwen4-35B-A3B-Pumita-2.75bpw.basalt).Path
$experts = (Resolve-Path data/profiles/qwen4exp-40x256.prof).Path
$env:HIP_VISIBLE_DEVICES = '0' # Replace with the physical HIP ordinal of the Radeon.
& ./bin/basalt.exe serve $model --python $python --host 127.0.0.1 --port 8080 --gpu 0 --expert-profile $experts --max-context 1024 --prefill 256 --prompt-cache 0 --spec 0 --ple-io direct --alias qwen4
```

For uniform H64, change only the model filename to the first row above.
Keep the executable under `bin` and the Python server sources in place.
Once the weights load, open [localhost](http://127.0.0.1:8080/) or send a
request to the OpenAI-compatible API. `pumita serve` starts the API without
opening a browser; `pumita chat` opens the local UI. See the companion
`docs/pumita-api.md` for the CLI and HTTP examples.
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

[Build internals](docs/model-file/trellis-h64.md)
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
