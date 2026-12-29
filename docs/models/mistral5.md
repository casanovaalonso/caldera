# Mistral 5 Nano

Select `mistral5` in the [build](../building.md). The engine recognizes
`Mistral-5-Nano` packs with 72 layers and 512 experts per layer. It
can keep experts in RAM or use peer mode with up to five secondary GPUs.
Image input requires a pack with the vision weights.

The [source model](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
supports a context of up to 1,048,576 tokens. Check the actual pack's
`context_length` before setting `--max-context`. Start at 1,024 and
increase only as memory permits. The catalog describes adapter limits,
not a verified memory fit at maximum context.

See [GPU configuration](../configuration/gpus.md) and the
[adapter](../../src/models/mistral5/adapter.cpp).
