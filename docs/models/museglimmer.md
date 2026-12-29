# Muse Glimmer 1.5 30B

Select `museglimmer` in the [build](../building.md). The engine recognizes
`Muse-Glimmer-1.5-30B` packs with 52 layers and a hidden width of 6,656.
This dense model supports splitting across up to eight GPUs. Use a pack
with the vision encoder for image or video prompts.

The text configuration allows up to 1,048,576 tokens. The engine checks
`--max-context` against the loaded pack's `context_length`. Start at
1,024 and increase only as memory permits. The catalog describes adapter
limits, not a verified memory fit at maximum context.

See [GPU configuration](../configuration/gpus.md) and the
[adapter](../../src/models/museglimmer/adapter.cpp).
