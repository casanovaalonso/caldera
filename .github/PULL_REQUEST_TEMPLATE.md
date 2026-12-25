<!--
One topic per pull request. State what changed and the evidence for it.
Read CONTRIBUTING.md first.
Write "n/a" and the reason for any section this change does not touch.

A community benchmark row is its own kind of pull request: fill "Community benchmark row" and delete the rest.
For a code or docs change: delete "Community benchmark row" and fill the rest.
-->

## Community benchmark row

<!-- Only for a run submission. caldera-bench writes the file; do not edit its numbers by hand. -->

- [ ] This PR holds only `docs/community/runs/<slug>/<id>.json`, with no code or doc change

- Model and pack:
- `--submitter` name (one name, no spaces, at most 40 characters):
- Command, with `HIP_VISIBLE_DEVICES` if set:
- File added or updated:
- `python3 tools/check_benchmarks.py --fix docs/community` result:
- GPU power limit in watts, per card, as recorded in the row:
- Replaces an existing run for this setup: yes / no

The `community` workflow validates the folder. No parity, microbench, or quality section applies to a benchmark row.

## What this changes

<!-- The behaviour before and after. Name the model, GPU target (gfx*), or area. -->

## Why

<!-- The bug, failure, or measurement. Link the issue if there is one. -->

## Change type

- [ ] Kernel or HIP (needs a parity test and a microbench)
- [ ] Engine code outside the kernels (needs `caldera-bench` before and after)
- [ ] Changed numerics (needs the quality suite and the precision page)
- [ ] Python server, tools, or CI (needs tests)
- [ ] Docs only

## Evidence

Fill the rows the change needs. For the rest write "n/a" and why.

| Check | Result |
| --- | --- |
| Parity (new or changed kernel) | max abs and rel error against the kernel it replaces and the CPU reference; output unchanged across batch/window width and token position |
| Microbench | us per call, and GB/s or TFLOP/s against the bytes or FLOPs moved |
| `caldera-bench` | `pp4096`, `pp16384`, `tg conv`, `tg struct`, ms per decode window, and passes/s before and after |
| Quality | greedy identity, or mean KLD, top-1 agreement, and PPL ratio with error bars |
| Docs | `docs/precision/` or relevant docs updated, or why none is needed |

## Benchmark conditions

<!-- Only when the PR makes a performance claim. -->

- GPU model and target (`gfx*`):
- OS and ROCm / HIP SDK version:
- Candidate revision:
- Baseline revision:
- Command and configuration:
- GPU power limit (W):
- Expert placement, pinned the same in both builds:
- ABBA, four measurements in run order:
- Raw output or durable artifact link:

## Tests run

<!-- The command and its result (including `bin/basalt-device --list-devices` if relevant). If a test is missing, say why. -->

## Not in this PR

<!-- Follow-ups split out of this change, to keep it one topic. -->

## Checklist

- [ ] Commits are `area: what it does`, and each one builds. The branch is rebased on `main`.
- [ ] No new tuning flag, or a default that replaces the old path after a measured run on target hardware.
- [ ] Shared code stays model-agnostic, and other models keep their output and speed.
- [ ] Docs updated where the change alters behaviour or numbers.
- [ ] No internal hostnames, private paths, or personal serving configs in comments, messages, or docs.
