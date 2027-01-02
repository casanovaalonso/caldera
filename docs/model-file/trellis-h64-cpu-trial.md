# Circular H64 CPU parity and AVX2 trial

This page describes the isolated CPU trial. The engine now has a separate
[optional AVX2 reader](trellis-h64.md#build-and-test) for host experts,
enabled by `-DBASALT_H64_CPU_AVX2=ON`. The portable reader remains the default.

Build the `trellis_h64_cpu` test with the pinned H64 table. The test binary adds a diagnostic
comparison on x86-64 Clang or GCC when runtime AVX2 detection succeeds.
Pass `--bench-avx2` to require AVX2. A normal test on other targets
can pass without exercising the trial.

The diagnostic reconstructs four adjacent 64-weight blocks at a time
with the generated reverse-pair table. It preserves the float multiply,
double butterfly, column signs, rounding and serial double dot product.
The independent reference extracts six wrapped symbols for each weight
and multiplies by a dense Walsh matrix. The test checks every weight,
then compares the trial with the native expert at one and three tokens.
A fixed seed produces the activations. It checks bad scales separately.

```powershell
cmake --build $build --target trellis_h64_cpu qwen4exp_mapped_picks_test
ctest --test-dir $build -R '^(trellis_h64_cpu|trellis_h64_mode|qwen4exp_mapped_picks_test)$' --no-tests=error --output-on-failure
& "$build/trellis_h64_cpu.exe" --bench-avx2
& "$build/trellis_h64_cpu.exe" --bench-avx2 expert.bin
```

The optional file contains exactly one 884,736-byte expert in gate, up,
down order. To extract expert e from a validated uniform layer file,
read 884,736 bytes at offset e × 884,736. Never use a whole model file
or the older non-circular layout as a fixture.

Each timing covers one complete hot expert on one CPU thread. Four ABBA
rounds compare the native and trial paths with identical weights and inputs.
Reported GB/s counts the packed weight bytes once per call. The trial uses
contiguous activations instead of the native row interface. Neither path
includes activation copies, routing, thread-pool scheduling or GPU work.
This test cannot predict end-to-end speed or isolate the cost of the
decoder alone. With every expert resident, a cache miss does not occur.
