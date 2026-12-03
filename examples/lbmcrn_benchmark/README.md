# LBMCRN pure-inference benchmark

A minimal ESP-IDF 5.5.5 example that consumes
[`components/lbmcrn`](../../components/lbmcrn) with no I2S, USB audio or GPIO
bindings. It loads the frozen INT16 model from the `models` partition, drives
512 consecutive hops, and prints alignment, consistency, timing and resource
evidence over UART.

## Repository layout

```text
examples/lbmcrn_benchmark/
  build.sh                  ESP-IDF wrapper (r5 recipe)
  firmware/
    CMakeLists.txt          project + complete r5 CAP2_* switches
    partitions.csv          app at 0x10000, models at 0x610000
    sdkconfig               ESP-IDF 5.5.5, octal PSRAM @80 MHz, -O2
    dependencies.lock       resolved registry dependencies
    main/                   benchmark source and component manifest
  host/reference.py         deterministic test-vector / StreamingLBMCRN helper
```

The vendored ESP-DL, kissfft and the LBMCRN component live at the repository
root under `components/`; this example discovers them through
`EXTRA_COMPONENT_DIRS`.

## Build

Use ESP-IDF 5.5.x. Source `export.sh`, then from the repository root:

```sh
bash examples/lbmcrn_benchmark/build.sh build
```

A clean ESP-IDF 5.5.5 build completes with zero errors and produces
`build/lbmcrn_benchmark.bin` (1,050,320 B / `0x1006D0` in the verified build).
The default build directory is `examples/lbmcrn_benchmark/build`; set
`LBMCRN_BUILD_DIR` to use another directory.

The project applies the accepted r5 recipe: `release` mode, `all_psram` GRU
placement (`CAP2_GRU_LUT_PSRAM=1`, `CAP2_GRU_HOT_PSRAM=1`), shared GRU LUTs,
batched GRU tiles, hardware quantisation, tiled transpose, inline concat, view
transpose, grouped mix GEMV, unpacked time-FC weights, the branchless LUT getter
and the allocation audit. The same flags are visible in the component compile
command.

## Provisioning and run

The benchmark uses the same partition layout as the XIAO example:

| Partition | Type | Offset | Size |
| --- | --- | ---: | ---: |
| `factory` app | app | `0x10000` | `0x600000` |
| `models` | data | `0x610000` | `0x1f0000` |

Write the application and the frozen package, then monitor over UART:

```sh
python -m esptool --chip esp32s3 -p <PORT> -b 921600 write_flash \
  0x0      examples/lbmcrn_benchmark/build/bootloader/bootloader.bin \
  0x8000   examples/lbmcrn_benchmark/build/partition_table/partition-table.bin \
  0x10000  examples/lbmcrn_benchmark/build/lbmcrn_benchmark.bin \
  0x610000 checkpoints/lbmcrn-v1.0-int16.espdl
idf.py -C examples/lbmcrn_benchmark/firmware -B examples/lbmcrn_benchmark/build monitor
```

The model artifact is 133,680 B with SHA-256
`9b425160c2125002b79528fc846c9b934488a4292d4953ac4409b8c6eee1cfc9`.
The component does not re-verify the package hash at runtime.

## What the benchmark checks

| Phase | Evidence |
| --- | --- |
| Phase 1 | 512 consecutive hops: the first call reports 0 output samples, every later call reports 256; `flush()` reports 256; a second flush reports 0; `process_256()` after flush returns `kInvalidState`. Total output samples equal `512 * 256`. |
| Phase 1 resources | Component initialisation SRAM/PSRAM delta, application free heap, per-hop compute mean/max, over-deadline count, and free-heap drift across the 512-hop run. |
| Phase 2 | `reset()` then replay of the same 512 hops; every emitted sample must match the first run bit-for-bit. This requires `reset()` to clear all four model recurrent states. |
| Phase 3 | Two independent instances driven interleaved for 64 hops; both must reproduce the single-instance output, proving there is no shared mutable state. |

Expected UART lines include `phase1_startup_shape_errors=0`,
`phase1_length_conserved=1`, `phase2_replay_mismatch_samples=0`,
`phase2_replay_mismatch_hops=0` and `phase3_instances_isolated=1`. Resource and
timing lines are measurements for the flashed board, not fixed values.

The input vector is deterministic; the firmware prints
`phase1_input_fnv1a32=0x59d969d2`, which must match the `fnv1a32` value printed
by `host/reference.py`. That confirms the board and the host used the same
131,072-sample input.

The benchmark also prints `query_resources()` (backend, state, PSRAM workspace,
internal SRAM, package size and measurement-scope notes), the model identity,
the component version and the task stack high-water mark.

## Host test vector and reference

`host/reference.py` is dependency-free for vector generation. It reproduces the
firmware's deterministic multitone + integer-LCG PCM16 input:

```sh
python3 examples/lbmcrn_benchmark/host/reference.py --output /tmp/bench_input.wav
```

With the repository inference dependencies installed, `--compare` also runs
`StreamingLBMCRN` over the same vector and writes a PCM16 reference using
`clip(rint(float64(y) * 32768), -32768, 32767)`:

```sh
python3 examples/lbmcrn_benchmark/host/reference.py \
  --output /tmp/bench_input.wav --compare
```

The firmware does not emit PCM over USB in this example; the script documents
how to generate the same input and the float streaming reference for a future
on-device comparison.

## Verification status

- ESP-IDF 5.5.5 clean build: zero errors, application 1,050,320 B.
- Host component contract suite: 3/3 passing (O2 zero-allocation and
  ASan/UBSan).
- On-device execution of this benchmark has **not** been run in the current
  environment. No on-device timing, heap-drift or replay result is claimed
  here.

## Licenses

The example code is MIT. ESP-DL, kissfft and the pinned registry components
keep their upstream licenses; see
[`examples/xiao_xvf3800_uac/THIRD_PARTY_NOTICES.md`](../xiao_xvf3800_uac/THIRD_PARTY_NOTICES.md)
and the license files under `components/esp-dl` and `components/kissfft`.