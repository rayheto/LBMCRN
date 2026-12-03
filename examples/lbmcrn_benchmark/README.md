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
`build/lbmcrn_benchmark.bin` (1,056,256 B / `0x101E00` in the verified build).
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
| Phase 1 resources | Component initialisation SRAM/PSRAM delta, application free heap, steady-state per-hop compute mean/max (the startup hop is reported separately), over-deadline count, and free-heap drift measured after the startup hop. |
| Phase 1 numbers | 64 frames of INT16 mask codes are captured through `copy_last_mask()` and summarized by a sequence FNV-1a value and per-frame exponents; the phase-1 PCM output is summarized by an FNV-1a value and peak. Optional full dumps are enabled at build time. |
| Phase 2 | `reset()` then replay of the same 512 hops; every emitted sample must match the first run bit-for-bit. This requires `reset()` to clear all four model recurrent states and replay the burn-in. |
| Phase 3 | Two independent instances driven interleaved for 64 hops; both must reproduce the single-instance output, proving the audio processing path has no shared mutable state and the outputs are isolated. Creation/destruction of the instances is serialised by this single-threaded benchmark. |

Expected UART lines include `phase1_startup_shape_errors=0`,
`phase1_length_conserved=1`, `phase1_mask_capture_errors=0`,
`phase2_replay_mismatch_samples=0`, `phase2_replay_mismatch_hops=0` and
`phase3_instances_isolated=1`. Resource and timing lines are measurements for
the flashed board, not fixed values.

The task stack high-water mark is read after phase 1 and again after all
workload phases, so it reflects the real 512-hop/multi-instance peak. Heap
drift starts after the startup hop, so it measures steady-state allocation
behaviour rather than one-time initialisation.

The input vector is deterministic; the firmware prints
`phase1_input_fnv1a32=0x59d969d2`, which must match the `fnv1a32` value printed
by `host/reference.py`. That confirms the board and the host used the same
131,072-sample input.

The benchmark also prints `query_resources()` (backend, state, PSRAM workspace,
internal SRAM, package size and measurement-scope notes), the model identity,
the component version and the task stack high-water mark.

## Measured on hardware (2026-12-03)

Board: XIAO ESP32-S3, MAC `b8:1f:3f:d7:ae:bc`, ESP-IDF 5.5.5. The frozen
133,680 B package at `0x610000` was verified read-only with `verify_flash`
(digest matched) before the benchmark runs. All subsequent application writes
were confined to `0x10000`. Both runs completed without a task-watchdog event.

Clean run (default build, no dumps):

| Metric | Measured |
| --- | ---: |
| `phase1_input_fnv1a32` | `0x59d969d2` |
| `phase1_startup_shape_errors` | 0 |
| `phase1_total_output_samples` / length conserved | 131,072 / 1 |
| `flush` samples / second flush / post-flush status | 256 / 0 / -5 (`kInvalidState`) |
| `phase1_heap_drift_internal` / `psram` | 0 / 0 |
| `phase1_startup_us` | 8,693 |
| `phase1_compute_mean_us` / `max_us` (steady 511 hops) | 9,243 / 9,264 |
| `phase1_over_hop` | 0 |
| `phase2_replay_mismatch_samples` / `hops` | 0 / 0 |
| `phase3_instances_isolated` | 1 |
| `phase1_mask_frames` / `values` / `capture_errors` | 64 / 16,512 / 0 |
| mask exponents | all `-14` |
| `phase1_mask_sequence_fnv1a32` | `0xe0a25a76` (clean and dump runs identical) |
| `phase1_pcm_samples` / `fnv1a32` / `peak` | 131,072 / `0x6dc2ca57` / 6,699 |
| task stack high-water (phase 1 / final) | 4,096 B / 4,096 B |

Measured resources (benchmark application, not full XIAO usage):

| Quantity | Measured |
| --- | ---: |
| `model_init_us` | 141,321 |
| `query_state_bytes` | 65,864 |
| `query_internal_sram_bytes` (runtime) | 11,352 |
| model/init internal delta | 20,876 B |
| model/init PSRAM delta | 291,252 B |
| application free internal / PSRAM | 300,607 B / 7,052,708 B |
| final recovered internal / PSRAM | 20,396 B / 286,648 B |

The init deltas include the component state, kissfft configurations, state
snapshots and the ESP-DL GRU caches, not only the model package. The
`query_psram_workspace_bytes = 279,656` value in the static contract is the
inherited probe-scope constant, not a new measurement.

All compute figures are per-hop inference times over a 16 ms hop period, not
CPU utilization and not acoustic end-to-end latency. Free-heap and stack values
are snapshots, not model memory increments.

Dump run (`LBMCRN_BENCH_DUMP_MASK=1 LBMCRN_BENCH_DUMP_PCM=1`):

- The input FNV, mask sequence/per-frame digests, exponents, PCM FNV and peak
  were identical to the clean run, so the two builds are deterministic.
- The `MASK_DUMP` contained 64 × 258 int16 values and the `PCM_DUMP` contained
  131,072 int16 values; both parsed and matched their reported digests.
- Compared with the `StreamingLBMCRN` float32 reference quantized to PCM16:
  `max_abs_diff = 1,689` LSB, `rms_diff = 15.305` LSB, correlation `0.999395`,
  best scale `1.023966`, SNR `27.344 dB`. The largest differences are confined
  to the final flush-tail samples (last 10 samples of hop 511); the per-hop max
  difference is 13 LSB (p50) and 55 LSB (p95).
- The same-input INT16 mask reference is now frozen at
  [`reference/bench_mask_ref_64x258.npy`](reference/bench_mask_ref_64x258.npy)
  and the captured hardware dump matches it exactly: `max_lsb = 0`,
  `mask_mismatches = 0`, `mask_frame_mismatches = 0` over all `16,512`
  values, with both the device dump and the reference reporting
  `mask_sequence_fnv1a32 = 0xe0a25a76`. No strict PCM tolerance is defined;
  the PCM result is reported, not declared a pass against an unspecified
  threshold.

## Numeric verification (mask parity and PCM)

The benchmark prints a compact evidence set by default:

- `phase1_mask_frames=64`, `phase1_mask_values=16512` and
  `phase1_mask_capture_errors=0`; the 64 frames are the model frames produced
  by the first 64 input hops after the zero-input burn-in, in order;
- `phase1_mask_sequence_fnv1a32`, `phase1_mask_frame_fnv1a32` (64 per-frame
  digests) and the 64 per-frame mask exponents;
- `phase1_pcm_samples=131072`, `phase1_pcm_fnv1a32` and `phase1_pcm_peak`;
- the input `phase1_input_fnv1a32`, which must match the host vector.

For value-level comparison, build with the optional dumps:

```sh
LBMCRN_BENCH_DUMP_MASK=1 LBMCRN_BENCH_DUMP_PCM=1 \
  bash examples/lbmcrn_benchmark/build.sh build
```

This adds `MASK_DUMP_BEGIN/END` (64 × 258 int16 values in canonical
real-then-imaginary order) and `PCM_DUMP_BEGIN/END` (131,072 int16 values)
after phase 1. They do not affect the measured real-time path.

Then verify a captured UART log against the bundled same-input reference:

```sh
python3 examples/lbmcrn_benchmark/host/reference.py --verify-device bench.log \
  --mask-reference examples/lbmcrn_benchmark/reference/bench_mask_ref_64x258.npy \
  --pcm-reference /tmp/bench_input_reference.wav
```

Add `--pcm-tolerance <LSB>` only when a project-specific PCM tolerance is
defined; without it the PCM difference is reported.

`reference.py --verify-device` always checks the input FNV-1a, output-length
conservation and mask structure. With `--mask-reference` it reports
`mask_max_lsb` and the mismatch count against a `(64, 258)` int16 reference
(`.npy` or raw little-endian int16) covering the same 64 model frames. With
`--pcm-reference` it reports PCM length, `max_abs_diff` and RMS difference;
add `--pcm-tolerance` for a PASS/FAIL verdict. The bundled reference was
generated from the component's own quantized band codes replayed through the
frozen INT16 graph export; its provenance and hashes are documented in
[`reference/README.md`](reference/README.md). Running the command above against
the captured 2026-12-03 dump reports `mask_max_lsb=0`,
`mask_mismatches=0`, `mask_frame_mismatches=0` and `OVERALL=PASS`.

## Host test vector and reference

`host/reference.py` is dependency-free for vector generation. It reproduces the
firmware's deterministic integer-only triangle + LCG PCM16 input:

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

The firmware emits PCM only through the optional UART dump; this script
generates the same input, produces the float streaming reference, and verifies
a captured device log/dump with `--verify-device`.

## Verification status

- ESP-IDF 5.5.5 clean build: zero errors, application 1,056,256 B
  (`0x101E00`); the mask+PCM dump build is 1,056,432 B (`0x101EB0`).
- Host component contract suite: 3/3 passing (O2 zero-allocation and
  ASan/UBSan).
- On-device clean and dump runs completed on 2026-12-03 with the results above:
  deterministic output, zero heap drift, zero over-deadline hops, reset replay
  and dual-instance isolation passing, and mask/PCM digests matching between
  the two builds.
- Same-input integer mask parity is verified: all 16,512 values across the 64
  captured frames match `reference/bench_mask_ref_64x258.npy` with
  `max_lsb = 0` (`mask_sequence_fnv1a32 = 0xe0a25a76`).

## Licenses

The example code is MIT. ESP-DL, kissfft and the pinned registry components
keep their upstream licenses; see
[`examples/xiao_xvf3800_uac/THIRD_PARTY_NOTICES.md`](../xiao_xvf3800_uac/THIRD_PARTY_NOTICES.md)
and the license files under `components/esp-dl` and `components/kissfft`.