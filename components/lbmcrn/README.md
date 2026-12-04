# `components/lbmcrn` — LBMCRN v1.0 inference component

Standalone C++17 inference component for the frozen LBMCRN v1.0 INT16 model
(29,220 parameters, 16 kHz mono, 256-sample / 16 ms hop, `all_psram`,
`arithmetic_prelu`, 133,680 B ESP-DL package).

The public header contains no ESP-IDF, ESP-DL, kissfft, TinyUSB, FreeRTOS or
board-IO includes. ESP-DL and kissfft are private implementation dependencies,
so a consumer only needs `lbmcrn_component.h` and the component link target.

```text
components/
  lbmcrn/
    CMakeLists.txt          if(IDF_TARGET) target backend + Kconfig r5 macros / host backend
    Kconfig                 GRU placement, r5 kernel switches, build mode, window source
    idf_component.yml       ESP-IDF Component Manager manifest (v0.1.0, esp32s3)
    include/lbmcrn_component.h
    src/espdl_backend.cpp   ESP-IDF + ESP-DL INT16 backend
    src/host_reference.cpp  host contract/reference backend (no model)
    src/lbmcrn_pcm16.h      clip(rint(float64(y) * 32768)) conversion
    src/window_ref.h        frozen sqrt-Hann analysis window
```

## ESP-IDF Component Manager integration

Consumer projects only need a minimal top-level `CMakeLists.txt` and an
`override_path` entry in `main/idf_component.yml` (no `EXTRA_COMPONENT_DIRS`
or manual `CAP2_*` build flags required):

```yaml
# main/idf_component.yml
dependencies:
  lbmcrn:
    override_path: "/path/to/LBMCRN/components/lbmcrn"
```

```cmake
# main/CMakeLists.txt
idf_component_register(SRCS "main.cpp" INCLUDE_DIRS "." REQUIRES lbmcrn)
```

`components/lbmcrn/idf_component.yml` pulls in the sibling vendored `esp-dl`
and `kissfft` components plus the pinned registry dependencies
(`espressif/dl_fft` `0.8.0`, `espressif/esp_new_jpeg` `1.0.2`,
`espressif/cmake_utilities` `1.4.1`).

All frozen v1.0 r5 kernel and memory-placement switches are configured via
`idf.py menuconfig` under **Component config → LBMCRN Audio Denoiser**
(`components/lbmcrn/Kconfig`), defaulting to the hardware-accepted `all_psram`
r5 recipe (`CAP2_GRU_LUT_PSRAM=1`, `CAP2_GRU_HOT_PSRAM=1`,
`CAP2_GRU_SHARED_LUT=1`, `CAP2_GRU_BATCH=1`, `CAP2_GRU_TILE=8`,
`CAP2_FAST_QUANT=1`, `CAP2_FAST_TRANSPOSE=1`, `CAP2_VIEW_TRANSPOSE=1`,
`CAP2_CONCAT_FAST=1`, `CAP2_TIMEFC_UNPACK=1`, `CAP2_LUT_FAST=1`,
`CAP2_MIX_GEMV=2`, `CAP2_MEM_AUDIT=1`).

## API

```cpp
#include "lbmcrn_component.h"

lbmcrn::Config config;  // defaults: "models" partition, arena 0, param_copy true
config.runtime_mode = lbmcrn::RuntimeMode::kSingleCore;

lbmcrn::Instance* inst = nullptr;
lbmcrn::Status status = lbmcrn::create_and_init(&inst, config);

int16_t in[256];
int16_t out[256];
size_t out_samples = 0;

status = lbmcrn::process_256(inst, in, out, &out_samples);  // out_samples == 0
status = lbmcrn::process_256(inst, in, out, &out_samples);  // out_samples == 256

status = lbmcrn::flush(inst, out, &out_samples);            // final 256-sample tail
lbmcrn::destroy(inst);
```

| Function | Contract |
| --- | --- |
| `component_version()` | Component semantic version, independent of the model identity. |
| `model_identity()` | Target: `lbmcrn-v1.0-int16-all_psram-arith_prelu`. Host: `lbmcrn-host-contract-reference`. |
| `query_resources()` | Backend-tagged resource contract; see the table below. |
| `create_and_init()` | Validates `Config`, allocates through `Config::allocator`, loads the model and resolves graph ports. On failure `*out_inst` is unchanged and every partial allocation is released. |
| `reset()` | Clears analysis history, OLA accumulators, startup/flush state and all four model recurrent states. |
| `process_256()` | First call after create/reset is the startup hop (`*out_samples == 0`, optional output buffer zeroed). Later calls emit 256 samples. Returns `kInvalidState` after `flush()` until `reset()`. |
| `flush()` | Drains the final 256-sample OLA tail with `ola_y[i] / max(ola_w[i], 1e-8f)`. Idempotent; returns `*out_samples == 0` before any input or on a second call. |
| `destroy()` | Releases model, kissfft configurations, state snapshots and the instance. `nullptr`-safe. |
| `copy_last_mask()` | Diagnostic only: copy the most recent INT16 mask codes (canonical real-then-imaginary order) and exponent for parity tooling. No allocation; returns `kUnsupported` on the host backend. |
| `frames_processed()` / `is_flushed()` / `startup_complete()` | Read-only, `nullptr`-safe queries. |

### `Config` and `Allocator`

- `model_source = kFlashPartition` (default) reads the package from the data
  partition named by `partition_label` (`"models"` by default).
- `model_source = kMemoryBuffer` reads a caller-owned read-only buffer
  (`model_buffer` + `model_buffer_bytes`); the buffer must stay valid for the
  instance lifetime, should be 16-byte aligned, and must be at least
  `kInt16PackageBytes` (133,680 B). The component does not copy or verify the
  package identity.
- `arena_bytes` (default 0) and `param_copy` (default true) are passed to
  ESP-DL unchanged.
- `runtime_mode` selects `kSingleCore` (default, the accepted recipe) or
  `kMultiCore`.
- `Allocator::alloc(bytes, prefer_psram, ctx)` must return 16-byte aligned
  memory. `prefer_psram` is a placement hint; the default target allocator uses
  `heap_caps_aligned_alloc(16, ...)` with PSRAM or internal-SRAM caps and falls
  back to the default heap. Leaving both function pointers null selects the
  platform default allocator; supplying only one is `kInvalidArg`.

## Audio semantics

- 16 kHz, mono, PCM16 in and PCM16 out, unity gain (no AGC, makeup gain or
  limiter). The example performs I2S channel selection and `>>16` extraction;
  none of that is in the component.
- 512-sample analysis window / 256-sample hop. The 16 ms hop is the frame
  period, not an acoustic end-to-end latency.
- **Startup alignment matches `stream/streamer.py`:** `create_and_init()` and
  `reset()` execute the zero-input causal burn-in frame, which also moves every
  ESP-DL GRU lazy allocation out of the real-time path. The first input hop
  then runs only frame 1 `[0, hop0]`, discards its output and reports
  `*out_samples == 0`. From the second input hop onward every call emits 256
  samples. The startup hop may pass `out_pcm16 == nullptr`; if a buffer is
  supplied, 256 zero samples are written.
- **Steady-state timing:** `process_256()` runs exactly one model inference on
  every call, including the startup hop, and performs no dynamic allocation.
- **`flush()`** drains one final 256-sample hop from the OLA accumulator with
  squared-window normalisation (`ola_y / max(ola_w, 1e-8f)`), where `ola_w`
  accumulates `window[i] * window[i]`. After an integral number of input hops,
  the total output sample count equals the total input sample count. A second
  flush (or a flush before any input) returns 0 and `kOk`.
- **PCM16 conversion** is `clip(rint(float64(y) * 32768.0), -32768, 32767)`:
  IEEE-754 round-to-nearest, ties-to-even, with saturation.
- The kernel recipe is unchanged from the accepted r5 build: frozen sqrt-Hann
  window, `log1p(|X|)` / `Re/max(|X|,1e-6)` / `Im/max(|X|,1e-6)` features,
  ERB 65 + 64 weights, `write_quant`, ESP-DL INT16 inference, four-port state
  carry, and inverse ERB expansion. The component replaces only the fixed-scale
  OLA/output stage with the Python-aligned squared-window OLA, one-hop
  alignment, `flush()` and `float64 rint` PCM16 output.

## Threading and state

- The audio processing path (`process_256()`, `flush()`, `reset()`) keeps all
  mutable audio state in `Instance`; separate instances have isolated outputs.
- Under the r5 `CAP2_GRU_SHARED_LUT=1` recipe, `create_and_init()` and
  `destroy()` update ESP-DL's reference-counted shared GRU lookup-table
  registry. Cross-instance creation/destruction must therefore be serialised
  by the caller. Concurrent processing of already-created instances remains
  isolated.
- One instance must be driven by one thread at a time. Serialise calls to the
  same instance in the caller.
- `process_256()`, `flush()` and `reset()` perform no dynamic allocation. The
  burn-in executed by `create_and_init()`/`reset()` warms the ESP-DL GRU caches
  so the first real-time call does not allocate either.

## Resource contract

`query_resources()` is backend-tagged. `state_bytes` below is a compile-time
`sizeof` measurement from the verified ESP-IDF 5.5.5 / esp32s3 build.
`psram_workspace_bytes` is the inherited probe-scope constant for the frozen
package. `internal_sram_bytes` was confirmed at runtime on the esp32s3 target
(11,352 B: 560 B model cold-start increment plus two 5,396 B kissfft
configurations). The benchmark's on-device init/heap deltas are reported in
its README and in the measurement note below.

| Field | Target backend | Host reference |
| --- | ---: | ---: |
| `backend` | `esp-idf-espdl-int16` | `host-contract-reference` |
| `state_bytes` | 65,864 B (`sizeof(Instance)` 65,720 + `sizeof(dl::Model)` 144); dominant term is the 64×192 ERB weight table | 5,168 B |
| `psram_workspace_bytes` | 279,656 B — measured cold-start PSRAM increment of the frozen package on XIAO ESP32-S3 (probe scope, not full-application usage) | 0 |
| `internal_sram_bytes` | 11,352 B (560 B model cold-start increment + two 5,396 B kissfft configurations on the target) plus small per-instance state snapshots sized from the model | 0 |
| `model_package_bytes` | 133,680 B | 0 |

The target instance state and the `dl::Model` object are acquired through
`Config::allocator`. ESP-DL allocates its own tensor workspace internally;
`psram_workspace_bytes` describes that measured increment, not an allocator
reservation. The static query does not include the model-dependent state
snapshot buffers; they are small internal-RAM allocations made at create time.

## Model provisioning

The default partition layout used by both examples:

| Partition | Type | Offset | Size |
| --- | --- | ---: | ---: |
| `factory` app | app | `0x10000` | `0x600000` |
| `models` | data | `0x610000` | `0x1f0000` |

Write the repository artifact `checkpoints/lbmcrn-v1.0-int16.espdl`
(133,680 B, SHA-256
`9b425160c2125002b79528fc846c9b934488a4292d4953ac4409b8c6eee1cfc9`)
at `0x610000`. The component loads it by label; no filesystem is involved.
The component does not re-verify the package SHA-256 at runtime.

## Build and verification

Host contract tests (no ESP-IDF, no model):

```sh
python3 -m unittest tests/test_cpp_component.py -v
```

The tests run `-std=c++17 -O2 -Wall -Wextra -Werror` with
`--wrap=malloc/calloc/realloc/aligned_alloc` and global `operator new`
overrides, plus an ASan/UBSan build. They cover zero real-time allocation,
500-frame interleaved instances, one-hop startup, flush length conservation and
idempotency, post-flush state rejection, reset replay determinism, allocator
alignment/OOM rollback, PCM16 ties-to-even/saturation and honest identity.

ESP-IDF 5.5.5 clean builds of the two examples that consume this component:

| Project | Application binary | Result |
| --- | ---: | --- |
| `examples/xiao_xvf3800_uac` | 1,124,016 B (`0x1126B0`) | zero errors |
| `examples/lbmcrn_benchmark` | 1,056,256 B (`0x101E00`) | zero errors |

Both builds apply the complete r5 `CAP2_*` recipe (`all_psram`, shared LUT,
batched GRU, fast quantisation/transpose, LUT fast path, etc.) to the component
and the vendored ESP-DL.

### On-device results (2026-12-03)

XIAO ESP32-S3, MAC `b8:1f:3f:d7:ae:bc`, ESP-IDF 5.5.5; only the application
partition `0x10000` was written. The `models` partition was verified read-only
with `verify_flash` (133,680 B digest matched).

- **Benchmark:** 512 hops on device with `input_fnv1a32 = 0x59d969d2`,
  `heap_drift_internal = 0`, `heap_drift_psram = 0`, `over_hop = 0`, reset
  replay mismatch 0, dual-instance isolation 1. Steady per-hop compute was
  9,243 µs mean / 9,264 µs max over 511 hops. Init deltas were 20,876 B
  internal and 291,252 B PSRAM; application free heap was 300,607 B internal
  and 7,052,708 B PSRAM. 64 frames / 16,512 mask integers were captured with
  zero capture errors (all exponents `-14`), and the clean and dump builds
  produced identical mask and PCM digests (`0xe0a25a76` / `0x6dc2ca57`).
- **PCM reference comparison:** against the quantized float32
  `StreamingLBMCRN` reference, `max_abs_diff = 1,689 LSB`,
  `rms_diff = 15.305 LSB`, correlation 0.999395, SNR 27.344 dB; the largest
  differences are confined to the final flush-tail samples. The same-input
  INT16 mask reference frozen at
  `examples/lbmcrn_benchmark/reference/bench_mask_ref_64x258.npy` matches the
  captured dump exactly: `max_lsb = 0` and zero mismatches over all 16,512
  values, with `mask_sequence_fnv1a32 = 0xe0a25a76`.
- **XIAO componentized example:** two consecutive USB-triggered
  flash/verify/audio-recovery cycles passed (stage 3, `bypass = 0`,
  `over_hop = 0`); bypass on/off returned the expected state; a 300 s /
  4,800,000-sample recording completed with zero xruns, zero clipped samples,
  and zero steady-state increments in `rx_errors`, `dma_overruns`,
  `input_drops`, `over_hop`, `usb_underflows` and `usb_overflows` over the
  290 s window. Steady per-hop compute was 9,378 µs mean / 9,635 µs max; free
  heap was 267,091 B internal and 7,029,720 B PSRAM at both t≈5 s and t≈295 s.

All compute figures above are per-hop inference times over a 16 ms hop period,
not CPU utilization and not acoustic end-to-end latency. Free-heap values are
snapshots, not model memory increments.

The benchmark prints a 64-frame INT16 mask digest/exponents and a phase-1 PCM
digest, and can emit optional full mask/PCM dumps. The host tool
`examples/lbmcrn_benchmark/host/reference.py --verify-device` parsed the
on-device dumps and matched the input FNV, mask structure/digests and PCM
digest. Value-level mask parity is verified against the frozen same-input
reference (`max_lsb = 0`, zero mismatches across 64 frames / 16,512 values);
see `examples/lbmcrn_benchmark/reference/README.md` for provenance and hashes.

## Licensing

The component code is MIT. ESP-DL, kissfft and the pinned registry components
keep their upstream licenses; see the parent repositories and
`examples/xiao_xvf3800_uac/THIRD_PARTY_NOTICES.md`.