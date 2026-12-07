#pragma once

// Standalone LBMCRN v1.0 inference component API (C++17, no exceptions).
//
// This header is intentionally free of ESP-IDF, ESP-DL, kissfft, USB-audio,
// FreeRTOS and board-IO headers. Consumers can include it from any C++17
// translation unit; the platform backend stays private to the component.
//
// Audio contract
// --------------
// * 16 kHz, mono, PCM16 in and PCM16 out.
// * Unity gain: the component applies no AGC, no makeup gain and no limiter
//   beyond the PCM16 saturation below.
// * Fixed 256-sample (16 ms) hop. 16 ms is the hop period, not an acoustic
//   end-to-end latency.
// * Output alignment follows `stream/streamer.py`:
//     - the first `process_256()` call consumes the startup hop (causal
//       warm-up) and reports `*out_samples == 0`;
//     - every later call reports `*out_samples == 256`;
//     - `flush()` drains one final 256-sample OLA tail so that, after an
//       integral number of input hops, the total number of emitted samples
//       equals the total number of input samples.
// * `flush()` uses squared-window OLA normalisation:
//   `y[i] = ola_y[i] / max(ola_w[i], 1e-8f)` where `ola_w` accumulates
//   `window[i] * window[i]`. Calling `flush()` again is idempotent and
//   reports `*out_samples == 0` with `kOk`.
// * After `flush()` and before `reset()`, `process_256()` returns
//   `kInvalidState`.
// * PCM16 output conversion is `clip(rint(float64(y) * 32768.0),
//   -32768, 32767)`: IEEE-754 round-to-nearest, ties-to-even, with
//   saturation.
//
// Threading and state
// -------------------
// * Audio processing path: `process_256()`, `flush()` and `reset()` keep all
//   mutable audio state inside `Instance`. Distinct instances share no mutable
//   audio state and their outputs are fully isolated.
// * `create_and_init()` and `destroy()` are not mutually thread-safe on the
//   ESP-IDF target when the r5 recipe sets `CAP2_GRU_SHARED_LUT=1`: ESP-DL
//   keeps a reference-counted shared GRU lookup-table registry, so callers
//   must serialise creation/destruction of different instances. Audio
//   processing of already-created instances remains isolated.
// * One instance must be driven by one thread at a time; serialise calls to
//   the same instance in the caller. `process_256()`, `flush()` and `reset()`
//   perform no dynamic allocation: the one-time ESP-DL GRU cache warm-up is
//   executed inside `create_and_init()` (and replayed inside `reset()`).

#include <cstddef>
#include <cstdint>

#ifndef LBMCRN_COMPONENT_VERSION
#define LBMCRN_COMPONENT_VERSION "0.1.0"
#endif

namespace lbmcrn {

constexpr uint32_t kSampleRate = 16000;
constexpr size_t kHopSamples = 256;
constexpr size_t kAnalysisWindowSamples = 512;
constexpr size_t kModelParams = 29220;
constexpr size_t kInt16PackageBytes = 133680;
// The frozen graph exposes a 129-band complex mask. Diagnostic mask copies
// use a canonical [2][129] layout: all real parts, then all imaginary parts.
constexpr size_t kMaskBands = 129;
constexpr size_t kMaskInt16Values = 2 * kMaskBands;

// Identity of the frozen INT16 package used by the ESP-IDF target backend.
// The host contract/reference backend deliberately reports a different
// string because it does not execute this package.
constexpr const char* kFrozenModelIdentity = "lbmcrn-v1.0-int16-all_psram-arith_prelu";
constexpr const char* kHostReferenceIdentity = "lbmcrn-host-contract-reference";

enum class Status : int32_t {
  kOk = 0,
  kInvalidArg = -1,
  kOutOfMemory = -2,
  kNotInitialized = -3,
  kModelLoadFailed = -4,
  kInvalidState = -5,
  kUnsupported = -6,
};

enum class ModelSource : int32_t {
  kFlashPartition = 0,  // read the package from a data partition by label
  kMemoryBuffer = 1,    // read the package from a caller-owned read-only buffer
};

enum class RuntimeMode : int32_t {
  kSingleCore = 0,
  kMultiCore = 1,
};

// Caller-supplied allocator.
//
// `alloc(bytes, prefer_psram, ctx)` must return a pointer aligned to at least
// 16 bytes, or nullptr on failure. `prefer_psram` is a placement hint: true
// means "prefer external PSRAM", false means "prefer internal SRAM"; a
// backend may fall back when the preferred region is unavailable. When both
// function pointers are null the component uses its platform default
// allocator. Supplying exactly one of the two pointers is `kInvalidArg`.
struct Allocator {
  void* (*alloc)(size_t bytes, bool prefer_psram, void* ctx) = nullptr;
  void (*free)(void* ptr, void* ctx) = nullptr;
  void* ctx = nullptr;
};

struct Config {
  // Model source. The default loads the frozen package from the "models"
  // flash partition by label, matching the XIAO example partition layout.
  ModelSource model_source = ModelSource::kFlashPartition;
  const char* partition_label = "models";
  // Used when model_source == kMemoryBuffer. The buffer must stay valid for
  // the lifetime of the instance, should be 16-byte aligned, and must contain
  // at least kInt16PackageBytes bytes. The component does not copy or verify
  // the flatbuffer; the caller owns its lifetime and identity.
  const void* model_buffer = nullptr;
  size_t model_buffer_bytes = 0;

  // Passed to the ESP-DL model builder. 0 keeps the ESP-DL default (all
  // tensor memory may be placed in PSRAM).
  size_t arena_bytes = 0;
  // Copy model parameters out of flash into RAM (ESP-DL `param_copy`).
  bool param_copy = true;
  RuntimeMode runtime_mode = RuntimeMode::kSingleCore;
  // Complex-mask Observation Adding weight in [0.0f, 1.0f].
  // 0.0f applies the pure enhancement mask (zero extra ops); 1.0f passes the
  // observed input spectrum through unmodified with matched 1-hop OLA alignment.
  float observation_adding = 0.0f;
  Allocator allocator{};
};

// Resource contract. Values are backend-specific; read `backend` and `notes`
// before quoting any number.
struct ResourceRequirements {
  const char* backend;              // "esp-idf-espdl-int16" or host reference
  size_t state_bytes;               // per-instance DSP/OLA/ERB state
  size_t psram_workspace_bytes;     // model workspace / parameter copy (target)
  size_t internal_sram_bytes;       // internal-SRAM increment (target)
  size_t model_package_bytes;       // frozen INT16 package size, 0 on host
  const char* notes;                // measurement scope and caveats
};

// Opaque per-stream state. Definition is private to the platform backend.
struct Instance;

// Component semantic version (not the model identity).
const char* component_version() noexcept;

// Model identity. The ESP-IDF target backend returns
// `kFrozenModelIdentity`; the host contract/reference backend returns
// `kHostReferenceIdentity`.
const char* model_identity() noexcept;

// Static resource contract for this backend. Does not allocate.
ResourceRequirements query_resources() noexcept;

// Create and initialise an instance. On failure `*out_inst` is left
// unchanged and every partial allocation is released. On success the
// instance starts in the reset state (no frames, not flushed).
Status create_and_init(Instance** out_inst, const Config& config) noexcept;

// Clear all DSP history, the OLA accumulators, the alignment/flush state
// machine and all model recurrent states.
Status reset(Instance* inst) noexcept;

// Process exactly one 256-sample PCM16 hop.
//
// * First call after create/reset: startup hop. `*out_samples` is set to 0.
//   If `out_pcm16` is non-null the first 256 samples are written as silence;
//   callers may pass nullptr when they do not need a buffer.
// * Later calls: `*out_samples` is set to 256 and `out_pcm16` is required.
// * No dynamic allocation. The causal burn-in frame is executed by
//   `create_and_init()` and replayed by `reset()`, so the first and every
//   later call runs exactly one model inference.
// * Returns `kInvalidState` after `flush()` until `reset()`.
Status process_256(Instance* inst, const int16_t* in_pcm16, int16_t* out_pcm16,
                   size_t* out_samples) noexcept;

// Drain the final 256-sample OLA tail using squared-window normalisation.
// Idempotent: a second call (or a call before any input hop) reports
// `*out_samples == 0` and `kOk`. After a successful flush `process_256()`
// returns `kInvalidState` until `reset()`.
Status flush(Instance* inst, int16_t* out_pcm16, size_t* out_samples) noexcept;

// Release an instance. Safe with nullptr and with partially initialised
// instances.
void destroy(Instance* inst) noexcept;

// Diagnostic only: copy the last model mask integer codes and their exponent.
//
// The target backend returns the frozen graph's INT16 mask in canonical
// [2][kMaskBands] order (real parts, then imaginary parts), independent of the
// tensor's NCHW/NHWC layout. `capacity` must be at least
// `kMaskInt16Values`; `*out_count` receives the number of int16 codes written.
// This function performs no allocation and is not part of the audio path.
// The host contract/reference backend returns `kUnsupported` because it does
// not execute the model. Call after `process_256()` or `flush()` to read the
// most recent inference's mask.
Status copy_last_mask(const Instance* inst, int16_t* out_codes, size_t capacity,
                      size_t* out_count, int32_t* out_exponent) noexcept;

// Update the complex-mask Observation Adding weight in [0.0f, 1.0f].
// No dynamic allocation. Returns `kNotInitialized` if `inst` is null or not
// initialised, `kInvalidArg` if `observation_adding` is non-finite or outside
// [0, 1].
Status set_observation_adding(Instance* inst, float observation_adding) noexcept;

// Read-only queries; null-safe (return 0/false, or 0.0f for get_observation_adding).
// `frames_processed` counts input hops accepted since create/reset.
float get_observation_adding(const Instance* inst) noexcept;
uint32_t frames_processed(const Instance* inst) noexcept;
bool is_flushed(const Instance* inst) noexcept;
// True once the one-hop startup has been consumed, i.e. later
// `process_256()` calls emit audio.
bool startup_complete(const Instance* inst) noexcept;

}  // namespace lbmcrn