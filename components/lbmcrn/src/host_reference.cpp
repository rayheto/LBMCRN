// Host contract/reference backend for components/lbmcrn.
//
// This translation unit is compiled only outside ESP-IDF. It does NOT load or
// execute the INT16 model; it exists to validate the public C++17 API
// contract, the 1-hop startup / flush / reset state machine, allocator
// behaviour, multi-instance isolation, and the real-time zero-allocation
// guarantee on a normal host compiler.
//
// The reference transform is a one-hop-delayed unity-gain passthrough built
// on an explicit squared-window OLA accumulator. It deliberately produces no
// speech enhancement and reports a host-only model identity.

#include "lbmcrn_component.h"

#include "lbmcrn_pcm16.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>

namespace lbmcrn {

// Secondary allocation used to exercise multi-block creation and rollback.
struct HostWorkspace {
  float prev[kHopSamples];
  float ola_y[kAnalysisWindowSamples];
  float ola_w[kAnalysisWindowSamples];
};

namespace {

void* default_alloc(size_t bytes, bool prefer_psram, void* ctx) noexcept {
  (void)prefer_psram;
  (void)ctx;
  size_t rounded = (bytes + 15u) & ~static_cast<size_t>(15u);
  if (rounded < 16u) {
    rounded = 16u;
  }
  return std::aligned_alloc(16u, rounded);
}

void default_free(void* ptr, void* ctx) noexcept {
  (void)ctx;
  std::free(ptr);
}

bool is_aligned(const void* ptr) noexcept {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

bool resolve_allocator(const Allocator& requested, Allocator* resolved) noexcept {
  if (requested.alloc == nullptr && requested.free == nullptr) {
    resolved->alloc = default_alloc;
    resolved->free = default_free;
    resolved->ctx = nullptr;
    return true;
  }
  if (requested.alloc == nullptr || requested.free == nullptr) {
    return false;
  }
  *resolved = requested;
  return true;
}

Status validate_config(const Config& config) noexcept {
  if (config.model_source == ModelSource::kFlashPartition) {
    if (config.partition_label == nullptr || config.partition_label[0] == '\0') {
      return Status::kInvalidArg;
    }
  } else if (config.model_source == ModelSource::kMemoryBuffer) {
    if (config.model_buffer == nullptr ||
        config.model_buffer_bytes < kInt16PackageBytes) {
      return Status::kInvalidArg;
    }
  } else {
    return Status::kInvalidArg;
  }
  if (config.runtime_mode != RuntimeMode::kSingleCore &&
      config.runtime_mode != RuntimeMode::kMultiCore) {
    return Status::kInvalidArg;
  }
  if (config.arena_bytes > static_cast<size_t>(INT_MAX)) {
    return Status::kInvalidArg;
  }
  if (!std::isfinite(config.observation_adding) || config.observation_adding < 0.0f ||
      config.observation_adding > 1.0f) {
    return Status::kInvalidArg;
  }
  return Status::kOk;
}

}  // namespace

struct Instance {
  Allocator allocator;
  void* self_mem = nullptr;
  HostWorkspace* workspace = nullptr;
  float observation_adding = 0.0f;
  uint32_t frames = 0;
  bool initialized = false;
  bool flushed = false;
  bool primed = false;
};

const char* component_version() noexcept { return LBMCRN_COMPONENT_VERSION; }

const char* model_identity() noexcept { return kHostReferenceIdentity; }

ResourceRequirements query_resources() noexcept {
  ResourceRequirements out{};
  out.backend = "host-contract-reference";
  out.state_bytes = sizeof(Instance) + sizeof(HostWorkspace);
  out.psram_workspace_bytes = 0;
  out.internal_sram_bytes = 0;
  out.model_package_bytes = 0;
  out.notes =
      "Host contract/reference backend: no INT16 model is loaded or executed. "
      "It validates the API, 1-hop alignment, flush/reset state machine, "
      "allocator rollback and zero-allocation guarantees only.";
  return out;
}

Status create_and_init(Instance** out_inst, const Config& config) noexcept {
  if (out_inst == nullptr) {
    return Status::kInvalidArg;
  }
  const Status config_status = validate_config(config);
  if (config_status != Status::kOk) {
    return config_status;
  }
  Allocator allocator{};
  if (!resolve_allocator(config.allocator, &allocator)) {
    return Status::kInvalidArg;
  }

  void* self_mem = allocator.alloc(sizeof(Instance), true, allocator.ctx);
  if (self_mem == nullptr) {
    return Status::kOutOfMemory;
  }
  if (!is_aligned(self_mem)) {
    allocator.free(self_mem, allocator.ctx);
    return Status::kInvalidArg;
  }
  Instance* inst = new (self_mem) Instance();
  inst->allocator = allocator;
  inst->self_mem = self_mem;

  void* workspace_mem = allocator.alloc(sizeof(HostWorkspace), true, allocator.ctx);
  if (workspace_mem == nullptr) {
    allocator.free(self_mem, allocator.ctx);
    return Status::kOutOfMemory;
  }
  if (!is_aligned(workspace_mem)) {
    allocator.free(workspace_mem, allocator.ctx);
    allocator.free(self_mem, allocator.ctx);
    return Status::kInvalidArg;
  }
  auto* workspace = static_cast<HostWorkspace*>(workspace_mem);
  std::memset(workspace, 0, sizeof(HostWorkspace));

  inst->workspace = workspace;
  inst->observation_adding = config.observation_adding;
  inst->frames = 0;
  inst->flushed = false;
  inst->primed = false;
  inst->initialized = true;
  *out_inst = inst;
  return Status::kOk;
}

Status reset(Instance* inst) noexcept {
  if (inst == nullptr || !inst->initialized) {
    return Status::kNotInitialized;
  }
  std::memset(inst->workspace, 0, sizeof(HostWorkspace));
  inst->frames = 0;
  inst->flushed = false;
  inst->primed = false;
  return Status::kOk;
}

Status process_256(Instance* inst, const int16_t* in_pcm16, int16_t* out_pcm16,
                   size_t* out_samples) noexcept {
  if (inst == nullptr || !inst->initialized) {
    return Status::kNotInitialized;
  }
  if (in_pcm16 == nullptr || out_samples == nullptr) {
    return Status::kInvalidArg;
  }
  if (inst->flushed) {
    return Status::kInvalidState;
  }
  const bool emit = inst->primed;
  if (emit && out_pcm16 == nullptr) {
    return Status::kInvalidArg;
  }

  HostWorkspace* workspace = inst->workspace;
  float x[kHopSamples];
  for (size_t i = 0; i < kHopSamples; ++i) {
    x[i] = static_cast<float>(in_pcm16[i]) / 32768.0f;
  }

  // Synthesis contribution of the rectangular [prev, current] frame. The
  // second half of the previous frame overlaps the first half of this frame,
  // which is what produces the one-hop output alignment.
  for (size_t i = 0; i < kHopSamples; ++i) {
    workspace->ola_y[i] += workspace->prev[i];
    workspace->ola_w[i] += 1.0f;
    workspace->ola_y[kHopSamples + i] += x[i];
    workspace->ola_w[kHopSamples + i] += 1.0f;
  }

  if (emit) {
    for (size_t i = 0; i < kHopSamples; ++i) {
      const float denom = std::max(workspace->ola_w[i], 1e-8f);
      out_pcm16[i] = detail::to_pcm16(static_cast<double>(workspace->ola_y[i] / denom));
    }
  }

  for (size_t i = 0; i < kHopSamples; ++i) {
    workspace->ola_y[i] = workspace->ola_y[kHopSamples + i];
    workspace->ola_y[kHopSamples + i] = 0.0f;
    workspace->ola_w[i] = workspace->ola_w[kHopSamples + i];
    workspace->ola_w[kHopSamples + i] = 0.0f;
  }
  std::memcpy(workspace->prev, x, sizeof(x));

  inst->frames += 1u;
  inst->primed = true;
  if (emit) {
    *out_samples = kHopSamples;
  } else {
    *out_samples = 0;
    if (out_pcm16 != nullptr) {
      std::memset(out_pcm16, 0, kHopSamples * sizeof(int16_t));
    }
  }
  return Status::kOk;
}

Status flush(Instance* inst, int16_t* out_pcm16, size_t* out_samples) noexcept {
  if (inst == nullptr || !inst->initialized) {
    return Status::kNotInitialized;
  }
  if (out_samples == nullptr) {
    return Status::kInvalidArg;
  }
  *out_samples = 0;
  if (inst->flushed) {
    return Status::kOk;
  }
  if (!inst->primed) {
    inst->flushed = true;
    return Status::kOk;
  }
  if (out_pcm16 == nullptr) {
    return Status::kInvalidArg;
  }

  HostWorkspace* workspace = inst->workspace;
  for (size_t i = 0; i < kHopSamples; ++i) {
    const float denom = std::max(workspace->ola_w[i], 1e-8f);
    out_pcm16[i] = detail::to_pcm16(static_cast<double>(workspace->ola_y[i] / denom));
  }
  std::memset(workspace->ola_y, 0, sizeof(workspace->ola_y));
  std::memset(workspace->ola_w, 0, sizeof(workspace->ola_w));
  inst->flushed = true;
  *out_samples = kHopSamples;
  return Status::kOk;
}

void destroy(Instance* inst) noexcept {
  if (inst == nullptr) {
    return;
  }
  const Allocator allocator = inst->allocator;
  void* workspace = inst->workspace;
  void* self_mem = inst->self_mem;
  inst->initialized = false;
  if (workspace != nullptr) {
    allocator.free(workspace, allocator.ctx);
  }
  allocator.free(self_mem, allocator.ctx);
}

Status copy_last_mask(const Instance* inst, int16_t* out_codes, size_t capacity,
                      size_t* out_count, int32_t* out_exponent) noexcept {
  if (inst == nullptr || !inst->initialized) {
    return Status::kNotInitialized;
  }
  if (out_codes == nullptr || out_count == nullptr || out_exponent == nullptr) {
    return Status::kInvalidArg;
  }
  (void)capacity;
  *out_count = 0;
  *out_exponent = 0;
  return Status::kUnsupported;
}

Status set_observation_adding(Instance* inst, float observation_adding) noexcept {
  if (inst == nullptr || !inst->initialized) {
    return Status::kNotInitialized;
  }
  if (!std::isfinite(observation_adding) || observation_adding < 0.0f ||
      observation_adding > 1.0f) {
    return Status::kInvalidArg;
  }
  inst->observation_adding = observation_adding;
  return Status::kOk;
}

float get_observation_adding(const Instance* inst) noexcept {
  return inst == nullptr ? 0.0f : inst->observation_adding;
}

uint32_t frames_processed(const Instance* inst) noexcept {
  return inst == nullptr ? 0u : inst->frames;
}

bool is_flushed(const Instance* inst) noexcept {
  return inst == nullptr ? false : inst->flushed;
}

bool startup_complete(const Instance* inst) noexcept {
  return inst == nullptr ? false : inst->primed;
}

}  // namespace lbmcrn