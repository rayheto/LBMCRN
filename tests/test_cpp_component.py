"""Host C++17 contract tests for components/lbmcrn (executed automatically in CI).

Verifies:
1. Component layout, `if(IDF_TARGET)` backend split, C++17 pinning and board-IO
   decoupling (no I2S/GPIO/TinyUSB/UAC/FreeRTOS-task/ESP-LOG includes).
2. Strict `-std=c++17 -O2 -Wall -Wextra -Werror` compilation with global
   `operator new/new[]/nothrow` overrides and GNU linker
   `--wrap=malloc/calloc/realloc/aligned_alloc`, proving ZERO real-time dynamic
   allocation across 500 interleaved frames, flush(), reset() and queries.
3. Contract state machine: one-hop startup delay, flush tail length
   conservation and idempotency, post-flush kInvalidState, reset replay
   determinism, multi-instance isolation.
4. `clip(rint(float64(y) * 32768), -32768, 32767)` ties-to-even rounding and
   saturation boundaries.
5. Negative error codes, allocator alignment validation, OOM rollback at every
   allocation index, and honest host model identity.
6. Clean execution under AddressSanitizer + UndefinedBehaviorSanitizer.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMP_DIR = ROOT / "components" / "lbmcrn"
INC_DIR = COMP_DIR / "include"
SRC_DIR = COMP_DIR / "src"
SRC_FILE = SRC_DIR / "host_reference.cpp"
HDR_FILE = INC_DIR / "lbmcrn_component.h"
CMAKE_FILE = COMP_DIR / "CMakeLists.txt"
MANIFEST_FILE = COMP_DIR / "idf_component.yml"
KCONFIG_FILE = COMP_DIR / "Kconfig"

FORBIDDEN_INCLUDES = (
    "driver/i2s",
    "driver/gpio",
    "tinyusb",
    "usb_device_uac",
    "freertos/task.h",
    "esp_log.h",
)

CPP_HARNESS_SRC = r"""#include "lbmcrn_component.h"
#include "lbmcrn_pcm16.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

static volatile bool g_in_rt_zone = false;

#if defined(LBMCRN_WRAP_ALLOC)
extern "C" {
void* __real_malloc(size_t size);
void* __real_calloc(size_t nmemb, size_t size);
void* __real_realloc(void* ptr, size_t size);
void* __real_aligned_alloc(size_t alignment, size_t size);

void* __wrap_malloc(size_t size) {
  if (g_in_rt_zone) {
    std::fprintf(stderr, "REALTIME_ALLOC_VIOLATION: malloc(%zu)\n", size);
    std::_Exit(42);
  }
  return __real_malloc(size);
}
void* __wrap_calloc(size_t nmemb, size_t size) {
  if (g_in_rt_zone) {
    std::fprintf(stderr, "REALTIME_ALLOC_VIOLATION: calloc\n");
    std::_Exit(42);
  }
  return __real_calloc(nmemb, size);
}
void* __wrap_realloc(void* ptr, size_t size) {
  if (g_in_rt_zone) {
    std::fprintf(stderr, "REALTIME_ALLOC_VIOLATION: realloc\n");
    std::_Exit(42);
  }
  return __real_realloc(ptr, size);
}
void* __wrap_aligned_alloc(size_t alignment, size_t size) {
  if (g_in_rt_zone) {
    std::fprintf(stderr, "REALTIME_ALLOC_VIOLATION: aligned_alloc\n");
    std::_Exit(42);
  }
  return __real_aligned_alloc(alignment, size);
}
}  // extern "C"

__attribute__((noinline)) void* operator new(size_t size) {
  if (g_in_rt_zone) std::_Exit(43);
  void* p = __real_malloc(size ? size : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
__attribute__((noinline)) void* operator new[](size_t size) {
  if (g_in_rt_zone) std::_Exit(43);
  void* p = __real_malloc(size ? size : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
__attribute__((noinline)) void* operator new(size_t size, const std::nothrow_t&) noexcept {
  if (g_in_rt_zone) std::_Exit(43);
  return __real_malloc(size ? size : 1);
}
__attribute__((noinline)) void* operator new[](size_t size, const std::nothrow_t&) noexcept {
  if (g_in_rt_zone) std::_Exit(43);
  return __real_malloc(size ? size : 1);
}
__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete[](void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, size_t) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete[](void* p, size_t) noexcept { std::free(p); }
#endif

struct Ctx {
  int allocs = 0;
  int frees = 0;
  int attempts = 0;
  int fail_at = -1;
  bool freeze = false;
  bool offset = false;
};

static void* host_alloc(size_t bytes, bool /*prefer_psram*/, void* raw) {
  auto* c = static_cast<Ctx*>(raw);
  if (c->freeze) {
    std::fprintf(stderr, "REALTIME_ALLOC_VIOLATION: custom allocator\n");
    std::_Exit(44);
  }
  const int index = c->attempts++;
  if (c->fail_at >= 0 && index == c->fail_at) {
    return nullptr;
  }
  c->allocs++;
#if defined(LBMCRN_WRAP_ALLOC)
  void* p = __real_malloc(bytes);
#else
  void* p = std::malloc(bytes);
#endif
  if (p == nullptr) {
    return nullptr;
  }
  return c->offset ? static_cast<void*>(static_cast<char*>(p) + 1) : p;
}

static void host_free(void* ptr, void* raw) {
  auto* c = static_cast<Ctx*>(raw);
  c->frees++;
  if (ptr == nullptr) {
    return;
  }
  if (c->offset) {
    ptr = static_cast<void*>(static_cast<char*>(ptr) - 1);
  }
  std::free(ptr);
}

static void fill_hop(int16_t* hop, int seed) {
  for (size_t i = 0; i < lbmcrn::kHopSamples; ++i) {
    hop[i] = static_cast<int16_t>(((static_cast<int>(i) + seed * 17) % 61) * 500 - 15000);
  }
}

static void fill_different_hop(int16_t* hop, int seed) {
  for (size_t i = 0; i < lbmcrn::kHopSamples; ++i) {
    hop[i] = static_cast<int16_t>(-1200 - seed);
    (void)i;
  }
}

int main() {
  using namespace lbmcrn;

  // 1. Honest metadata: the host backend must not impersonate the INT16 model.
  assert(std::strcmp(model_identity(), kHostReferenceIdentity) == 0);
  assert(std::strcmp(model_identity(), kFrozenModelIdentity) != 0);
  assert(component_version() != nullptr && component_version()[0] != '\0');
  const ResourceRequirements req = query_resources();
  assert(req.backend != nullptr && std::strstr(req.backend, "host") != nullptr);
  assert(req.notes != nullptr && std::strstr(req.notes, "Host") != nullptr);
  assert(req.state_bytes > 0);
  assert(req.psram_workspace_bytes == 0);
  assert(req.internal_sram_bytes == 0);
  assert(req.model_package_bytes == 0);

  // 2. PCM16 clip(rint(float64(y) * 32768)): ties-to-even + saturation.
  const double lsb = 1.0 / 32768.0;
  assert(detail::to_pcm16(0.5 * lsb) == 0);
  assert(detail::to_pcm16(1.5 * lsb) == 2);
  assert(detail::to_pcm16(2.5 * lsb) == 2);
  assert(detail::to_pcm16(3.5 * lsb) == 4);
  assert(detail::to_pcm16(-0.5 * lsb) == 0);
  assert(detail::to_pcm16(-1.5 * lsb) == -2);
  assert(detail::to_pcm16(-2.5 * lsb) == -2);
  assert(detail::to_pcm16(1.0) == 32767);
  assert(detail::to_pcm16(-1.0) == -32768);
  assert(detail::to_pcm16(2.0) == 32767);
  assert(detail::to_pcm16(-2.0) == -32768);
  assert(detail::to_pcm16(32767.0 * lsb) == 32767);
  assert(detail::to_pcm16(-32768.0 * lsb) == -32768);
  const double nan_value = std::numeric_limits<double>::quiet_NaN();
  const double inf_value = std::numeric_limits<double>::infinity();
  assert(detail::to_pcm16(nan_value) == 0);
  assert(detail::to_pcm16(inf_value) == 32767);
  assert(detail::to_pcm16(-inf_value) == -32768);

  // 3. Negative API and configuration validation.
  Ctx ctx;
  Allocator good_allocator{host_alloc, host_free, &ctx};
  Config config{};
  config.allocator = good_allocator;

  Instance* untouched = reinterpret_cast<Instance*>(static_cast<uintptr_t>(1));
  assert(create_and_init(nullptr, config) == Status::kInvalidArg);

  Config half_allocator = config;
  half_allocator.allocator.alloc = nullptr;
  assert(create_and_init(&untouched, half_allocator) == Status::kInvalidArg);
  assert(untouched == reinterpret_cast<Instance*>(static_cast<uintptr_t>(1)));

  Config no_label = config;
  no_label.partition_label = nullptr;
  assert(create_and_init(&untouched, no_label) == Status::kInvalidArg);
  assert(untouched == reinterpret_cast<Instance*>(static_cast<uintptr_t>(1)));

  Config no_buffer = config;
  no_buffer.model_source = ModelSource::kMemoryBuffer;
  assert(create_and_init(&untouched, no_buffer) == Status::kInvalidArg);
  assert(untouched == reinterpret_cast<Instance*>(static_cast<uintptr_t>(1)));

  Config bad_mode = config;
  bad_mode.runtime_mode = static_cast<RuntimeMode>(99);
  assert(create_and_init(&untouched, bad_mode) == Status::kInvalidArg);
  assert(untouched == reinterpret_cast<Instance*>(static_cast<uintptr_t>(1)));

  Config big_arena = config;
  big_arena.arena_bytes =
      static_cast<size_t>(std::numeric_limits<int>::max()) + 1u;
  assert(create_and_init(&untouched, big_arena) == Status::kInvalidArg);
  assert(untouched == reinterpret_cast<Instance*>(static_cast<uintptr_t>(1)));

  int16_t short_buffer[1] = {0};
  Config short_model = config;
  short_model.model_source = ModelSource::kMemoryBuffer;
  short_model.model_buffer = short_buffer;
  short_model.model_buffer_bytes = sizeof(short_buffer);
  assert(create_and_init(&untouched, short_model) == Status::kInvalidArg);
  assert(untouched == reinterpret_cast<Instance*>(static_cast<uintptr_t>(1)));

  // Config::observation_adding validation (out-of-range, NaN, +/-Inf).
  const float bad_oa_values[] = {
      -0.01f,
      1.01f,
      std::numeric_limits<float>::quiet_NaN(),
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
  };
  for (float bad : bad_oa_values) {
    Config bad_oa = config;
    bad_oa.observation_adding = bad;
    assert(create_and_init(&untouched, bad_oa) == Status::kInvalidArg);
    assert(untouched == reinterpret_cast<Instance*>(static_cast<uintptr_t>(1)));
  }

  // OOM rollback at every allocation index.
  for (int fail_at = 0; fail_at < 2; ++fail_at) {
    Ctx oom_ctx;
    oom_ctx.fail_at = fail_at;
    Allocator allocator{host_alloc, host_free, &oom_ctx};
    Config oom_config = config;
    oom_config.allocator = allocator;
    Instance* out = reinterpret_cast<Instance*>(static_cast<uintptr_t>(1));
    assert(create_and_init(&out, oom_config) == Status::kOutOfMemory);
    assert(out == reinterpret_cast<Instance*>(static_cast<uintptr_t>(1)));
    assert(oom_ctx.allocs == oom_ctx.frees);
  }

  // Misaligned allocator pointer is rejected and released.
  {
    Ctx misaligned_ctx;
    misaligned_ctx.offset = true;
    Allocator allocator{host_alloc, host_free, &misaligned_ctx};
    Config misaligned_config = config;
    misaligned_config.allocator = allocator;
    Instance* out = reinterpret_cast<Instance*>(static_cast<uintptr_t>(1));
    assert(create_and_init(&out, misaligned_config) == Status::kInvalidArg);
    assert(out == reinterpret_cast<Instance*>(static_cast<uintptr_t>(1)));
    assert(misaligned_ctx.allocs == 1 && misaligned_ctx.frees == 1);
  }

  int16_t in[kHopSamples];
  int16_t out[kHopSamples];
  size_t count = 123;
  assert(reset(nullptr) == Status::kNotInitialized);
  assert(process_256(nullptr, in, out, &count) == Status::kNotInitialized);
  assert(flush(nullptr, out, &count) == Status::kNotInitialized);
  assert(frames_processed(nullptr) == 0);
  assert(!is_flushed(nullptr));
  assert(!startup_complete(nullptr));
  assert(get_observation_adding(nullptr) == 0.0f);
  assert(set_observation_adding(nullptr, 0.5f) == Status::kNotInitialized);
  destroy(nullptr);

  // Default allocator path (empty Allocator{}).
  {
    Instance* default_inst = nullptr;
    Config default_config{};
    assert(create_and_init(&default_inst, default_config) == Status::kOk);
    assert(default_inst != nullptr);
    destroy(default_inst);
  }

  // 4. State machine: flush before input, reset, one-hop startup.
  Ctx main_ctx;
  Allocator main_allocator{host_alloc, host_free, &main_ctx};
  Config main_config = config;
  main_config.allocator = main_allocator;
  Instance* inst = nullptr;
  assert(create_and_init(&inst, main_config) == Status::kOk);
  assert(inst != nullptr);
  assert(frames_processed(inst) == 0);
  assert(!is_flushed(inst));
  assert(!startup_complete(inst));
  assert(get_observation_adding(inst) == 0.0f);
  for (float bad : bad_oa_values) {
    assert(set_observation_adding(inst, bad) == Status::kInvalidArg);
    assert(get_observation_adding(inst) == 0.0f);
  }
  assert(set_observation_adding(inst, 1.0f) == Status::kOk);
  assert(get_observation_adding(inst) == 1.0f);
  assert(set_observation_adding(inst, 0.5f) == Status::kOk);
  assert(get_observation_adding(inst) == 0.5f);
  assert(reset(inst) == Status::kOk);
  assert(get_observation_adding(inst) == 0.5f);
  assert(set_observation_adding(inst, 0.0f) == Status::kOk);
  assert(get_observation_adding(inst) == 0.0f);

  int16_t mask_codes[kMaskInt16Values] = {0};
  size_t mask_count = 123;
  int32_t mask_exponent = 123;
  assert(copy_last_mask(nullptr, mask_codes, kMaskInt16Values, &mask_count,
                        &mask_exponent) == Status::kNotInitialized);
  assert(copy_last_mask(inst, nullptr, kMaskInt16Values, &mask_count,
                        &mask_exponent) == Status::kInvalidArg);
  assert(copy_last_mask(inst, mask_codes, kMaskInt16Values, &mask_count,
                        &mask_exponent) == Status::kUnsupported);
  assert(mask_count == 0 && mask_exponent == 0);

  assert(process_256(inst, nullptr, out, &count) == Status::kInvalidArg);
  assert(process_256(inst, in, out, nullptr) == Status::kInvalidArg);
  assert(flush(inst, out, nullptr) == Status::kInvalidArg);

  count = 123;
  assert(flush(inst, out, &count) == Status::kOk);
  assert(count == 0);
  assert(is_flushed(inst));
  assert(process_256(inst, in, out, &count) == Status::kInvalidState);
  assert(reset(inst) == Status::kOk);
  assert(!is_flushed(inst));
  assert(frames_processed(inst) == 0);

  fill_hop(in, 1);
  std::memset(out, 0x5a, sizeof(out));
  count = 123;
  assert(process_256(inst, in, out, &count) == Status::kOk);
  assert(count == 0);
  for (size_t i = 0; i < kHopSamples; ++i) {
    assert(out[i] == 0);
  }
  assert(frames_processed(inst) == 1);
  assert(startup_complete(inst));
  assert(!is_flushed(inst));

  fill_hop(in, 2);
  assert(process_256(inst, in, out, &count) == Status::kOk);
  assert(count == kHopSamples);
  // Unity-gain reference: hop 2 output equals hop 1 input.
  fill_hop(in, 1);
  for (size_t i = 0; i < kHopSamples; ++i) {
    assert(out[i] == in[i]);
  }
  assert(frames_processed(inst) == 2);

  // Emitting calls require an output buffer, and a rejected call must not
  // advance the stream.
  assert(process_256(inst, in, nullptr, &count) == Status::kInvalidArg);
  assert(frames_processed(inst) == 2);

  // 5. 500-frame real-time zero-allocation interleaved run + flush/reset.
  Ctx rt_ctx_a;
  Ctx rt_ctx_b;
  Allocator rt_alloc_a{host_alloc, host_free, &rt_ctx_a};
  Allocator rt_alloc_b{host_alloc, host_free, &rt_ctx_b};
  Config rt_config_a = config;
  rt_config_a.allocator = rt_alloc_a;
  Config rt_config_b = config;
  rt_config_b.allocator = rt_alloc_b;
  Instance* rt_a = nullptr;
  Instance* rt_b = nullptr;
  assert(create_and_init(&rt_a, rt_config_a) == Status::kOk);
  assert(create_and_init(&rt_b, rt_config_b) == Status::kOk);
  assert(rt_ctx_a.allocs == 2 && rt_ctx_b.allocs == 2);

  int16_t hop_a[kHopSamples];
  int16_t hop_b[kHopSamples];
  int16_t out_a[kHopSamples];
  int16_t out_b[kHopSamples];
  size_t emitted_a = 0;
  size_t emitted_b = 0;

  rt_ctx_a.freeze = true;
  rt_ctx_b.freeze = true;
  g_in_rt_zone = true;
  assert(set_observation_adding(rt_a, 0.5f) == Status::kOk);
  assert(get_observation_adding(rt_a) == 0.5f);
  assert(set_observation_adding(rt_a, 0.0f) == Status::kOk);
  assert(get_observation_adding(rt_a) == 0.0f);
  for (int frame = 0; frame < 500; ++frame) {
    fill_hop(hop_a, frame);
    fill_different_hop(hop_b, frame);
    assert(process_256(rt_a, hop_a, out_a, &count) == Status::kOk);
    emitted_a += count;
    assert(process_256(rt_b, hop_b, out_b, &count) == Status::kOk);
    emitted_b += count;
  }
  assert(frames_processed(rt_a) == 500);
  assert(frames_processed(rt_b) == 500);
  assert(emitted_a == 499u * kHopSamples);
  assert(emitted_b == 499u * kHopSamples);
  // A and B diverge because their inputs diverge.
  int differs = 0;
  for (size_t i = 0; i < kHopSamples; ++i) {
    if (out_a[i] != out_b[i]) {
      differs = 1;
    }
  }
  assert(differs == 1);

  assert(flush(rt_a, out_a, &count) == Status::kOk);
  assert(count == kHopSamples);
  emitted_a += count;
  assert(flush(rt_a, out_a, &count) == Status::kOk);
  assert(count == 0);
  assert(is_flushed(rt_a));
  assert(process_256(rt_a, hop_a, out_a, &count) == Status::kInvalidState);
  assert(reset(rt_a) == Status::kOk);
  assert(!is_flushed(rt_a));

  assert(flush(rt_b, out_b, &count) == Status::kOk);
  assert(count == kHopSamples);
  emitted_b += count;
  // 500 input hops produce exactly 500 output hops (1 startup + 499 + tail).
  assert(emitted_a == 500u * kHopSamples);
  assert(emitted_b == 500u * kHopSamples);
  g_in_rt_zone = false;
  rt_ctx_a.freeze = false;
  rt_ctx_b.freeze = false;

  // 6. reset() replay determinism.
  constexpr int kReplayHops = 16;
  static int16_t replay_first[kReplayHops][kHopSamples];
  static int16_t replay_tail[kHopSamples];
  int16_t replay_out[kHopSamples];
  assert(reset(rt_a) == Status::kOk);
  for (int frame = 0; frame < kReplayHops; ++frame) {
    fill_hop(hop_a, 1000 + frame);
    assert(process_256(rt_a, hop_a, replay_out, &count) == Status::kOk);
    if (frame > 0) {
      std::memcpy(replay_first[frame - 1], replay_out, sizeof(replay_out));
    }
  }
  assert(flush(rt_a, replay_tail, &count) == Status::kOk);
  assert(count == kHopSamples);
  assert(reset(rt_a) == Status::kOk);
  for (int frame = 0; frame < kReplayHops; ++frame) {
    fill_hop(hop_a, 1000 + frame);
    assert(process_256(rt_a, hop_a, replay_out, &count) == Status::kOk);
    if (frame > 0) {
      assert(std::memcmp(replay_out, replay_first[frame - 1], sizeof(replay_out)) == 0);
    }
  }
  assert(flush(rt_a, replay_out, &count) == Status::kOk);
  assert(count == kHopSamples);
  assert(std::memcmp(replay_out, replay_tail, sizeof(replay_out)) == 0);

  destroy(rt_a);
  destroy(rt_b);
  destroy(inst);

  assert(rt_ctx_a.allocs == rt_ctx_a.frees);
  assert(rt_ctx_b.allocs == rt_ctx_b.frees);
  assert(main_ctx.allocs == main_ctx.frees);

  std::printf("CPP_CI_TEST_OK\n");
  return 0;
}
"""


class TestCppComponentContract(unittest.TestCase):
    def test_component_layout_and_board_decoupling(self) -> None:
        cmake = CMAKE_FILE.read_text(encoding="utf-8")
        self.assertIn("idf_component_register", cmake)
        self.assertIn("if(IDF_TARGET)", cmake)
        self.assertIn("src/espdl_backend.cpp", cmake)
        self.assertIn("src/host_reference.cpp", cmake)
        self.assertIn("PRIV_REQUIRES esp-dl kissfft", cmake)
        self.assertIn("cxx_std_17", cmake)

        header = HDR_FILE.read_text(encoding="utf-8")
        self.assertIn("namespace lbmcrn", header)
        self.assertIn("struct Instance;", header)
        for forbidden_include in ("dl_", "kiss_", "esp_", "driver/", "freertos/"):
            self.assertNotIn(f'#include "{forbidden_include}', header)
            self.assertNotIn(f"#include <{forbidden_include}", header)

        scanned = 0
        for path in sorted(COMP_DIR.rglob("*")):
            if path.suffix not in {".h", ".hpp", ".cpp"} or not path.is_file():
                continue
            scanned += 1
            include_lines = [
                line.strip().lower()
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip().startswith("#include")
            ]
            for line in include_lines:
                for forbidden in FORBIDDEN_INCLUDES:
                    self.assertNotIn(forbidden, line, f"{forbidden!r} included by {path}: {line}")
        self.assertGreaterEqual(scanned, 4)

    def test_idf_component_manifest_and_kconfig(self) -> None:
        self.assertTrue(MANIFEST_FILE.is_file(), "components/lbmcrn/idf_component.yml missing")
        manifest = MANIFEST_FILE.read_text(encoding="utf-8")
        self.assertIn('version: "0.1.0"', manifest)
        self.assertIn("esp32s3", manifest)
        self.assertIn('override_path: "../esp-dl"', manifest)
        self.assertIn('override_path: "../kissfft"', manifest)
        self.assertIn('espressif/dl_fft: "0.8.0"', manifest)
        self.assertIn('espressif/esp_new_jpeg: "1.0.2"', manifest)
        self.assertIn('espressif/cmake_utilities: "1.4.1"', manifest)

        self.assertTrue(KCONFIG_FILE.is_file(), "components/lbmcrn/Kconfig missing")
        kconfig = KCONFIG_FILE.read_text(encoding="utf-8")
        self.assertIn('menu "LBMCRN Audio Denoiser"', kconfig)
        self.assertIn("default LBMCRN_GRU_MEM_ALL_PSRAM", kconfig)
        for symbol in (
            "LBMCRN_GRU_SHARED_LUT",
            "LBMCRN_GRU_BATCH",
            "LBMCRN_GRU_TILE",
            "LBMCRN_FAST_QUANT",
            "LBMCRN_FAST_TRANSPOSE",
            "LBMCRN_VIEW_TRANSPOSE",
            "LBMCRN_CONCAT_FAST",
            "LBMCRN_TIMEFC_UNPACK",
            "LBMCRN_LUT_FAST",
            "LBMCRN_MIX_GEMV",
            "LBMCRN_MEM_AUDIT",
            "LBMCRN_BUILD_MODE",
            "LBMCRN_WINDOW_SOURCE",
        ):
            self.assertIn(symbol, kconfig)

    def test_benchmark_example_idf_standardization(self) -> None:
        bench_fw = ROOT / "examples" / "lbmcrn_benchmark" / "firmware"
        bench_manifest = bench_fw / "main" / "idf_component.yml"
        bench_cmake = bench_fw / "CMakeLists.txt"
        bench_kconfig = bench_fw / "main" / "Kconfig.projbuild"
        bench_defaults = bench_fw / "sdkconfig.defaults"

        self.assertTrue(bench_manifest.is_file(), "benchmark main/idf_component.yml missing")
        manifest = bench_manifest.read_text(encoding="utf-8")
        self.assertIn('idf: ">=5.5,<6.0"', manifest)
        self.assertIn("lbmcrn:", manifest)
        self.assertIn('override_path: "../../../../components/lbmcrn"', manifest)
        for transitive_dep in (
            "espressif/dl_fft",
            "espressif/esp_new_jpeg",
            "espressif/cmake_utilities",
        ):
            self.assertNotIn(transitive_dep, manifest)

        self.assertTrue(bench_cmake.is_file(), "benchmark firmware/CMakeLists.txt missing")
        cmake = bench_cmake.read_text(encoding="utf-8")
        self.assertIn("project(lbmcrn_benchmark)", cmake)
        self.assertNotIn("EXTRA_COMPONENT_DIRS", cmake)
        self.assertNotIn("CAP2_", cmake)

        self.assertTrue(bench_kconfig.is_file(), "benchmark main/Kconfig.projbuild missing")
        kconfig = bench_kconfig.read_text(encoding="utf-8")
        self.assertIn('menu "LBMCRN Benchmark Configuration"', kconfig)
        self.assertIn("config LBMCRN_BENCH_DUMP_MASK", kconfig)
        self.assertIn("config LBMCRN_BENCH_DUMP_PCM", kconfig)

        self.assertTrue(bench_defaults.is_file(), "benchmark firmware/sdkconfig.defaults missing")
        defaults = bench_defaults.read_text(encoding="utf-8")
        self.assertIn('CONFIG_IDF_TARGET="esp32s3"', defaults)

    def test_xiao_uac_example_idf_standardization(self) -> None:
        xiao_fw = ROOT / "examples" / "xiao_xvf3800_uac" / "firmware"
        xiao_manifest = xiao_fw / "main" / "idf_component.yml"
        xiao_cmake = xiao_fw / "CMakeLists.txt"
        xiao_kconfig = xiao_fw / "main" / "Kconfig.projbuild"
        xiao_defaults = xiao_fw / "sdkconfig.defaults"

        self.assertTrue(xiao_manifest.is_file(), "xiao_uac main/idf_component.yml missing")
        manifest = xiao_manifest.read_text(encoding="utf-8")
        self.assertIn('idf: ">=5.5,<6.0"', manifest)
        self.assertIn("lbmcrn:", manifest)
        self.assertIn('override_path: "../../../../components/lbmcrn"', manifest)
        self.assertIn('espressif/tinyusb: "0.19.0~3"', manifest)
        for transitive_dep in (
            "espressif/dl_fft",
            "espressif/esp_new_jpeg",
            "espressif/cmake_utilities",
        ):
            self.assertNotIn(transitive_dep, manifest)

        self.assertTrue(xiao_cmake.is_file(), "xiao_uac firmware/CMakeLists.txt missing")
        cmake = xiao_cmake.read_text(encoding="utf-8")
        self.assertIn('set(PROJECT_VER "xvf16-uac-r5")', cmake)
        self.assertIn("project(lbmcrn_xvf16_uac)", cmake)
        self.assertNotIn("EXTRA_COMPONENT_DIRS", cmake)
        self.assertNotIn("CAP2_", cmake)

        self.assertTrue(xiao_kconfig.is_file(), "xiao_uac main/Kconfig.projbuild missing")
        kconfig = xiao_kconfig.read_text(encoding="utf-8")
        self.assertIn('menu "LBMCRN XIAO XVF3800 UAC Configuration"', kconfig)
        for symbol in (
            "config LBMCRN_XIAO_I2S_BCLK_GPIO",
            "config LBMCRN_XIAO_I2S_WS_GPIO",
            "config LBMCRN_XIAO_I2S_DIN_GPIO",
            "config LBMCRN_XIAO_I2C_SDA_GPIO",
            "config LBMCRN_XIAO_I2C_SCL_GPIO",
            "config LBMCRN_XIAO_I2C_ADDR",
            "config LBMCRN_XIAO_MODEL_PARTITION",
        ):
            self.assertIn(symbol, kconfig)

        self.assertTrue(xiao_defaults.is_file(), "xiao_uac firmware/sdkconfig.defaults missing")
        defaults = xiao_defaults.read_text(encoding="utf-8")
        self.assertIn('CONFIG_IDF_TARGET="esp32s3"', defaults)
        self.assertIn("CONFIG_SPIRAM_MODE_OCT=y", defaults)
        self.assertIn("CONFIG_UAC_SAMPLE_RATE=16000", defaults)
        self.assertIn('CONFIG_UAC_TUSB_PRODUCT="LBMCRN XVF3800 CH0"', defaults)

    def _compile_and_run(self, extra_flags: list[str], defines: list[str], exe_name: str) -> str:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            test_cpp = tdp / "test_ci_component.cpp"
            exe = tdp / exe_name
            test_cpp.write_text(CPP_HARNESS_SRC, encoding="utf-8")
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    *defines,
                    f"-I{INC_DIR}",
                    f"-I{SRC_DIR}",
                    str(test_cpp),
                    str(SRC_FILE),
                    *extra_flags,
                    "-o",
                    str(exe),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            run = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
            self.assertIn("CPP_CI_TEST_OK", run.stdout)
            return run.stdout

    def test_cpp17_o2_zero_alloc_and_contract(self) -> None:
        if shutil.which("g++") is None:
            self.skipTest("g++ not available")
        self._compile_and_run(
            extra_flags=[
                "-O2",
                "-DLBMCRN_WRAP_ALLOC=1",
                "-Wl,--wrap=malloc",
                "-Wl,--wrap=calloc",
                "-Wl,--wrap=realloc",
                "-Wl,--wrap=aligned_alloc",
            ],
            defines=[],
            exe_name="test_ci_component",
        )

    def test_cpp17_asan_ubsan_clean(self) -> None:
        if shutil.which("g++") is None:
            self.skipTest("g++ not available")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            test_cpp = tdp / "test_asan.cpp"
            exe = tdp / "test_asan"
            test_cpp.write_text(CPP_HARNESS_SRC, encoding="utf-8")
            build = subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O1",
                    "-g",
                    "-fsanitize=address,undefined",
                    "-fno-omit-frame-pointer",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{INC_DIR}",
                    f"-I{SRC_DIR}",
                    str(test_cpp),
                    str(SRC_FILE),
                    "-o",
                    str(exe),
                ],
                capture_output=True,
                check=False,
                text=True,
            )
            if build.returncode != 0 and "libasan" in build.stderr.lower():
                self.skipTest("ASan runtime not installed")
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
            self.assertIn("CPP_CI_TEST_OK", run.stdout)


if __name__ == "__main__":
    unittest.main()