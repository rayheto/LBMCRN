// Pure-inference benchmark for components/lbmcrn.
//
// No I2S, USB audio, GPIO or board task bindings. The benchmark loads the
// frozen INT16 model from the "models" flash partition, drives 512+ hops
// through the public component API, and prints resource/timing/consistency and
// numeric-verification evidence over UART.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "driver/usb_serial_jtag.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "lbmcrn_component.h"

#ifndef LBMCRN_BENCH_DUMP_MASK
#define LBMCRN_BENCH_DUMP_MASK 0
#endif
#ifndef LBMCRN_BENCH_DUMP_PCM
#define LBMCRN_BENCH_DUMP_PCM 0
#endif

namespace {

constexpr int kHop = 256;
constexpr int kHops = 512;
constexpr size_t kHopBytes = static_cast<size_t>(kHop) * sizeof(int16_t);
constexpr int kMaskFrames = 64;
constexpr size_t kMaskValues = lbmcrn::kMaskInt16Values;
constexpr size_t kMaskTotalValues = static_cast<size_t>(kMaskFrames) * kMaskValues;
constexpr size_t kPcmDumpChunk = 32;

struct HeapSnapshot {
  uint32_t internal_free;
  uint32_t psram_free;
};

HeapSnapshot snapshot() {
  HeapSnapshot out{};
  out.internal_free =
      static_cast<uint32_t>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
  out.psram_free = static_cast<uint32_t>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
  return out;
}

int64_t now_us() { return esp_timer_get_time(); }

// Integer-only deterministic test vector: three triangle waves from 16-bit
// phase accumulators plus an LCG noise floor. No libm is used, so the host
// reference script reproduces the exact same PCM16 bytes on every platform.
int32_t triangle16(uint32_t phase) {
  const uint32_t p = phase & 0xFFFFu;
  const int32_t v = (p & 0x8000u) != 0u ? static_cast<int32_t>(0xFFFFu - p)
                                        : static_cast<int32_t>(p);
  return v * 2 - 32768;
}

void fill_test_vector(int16_t* pcm, size_t samples) {
  uint32_t lcg = 0x12345678u;
  uint32_t phase1 = 0;
  uint32_t phase2 = 0;
  uint32_t phase3 = 0;
  for (size_t i = 0; i < samples; ++i) {
    lcg = lcg * 1664525u + 1013904223u;
    phase1 += 737u;   // 180 Hz
    phase2 += 2212u;  // 540 Hz
    phase3 += 5530u;  // 1350 Hz
    const int32_t noise = static_cast<int32_t>(lcg >> 16) - 32768;
    const int32_t tones = triangle16(phase1) * 22 + triangle16(phase2) * 12 +
                          triangle16(phase3) * 7;
    int32_t v = tones / 100 + (noise * 2) / 100;
    if (v > 32767) {
      v = 32767;
    }
    if (v < -32768) {
      v = -32768;
    }
    pcm[i] = static_cast<int16_t>(v);
  }
}

uint32_t fnv1a32(const uint8_t* data, size_t bytes) {
  uint32_t hash = 2166136261u;
  for (size_t i = 0; i < bytes; ++i) {
    hash ^= data[i];
    hash *= 16777619u;
  }
  return hash;
}

size_t compare_hop(const int16_t* actual, const int16_t* expected) {
  size_t bad = 0;
  for (int i = 0; i < kHop; ++i) {
    if (actual[i] != expected[i]) {
      ++bad;
    }
  }
  return bad;
}

#if LBMCRN_BENCH_DUMP_MASK || LBMCRN_BENCH_DUMP_PCM
void print_hex_sample(int16_t value, bool first) {
  if (first) {
    printf("%04x", static_cast<unsigned>(static_cast<uint16_t>(value)));
  } else {
    printf(" %04x", static_cast<unsigned>(static_cast<uint16_t>(value)));
  }
}
#endif

}  // namespace

extern "C" void app_main() {
  // Wait up to 5 s for the USB Serial/JTAG host to attach, then let the CDC
  // endpoint settle. This prevents losing the first benchmark lines when the
  // host opens /dev/ttyACM* after the reset.
  for (int attempt = 0; attempt < 50 && !usb_serial_jtag_is_connected(); ++attempt) {
    vTaskDelay(pdMS_TO_TICKS(100));
  }
  vTaskDelay(pdMS_TO_TICKS(500));

  printf("\n=== LBMCRN components/lbmcrn pure-inference benchmark ===\n");
#ifdef CAP2_BUILD_DESC
  printf("build_desc=%s\n", CAP2_BUILD_DESC);
#endif
  printf("component_version=%s\n", lbmcrn::component_version());
  printf("model_identity=%s\n", lbmcrn::model_identity());

  const HeapSnapshot before_create = snapshot();

  lbmcrn::Config config;
  config.model_source = lbmcrn::ModelSource::kFlashPartition;
  config.partition_label = "models";
  config.param_copy = true;
  config.runtime_mode = lbmcrn::RuntimeMode::kSingleCore;

  lbmcrn::Instance* a = nullptr;
  const int64_t init_start = now_us();
  const lbmcrn::Status create_status = lbmcrn::create_and_init(&a, config);
  const int64_t init_us = now_us() - init_start;
  if (create_status != lbmcrn::Status::kOk) {
    printf("BENCH FAIL create_and_init status=%d\n", static_cast<int>(create_status));
    return;
  }

  const HeapSnapshot after_create = snapshot();
  const lbmcrn::ResourceRequirements requirements = lbmcrn::query_resources();
  printf("backend=%s\n", requirements.backend);
  printf("query_state_bytes=%u\n", static_cast<unsigned>(requirements.state_bytes));
  printf("query_psram_workspace_bytes=%u\n",
         static_cast<unsigned>(requirements.psram_workspace_bytes));
  printf("query_internal_sram_bytes=%u\n",
         static_cast<unsigned>(requirements.internal_sram_bytes));
  printf("query_model_package_bytes=%u\n",
         static_cast<unsigned>(requirements.model_package_bytes));
  printf("query_notes=%s\n", requirements.notes);
  printf("model_init_us=%lld\n", static_cast<long long>(init_us));
  printf("model_init_internal_delta=%u\n",
         static_cast<unsigned>(before_create.internal_free - after_create.internal_free));
  printf("model_init_psram_delta=%u\n",
         static_cast<unsigned>(before_create.psram_free - after_create.psram_free));
  printf("app_free_internal_bytes=%u\n", static_cast<unsigned>(after_create.internal_free));
  printf("app_free_psram_bytes=%u\n", static_cast<unsigned>(after_create.psram_free));

  const size_t total_samples = static_cast<size_t>(kHops) * kHop;
  auto* input = static_cast<int16_t*>(
      heap_caps_malloc(total_samples * sizeof(int16_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
  auto* out_a = static_cast<int16_t*>(
      heap_caps_malloc(total_samples * sizeof(int16_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
  auto* mask_codes = static_cast<int16_t*>(
      heap_caps_malloc(kMaskTotalValues * sizeof(int16_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
  if (input == nullptr || out_a == nullptr || mask_codes == nullptr) {
    printf("BENCH FAIL test buffer allocation\n");
    heap_caps_free(mask_codes);
    heap_caps_free(out_a);
    heap_caps_free(input);
    lbmcrn::destroy(a);
    return;
  }
  fill_test_vector(input, total_samples);
  std::memset(out_a, 0, total_samples * sizeof(int16_t));
  std::memset(mask_codes, 0, kMaskTotalValues * sizeof(int16_t));
  printf("phase1_input_fnv1a32=0x%08x\n",
         static_cast<unsigned>(fnv1a32(reinterpret_cast<const uint8_t*>(input),
                                       total_samples * sizeof(int16_t))));

  // Phase 1: 512 consecutive hops + flush. The startup hop (k == 0) is not
  // included in steady-state timing or heap-drift windows.
  int16_t hop_out[kHop];
  size_t out_samples = 0;
  uint64_t total_us = 0;
  uint32_t max_us = 0;
  uint32_t over_hop = 0;
  uint32_t startup_shape_errors = 0;
  uint32_t startup_us = 0;
  uint32_t steady_hops = 0;
  size_t emitted_total = 0;
  size_t mask_capture_errors = 0;
  int32_t mask_exponents[kMaskFrames] = {0};
  HeapSnapshot run_start = snapshot();

  for (int k = 0; k < kHops; ++k) {
    const int64_t start = now_us();
    const lbmcrn::Status status =
        lbmcrn::process_256(a, input + static_cast<size_t>(k) * kHop, hop_out, &out_samples);
    const uint32_t elapsed = static_cast<uint32_t>(now_us() - start);
    if (status != lbmcrn::Status::kOk) {
      printf("BENCH FAIL process_256 hop=%d status=%d\n", k, static_cast<int>(status));
      break;
    }
    const size_t expected = (k == 0) ? 0u : static_cast<size_t>(kHop);
    if (out_samples != expected) {
      ++startup_shape_errors;
    }
    if (k > 0) {
      std::memcpy(out_a + static_cast<size_t>(k - 1) * kHop, hop_out, kHopBytes);
    }
    emitted_total += out_samples;

    if (k < kMaskFrames) {
      size_t mask_count = 0;
      int32_t mask_exponent = 0;
      const lbmcrn::Status mask_status =
          lbmcrn::copy_last_mask(a, mask_codes + static_cast<size_t>(k) * kMaskValues,
                                 kMaskValues, &mask_count, &mask_exponent);
      if (mask_status != lbmcrn::Status::kOk || mask_count != kMaskValues) {
        ++mask_capture_errors;
      }
      mask_exponents[k] = mask_exponent;
    }

    if (k == 0) {
      startup_us = elapsed;
      run_start = snapshot();
    } else {
      ++steady_hops;
      total_us += elapsed;
      max_us = std::max(max_us, elapsed);
      if (elapsed > 16000u) {
        ++over_hop;
      }
    }
    // Let IDLE0 run during the long offline loop; this is outside the timed
    // per-hop region and does not affect the measured inference time.
    if ((k & 31) == 31) {
      vTaskDelay(1);
    }
  }

  size_t flushed = 0;
  const lbmcrn::Status flush_status = lbmcrn::flush(a, hop_out, &flushed);
  if (flush_status == lbmcrn::Status::kOk) {
    emitted_total += flushed;
    if (flushed == static_cast<size_t>(kHop)) {
      std::memcpy(out_a + static_cast<size_t>(kHops - 1) * kHop, hop_out, kHopBytes);
    }
  }
  const HeapSnapshot run_end = snapshot();

  size_t flushed_again = 0;
  const lbmcrn::Status flush_again_status = lbmcrn::flush(a, hop_out, &flushed_again);
  size_t post_flush_samples = 0;
  const lbmcrn::Status post_flush_status =
      lbmcrn::process_256(a, input, hop_out, &post_flush_samples);

  uint32_t pcm_peak = 0;
  for (size_t i = 0; i < total_samples; ++i) {
    const int32_t value = out_a[i];
    const uint32_t magnitude =
        value < 0 ? static_cast<uint32_t>(-value) : static_cast<uint32_t>(value);
    pcm_peak = std::max(pcm_peak, magnitude);
  }

  printf("phase1_hops=%d\n", kHops);
  printf("phase1_frames_processed=%u\n", static_cast<unsigned>(lbmcrn::frames_processed(a)));
  printf("phase1_startup_shape_errors=%u\n", static_cast<unsigned>(startup_shape_errors));
  printf("phase1_flush_status=%d\n", static_cast<int>(flush_status));
  printf("phase1_flush_samples=%u\n", static_cast<unsigned>(flushed));
  printf("phase1_flush_again_samples=%u\n", static_cast<unsigned>(flushed_again));
  printf("phase1_flush_again_status=%d\n", static_cast<int>(flush_again_status));
  printf("phase1_post_flush_process_status=%d\n", static_cast<int>(post_flush_status));
  printf("phase1_post_flush_samples=%u\n", static_cast<unsigned>(post_flush_samples));
  printf("phase1_total_output_samples=%u\n", static_cast<unsigned>(emitted_total));
  printf("phase1_expected_output_samples=%u\n", static_cast<unsigned>(kHops * kHop));
  printf("phase1_length_conserved=%d\n",
         emitted_total == static_cast<size_t>(kHops) * kHop ? 1 : 0);
  printf("phase1_startup_us=%u\n", static_cast<unsigned>(startup_us));
  printf("phase1_steady_hops=%u\n", static_cast<unsigned>(steady_hops));
  printf("phase1_compute_total_us=%llu\n", static_cast<unsigned long long>(total_us));
  printf("phase1_compute_mean_us=%u\n",
         static_cast<unsigned>(steady_hops == 0 ? 0 : total_us / steady_hops));
  printf("phase1_compute_max_us=%u\n", static_cast<unsigned>(max_us));
  printf("phase1_over_hop=%u\n", static_cast<unsigned>(over_hop));
  printf("phase1_heap_drift_internal=%u\n",
         static_cast<unsigned>(run_start.internal_free - run_end.internal_free));
  printf("phase1_heap_drift_psram=%u\n",
         static_cast<unsigned>(run_start.psram_free - run_end.psram_free));
  printf("phase1_task_stack_high_water_bytes=%u\n",
         static_cast<unsigned>(uxTaskGetStackHighWaterMark(nullptr) * sizeof(StackType_t)));

  // Numeric verification evidence: 64-frame INT16 mask digest/exponents and
  // the phase-1 PCM digest. The optional dumps are printed after phase 1, so
  // they never affect the measured real-time path.
  printf("phase1_mask_frames=%d\n", kMaskFrames);
  printf("phase1_mask_values=%u\n", static_cast<unsigned>(kMaskTotalValues));
  printf("phase1_mask_capture_errors=%u\n", static_cast<unsigned>(mask_capture_errors));
  printf("phase1_mask_sequence_fnv1a32=0x%08x\n",
         static_cast<unsigned>(fnv1a32(reinterpret_cast<const uint8_t*>(mask_codes),
                                       kMaskTotalValues * sizeof(int16_t))));
  printf("phase1_mask_exponents=");
  for (int i = 0; i < kMaskFrames; ++i) {
    printf(i == 0 ? "%d" : ",%d", static_cast<int>(mask_exponents[i]));
  }
  printf("\n");
  printf("phase1_mask_frame_fnv1a32=");
  for (int frame = 0; frame < kMaskFrames; ++frame) {
    const uint32_t frame_hash =
        fnv1a32(reinterpret_cast<const uint8_t*>(
                    mask_codes + static_cast<size_t>(frame) * kMaskValues),
                kMaskValues * sizeof(int16_t));
    printf(frame == 0 ? "0x%08x" : ",0x%08x", static_cast<unsigned>(frame_hash));
  }
  printf("\n");
  printf("phase1_pcm_samples=%u\n", static_cast<unsigned>(total_samples));
  printf("phase1_pcm_fnv1a32=0x%08x\n",
         static_cast<unsigned>(fnv1a32(reinterpret_cast<const uint8_t*>(out_a),
                                       total_samples * sizeof(int16_t))));
  printf("phase1_pcm_peak=%u\n", static_cast<unsigned>(pcm_peak));

#if LBMCRN_BENCH_DUMP_MASK
  printf("MASK_DUMP_BEGIN\n");
  for (int frame = 0; frame < kMaskFrames; ++frame) {
    const int16_t* row = mask_codes + static_cast<size_t>(frame) * kMaskValues;
    for (size_t i = 0; i < kMaskValues; ++i) {
      print_hex_sample(row[i], i == 0);
    }
    printf("\n");
    if ((frame & 7) == 7) {
      fflush(stdout);
      vTaskDelay(1);
    }
  }
  printf("MASK_DUMP_END\n");
  fflush(stdout);
#endif

#if LBMCRN_BENCH_DUMP_PCM
  printf("PCM_DUMP_BEGIN\n");
  for (size_t base = 0; base < total_samples; base += kPcmDumpChunk) {
    const size_t end = std::min(base + kPcmDumpChunk, total_samples);
    for (size_t i = base; i < end; ++i) {
      print_hex_sample(out_a[i], i == base);
    }
    printf("\n");
    if (((base / kPcmDumpChunk) & 31u) == 31u) {
      fflush(stdout);
      vTaskDelay(1);
    }
  }
  printf("PCM_DUMP_END\n");
  fflush(stdout);
#endif

  // Phase 2: reset() then replay the same 512 hops; outputs must be identical.
  size_t replay_mismatch_samples = 0;
  size_t replay_mismatch_hops = 0;
  const lbmcrn::Status reset_status = lbmcrn::reset(a);
  if (reset_status == lbmcrn::Status::kOk) {
    for (int k = 0; k < kHops; ++k) {
      const lbmcrn::Status status =
          lbmcrn::process_256(a, input + static_cast<size_t>(k) * kHop, hop_out, &out_samples);
      if (status != lbmcrn::Status::kOk) {
        printf("BENCH FAIL replay process_256 hop=%d status=%d\n", k, static_cast<int>(status));
        break;
      }
      if (k > 0) {
        const size_t bad = compare_hop(hop_out, out_a + static_cast<size_t>(k - 1) * kHop);
        replay_mismatch_samples += bad;
        if (bad != 0) {
          ++replay_mismatch_hops;
        }
      }
      if ((k & 31) == 31) {
        vTaskDelay(1);
      }
    }
    const lbmcrn::Status replay_flush = lbmcrn::flush(a, hop_out, &flushed);
    if (replay_flush == lbmcrn::Status::kOk && flushed == static_cast<size_t>(kHop)) {
      const size_t bad = compare_hop(hop_out, out_a + static_cast<size_t>(kHops - 1) * kHop);
      replay_mismatch_samples += bad;
      if (bad != 0) {
        ++replay_mismatch_hops;
      }
    }
  }
  printf("phase2_reset_status=%d\n", static_cast<int>(reset_status));
  printf("phase2_replay_mismatch_samples=%u\n", static_cast<unsigned>(replay_mismatch_samples));
  printf("phase2_replay_mismatch_hops=%u\n", static_cast<unsigned>(replay_mismatch_hops));

  // Phase 3: two independent instances, interleaved, must both reproduce A's
  // first-run outputs. This proves audio-path output isolation; create/destroy
  // of different instances is serialised by this single-threaded benchmark.
  lbmcrn::Instance* b = nullptr;
  const lbmcrn::Status create_b_status = lbmcrn::create_and_init(&b, config);
  size_t dual_a_mismatch_samples = 0;
  size_t dual_b_mismatch_samples = 0;
  if (create_b_status == lbmcrn::Status::kOk) {
    lbmcrn::reset(a);
    int16_t hop_a[kHop];
    int16_t hop_b[kHop];
    for (int k = 0; k < 64; ++k) {
      const int16_t* hop_in = input + static_cast<size_t>(k) * kHop;
      size_t samples_a = 0;
      size_t samples_b = 0;
      const lbmcrn::Status status_a = lbmcrn::process_256(a, hop_in, hop_a, &samples_a);
      const lbmcrn::Status status_b = lbmcrn::process_256(b, hop_in, hop_b, &samples_b);
      if (status_a != lbmcrn::Status::kOk || status_b != lbmcrn::Status::kOk) {
        printf("BENCH FAIL dual process_256 hop=%d\n", k);
        break;
      }
      if (k > 0) {
        const int16_t* expected = out_a + static_cast<size_t>(k - 1) * kHop;
        dual_a_mismatch_samples += compare_hop(hop_a, expected);
        dual_b_mismatch_samples += compare_hop(hop_b, expected);
      }
      if ((k & 15) == 15) {
        vTaskDelay(1);
      }
    }
  }
  printf("phase3_create_b_status=%d\n", static_cast<int>(create_b_status));
  printf("phase3_dual_a_mismatch_samples=%u\n", static_cast<unsigned>(dual_a_mismatch_samples));
  printf("phase3_dual_b_mismatch_samples=%u\n", static_cast<unsigned>(dual_b_mismatch_samples));
  printf("phase3_instances_isolated=%d\n",
         (dual_a_mismatch_samples == 0 && dual_b_mismatch_samples == 0) ? 1 : 0);
  printf("final_task_stack_high_water_bytes=%u\n",
         static_cast<unsigned>(uxTaskGetStackHighWaterMark(nullptr) * sizeof(StackType_t)));

  lbmcrn::destroy(b);
  lbmcrn::destroy(a);
  heap_caps_free(mask_codes);
  heap_caps_free(out_a);
  heap_caps_free(input);

  const HeapSnapshot final_snapshot = snapshot();
  printf("final_free_internal_bytes=%u\n",
         static_cast<unsigned>(final_snapshot.internal_free));
  printf("final_free_psram_bytes=%u\n", static_cast<unsigned>(final_snapshot.psram_free));
  printf("final_heap_recovered_internal=%d\n",
         static_cast<int>(final_snapshot.internal_free - after_create.internal_free));
  printf("final_heap_recovered_psram=%d\n",
         static_cast<int>(final_snapshot.psram_free - after_create.psram_free));
  printf("BENCH DONE\n");
  fflush(stdout);
  // Keep the console and the USB Serial/JTAG peripheral alive so the host can
  // inspect the log or re-enter the ROM downloader without a reboot loop.
  while (true) {
    vTaskDelay(pdMS_TO_TICKS(1000));
  }
}