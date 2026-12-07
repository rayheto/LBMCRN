// ESP-IDF / ESP-DL INT16 target backend for components/lbmcrn.
//
// This translation unit is compiled only for an ESP-IDF target. It ports the
// accepted r5 XIAO engine DSP chain (causal 512/256 STFT, log1p/phase
// features, ERB 257->129, ESP-DL INT16 mask graph, state carry, inverse ERB,
// complex mask application, iSTFT) into the standalone component while
// replacing the fixed-scale OLA with the Python StreamingLBMCRN
// squared-window normalisation and one-hop output alignment.
//
// The kernel recipe (frozen sqrt-Hann window, feature formulas, ERB 65+64
// weights, write_quant, INT16 dl::Model inference, carry_states and the
// all_psram / arithmetic-PReLU build switches) is unchanged.

#ifdef ESP_PLATFORM

#include "lbmcrn_component.h"

#include "lbmcrn_pcm16.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <new>
#include <string>

#include "dl_model_base.hpp"
#include "esp_heap_caps.h"
#include "kiss_fftr.h"
#include "window_ref.h"

namespace lbmcrn {

namespace {

constexpr int kFft = 512;
constexpr int kHop = 256;
constexpr int kBins = 257;
constexpr int kBands = 129;
constexpr int kLow = 65;
constexpr int kHigh = 64;
constexpr int kStatePorts = 4;

constexpr const char* kStateInNames[kStatePorts] = {"state0", "state1", "state2", "state3"};
constexpr const char* kStateOutNames[kStatePorts] = {"state_out0", "state_out1", "state_out2",
                                                    "state_out3"};

void* default_alloc(size_t bytes, bool prefer_psram, void* ctx) noexcept {
  (void)ctx;
  const uint32_t caps =
      prefer_psram ? (MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) : (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  void* ptr = heap_caps_aligned_alloc(16, bytes, caps);
  if (ptr == nullptr && prefer_psram) {
    ptr = heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_DEFAULT);
  }
  return ptr;
}

void default_free(void* ptr, void* ctx) noexcept {
  (void)ctx;
  heap_caps_free(ptr);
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

size_t kiss_cfg_bytes(int inverse) noexcept {
  size_t bytes = 0;
  kiss_fftr_alloc(kFft, inverse, nullptr, &bytes);
  return bytes;
}

dl::runtime_mode_t to_runtime_mode(RuntimeMode mode) noexcept {
  return mode == RuntimeMode::kMultiCore ? dl::RUNTIME_MODE_MULTI_CORE
                                         : dl::RUNTIME_MODE_SINGLE_CORE;
}

}  // namespace

struct Instance {
  Allocator allocator{};
  void* self_mem = nullptr;
  dl::Model* model = nullptr;
  void* model_mem = nullptr;
  kiss_fftr_cfg fwd = nullptr;
  kiss_fftr_cfg inv = nullptr;
  void* fwd_mem = nullptr;
  void* inv_mem = nullptr;
  size_t fwd_bytes = 0;
  size_t inv_bytes = 0;
  dl::TensorBase* bands_in = nullptr;
  dl::TensorBase* mask_out = nullptr;
  dl::TensorBase* state_in[kStatePorts] = {nullptr, nullptr, nullptr, nullptr};
  dl::TensorBase* state_out[kStatePorts] = {nullptr, nullptr, nullptr, nullptr};
  int state_count = 0;
  uint8_t* state_snap = nullptr;
  size_t state_snap_off[kStatePorts] = {0, 0, 0, 0};
  size_t state_snap_bytes[kStatePorts] = {0, 0, 0, 0};
  size_t state_snap_total = 0;
  bool bands_nhwc = false;
  bool mask_nchw = false;
  dl::runtime_mode_t run_mode = dl::RUNTIME_MODE_SINGLE_CORE;
  float observation_adding = 0.0f;
  uint32_t frames = 0;
  bool initialized = false;
  bool flushed = false;
  bool primed = false;

  float window[kFft];
  float prev[kHop];
  float ola_y[kFft];
  float ola_w[kFft];
  float hi[kHigh][192];
  uint8_t band_begin[kHigh];
  uint8_t band_end[kHigh];
  uint8_t expand_begin[192];
  uint8_t expand_end[192];
  float feat[3][kBands];
  float mask[kBands][2];
  kiss_fft_cpx spec[kBins];
  kiss_fft_cpx filtered[kBins];
  float timebuf[kFft];
};

namespace {

void release_allocations(Instance* inst) noexcept {
  const Allocator allocator = inst->allocator;
  if (inst->model != nullptr) {
    inst->model->~Model();
    inst->model = nullptr;
  }
  if (inst->model_mem != nullptr) {
    allocator.free(inst->model_mem, allocator.ctx);
    inst->model_mem = nullptr;
  }
  if (inst->state_snap != nullptr) {
    allocator.free(inst->state_snap, allocator.ctx);
    inst->state_snap = nullptr;
  }
  if (inst->inv_mem != nullptr) {
    allocator.free(inst->inv_mem, allocator.ctx);
    inst->inv_mem = nullptr;
  }
  if (inst->fwd_mem != nullptr) {
    allocator.free(inst->fwd_mem, allocator.ctx);
    inst->fwd_mem = nullptr;
  }
}

void init_window_and_erb(Instance* inst) noexcept {
#ifdef CAP2_WINDOW_COMPUTED
  constexpr double kPi = 3.14159265358979323846;
  for (int i = 0; i < kFft; ++i) {
    inst->window[i] = static_cast<float>(std::sqrt(0.5 - 0.5 * std::cos(2.0 * kPi * i / kFft)));
  }
#else
  for (int i = 0; i < kFft; ++i) {
    inst->window[i] = kWindowRef[i];
  }
#endif
  const auto hz2erb = [](double hz) { return 21.4 * std::log10(0.00437 * hz + 1); };
  const auto erb2hz = [](double e) { return (std::pow(10.0, e / 21.4) - 1) / 0.00437; };
  const double low_lim = static_cast<double>(kLow) / kFft * 16000.0;
  const double el = hz2erb(low_lim);
  const double eh = hz2erb(8000.0);
  int bins[kHigh];
  for (int i = 0; i < kHigh; ++i) {
    const double e = el + (eh - el) * i / (kHigh - 1);
    bins[i] = static_cast<int>(std::lround(erb2hz(e) / 16000.0 * kFft));
  }
  for (int b = 0; b < kHigh; ++b) {
    for (int j = 0; j < 192; ++j) {
      inst->hi[b][j] = 0.f;
    }
  }
  for (int j = bins[0]; j < bins[1]; ++j) {
    inst->hi[0][j - kLow] =
        static_cast<float>((bins[1] - j + 1e-12) / (bins[1] - bins[0] + 1e-12));
  }
  for (int b = 0; b < kHigh - 2; ++b) {
    for (int j = bins[b]; j < bins[b + 1]; ++j) {
      inst->hi[b + 1][j - kLow] =
          static_cast<float>((j - bins[b] + 1e-12) / (bins[b + 1] - bins[b] + 1e-12));
    }
    for (int j = bins[b + 1]; j < bins[b + 2]; ++j) {
      inst->hi[b + 1][j - kLow] =
          static_cast<float>((bins[b + 2] - j + 1e-12) / (bins[b + 2] - bins[b + 1] + 1e-12));
    }
  }
  for (int j = bins[kHigh - 2]; j <= bins[kHigh - 1]; ++j) {
    inst->hi[kHigh - 1][j - kLow] = 1.f - inst->hi[kHigh - 2][j - kLow];
  }
  for (int b = 0; b < kHigh; ++b) {
    int lo = 192;
    int up = 0;
    for (int j = 0; j < 192; ++j) {
      if (inst->hi[b][j] != 0) {
        lo = std::min(lo, j);
        up = j + 1;
      }
    }
    inst->band_begin[b] = static_cast<uint8_t>(lo);
    inst->band_end[b] = static_cast<uint8_t>(up);
  }
  for (int j = 0; j < 192; ++j) {
    int lo = kHigh;
    int up = 0;
    for (int b = 0; b < kHigh; ++b) {
      if (inst->hi[b][j] != 0) {
        lo = std::min(lo, b);
        up = b + 1;
      }
    }
    inst->expand_begin[j] = static_cast<uint8_t>(lo);
    inst->expand_end[j] = static_cast<uint8_t>(up);
  }
  std::memset(inst->prev, 0, sizeof(inst->prev));
  std::memset(inst->ola_y, 0, sizeof(inst->ola_y));
  std::memset(inst->ola_w, 0, sizeof(inst->ola_w));
  std::memset(inst->spec, 0, sizeof(inst->spec));
  std::memset(inst->filtered, 0, sizeof(inst->filtered));
  std::memset(inst->timebuf, 0, sizeof(inst->timebuf));
  std::memset(inst->feat, 0, sizeof(inst->feat));
  std::memset(inst->mask, 0, sizeof(inst->mask));
}

void clear_states(Instance* inst) noexcept {
  for (int i = 0; i < inst->state_count; ++i) {
    dl::TensorBase* tensor = inst->state_in[i];
    if (tensor != nullptr) {
      std::memset(tensor->data, 0, static_cast<size_t>(tensor->get_bytes()));
    }
  }
}

Status bind_ports(Instance* inst) noexcept {
  auto& inputs = inst->model->get_inputs();
  auto& outputs = inst->model->get_outputs();

  const auto bands_it = inputs.find("bands");
  const auto mask_it = outputs.find("mask");
  if (bands_it == inputs.end() || mask_it == outputs.end()) {
    return Status::kModelLoadFailed;
  }
  inst->bands_in = bands_it->second;
  inst->mask_out = mask_it->second;

  int count = 0;
  for (int i = 0; i < kStatePorts; ++i) {
    const auto in_it = inputs.find(kStateInNames[i]);
    const auto out_it = outputs.find(kStateOutNames[i]);
    if (in_it == inputs.end() || out_it == outputs.end()) {
      break;
    }
    inst->state_in[count] = in_it->second;
    inst->state_out[count] = out_it->second;
    ++count;
  }
  if (count != kStatePorts) {
    return Status::kModelLoadFailed;
  }
  inst->state_count = count;

  const auto bands_shape = inst->bands_in->get_shape();
  const auto mask_shape = inst->mask_out->get_shape();
  inst->bands_nhwc = bands_shape.size() == 4u && bands_shape[3] == 3;
  inst->mask_nchw = mask_shape.size() == 4u && mask_shape[1] == 2;

  size_t total = 0;
  for (int i = 0; i < count; ++i) {
    const size_t bytes = static_cast<size_t>(inst->state_out[i]->get_bytes());
    inst->state_snap_off[i] = total;
    inst->state_snap_bytes[i] = bytes;
    total += bytes;
  }
  inst->state_snap_total = total;
  if (total > 0) {
    inst->state_snap =
        static_cast<uint8_t*>(inst->allocator.alloc(total, false, inst->allocator.ctx));
    if (inst->state_snap == nullptr) {
      return Status::kOutOfMemory;
    }
    if (!is_aligned(inst->state_snap)) {
      inst->allocator.free(inst->state_snap, inst->allocator.ctx);
      inst->state_snap = nullptr;
      return Status::kInvalidArg;
    }
  }
  return Status::kOk;
}

void write_quant(dl::TensorBase* tensor, const float* x, int n) noexcept {
  const int exponent = tensor->get_exponent();
  const float inv = std::ldexp(1.f, -exponent);
  if (tensor->get_dtype() == dl::DATA_TYPE_INT16) {
    auto* q = tensor->get_element_ptr<int16_t>();
#ifdef CAP2_FAST_QUANT
    // x * 2^-e is bit-identical to x / 2^e. floor.s replaces libm floor with
    // the same rounding as floor(v).
    for (int i = 0; i < n; ++i) {
      const float v = std::max(-32768.f, std::min(32767.f, x[i] * inv + 0.5f));
      int iv;
      __asm__("floor.s %0, %1, 0" : "=a"(iv) : "f"(v));
      q[i] = static_cast<int16_t>(iv);
    }
#else
    const float scale = std::ldexp(1.f, exponent);
    for (int i = 0; i < n; ++i) {
      q[i] = static_cast<int16_t>(
          std::max(-32768.f, std::min(32767.f, std::floor(x[i] / scale + 0.5f))));
    }
#endif
  } else if (tensor->get_dtype() == dl::DATA_TYPE_INT8) {
    auto* q = tensor->get_element_ptr<int8_t>();
    const float scale = std::ldexp(1.f, exponent);
    for (int i = 0; i < n; ++i) {
      q[i] = static_cast<int8_t>(
          std::max(-128.f, std::min(127.f, std::floor(x[i] / scale + 0.5f))));
    }
  } else {
    auto* q = tensor->get_element_ptr<float>();
    for (int i = 0; i < n; ++i) {
      q[i] = x[i];
    }
  }
}

int64_t requantize_shift(int32_t sample, int shift) noexcept {
  // The frozen graph's exponents differ by only a few bits. Clamp defensively
  // so an unexpected |shift| >= 31 can never reach a shift with undefined
  // behaviour; wide shifts saturate like the original requantisation.
  const int clamped = shift > 31 ? 31 : (shift < -31 ? -31 : shift);
  if (clamped >= 0) {
    return static_cast<int64_t>(sample) * (static_cast<int64_t>(1) << clamped);
  }
  return (static_cast<int64_t>(sample) + (static_cast<int64_t>(1) << (-clamped - 1))) >>
         (-clamped);
}

void carry_states(Instance* inst) noexcept {
  const int count = inst->state_count;
  int exponents[kStatePorts];
  for (int i = 0; i < count; ++i) {
    dl::TensorBase* src = inst->state_out[i];
    exponents[i] = src->get_exponent();
    if (src->data == inst->state_in[i]->data &&
        exponents[i] == inst->state_in[i]->get_exponent()) {
      continue;
    }
    size_t bytes = static_cast<size_t>(src->get_bytes());
    if (bytes > inst->state_snap_bytes[i]) {
      bytes = inst->state_snap_bytes[i];
    }
    std::memcpy(inst->state_snap + inst->state_snap_off[i], src->data, bytes);
  }

  for (int i = 0; i < count; ++i) {
    dl::TensorBase* dst = inst->state_in[i];
    dl::TensorBase* src = inst->state_out[i];
    if (src->data == dst->data && exponents[i] == dst->get_exponent()) {
      continue;
    }
    const uint8_t* snap = inst->state_snap + inst->state_snap_off[i];
    const int shift = exponents[i] - dst->get_exponent();
    if (shift == 0) {
      std::memcpy(dst->data, snap, static_cast<size_t>(dst->get_bytes()));
      continue;
    }
    if (dst->get_dtype() == dl::DATA_TYPE_INT16) {
      auto* d = dst->get_element_ptr<int16_t>();
      const auto* sp = reinterpret_cast<const int16_t*>(snap);
      for (int j = 0; j < dst->get_size(); ++j) {
        int64_t v = requantize_shift(sp[j], shift);
        v = std::max<int64_t>(-32768, std::min<int64_t>(32767, v));
        d[j] = static_cast<int16_t>(v);
      }
    } else if (dst->get_dtype() == dl::DATA_TYPE_INT8) {
      auto* d = dst->get_element_ptr<int8_t>();
      const auto* sp = reinterpret_cast<const int8_t*>(snap);
      for (int j = 0; j < dst->get_size(); ++j) {
        int64_t v = requantize_shift(sp[j], shift);
        v = std::max<int64_t>(-128, std::min<int64_t>(127, v));
        d[j] = static_cast<int8_t>(v);
      }
    } else {
      // Non-integer state ports are not produced by the frozen INT16 graph.
      // Use TensorBase::assign so any future float port keeps ESP-DL's
      // exponent/dtype conversion semantics instead of a raw copy.
      dst->assign(src);
    }
  }
}

void process_frame(Instance* inst, const int16_t* in_pcm16, int16_t* out_pcm16, bool emit) noexcept {
  float x[kHop];
  if (in_pcm16 != nullptr) {
    for (int i = 0; i < kHop; ++i) {
      x[i] = static_cast<float>(in_pcm16[i]) / 32768.0f;
    }
  } else {
    std::memset(x, 0, sizeof(x));
  }

  for (int i = 0; i < kHop; ++i) {
    inst->timebuf[i] = inst->prev[i] * inst->window[i];
    inst->timebuf[i + kHop] = x[i] * inst->window[i + kHop];
  }
  std::memcpy(inst->prev, x, sizeof(x));
  kiss_fftr(inst->fwd, inst->timebuf, inst->spec);

  float high_feat[3][192];
  for (int f = 0; f < kLow; ++f) {
    const float re = inst->spec[f].r;
    const float im = inst->spec[f].i;
    const float mag = std::sqrt(re * re + im * im);
    inst->feat[0][f] = std::log1p(mag);
    inst->feat[1][f] = re / std::max(mag, 1e-6f);
    inst->feat[2][f] = im / std::max(mag, 1e-6f);
  }
  for (int j = 0; j < 192; ++j) {
    const float re = inst->spec[kLow + j].r;
    const float im = inst->spec[kLow + j].i;
    const float mag = std::sqrt(re * re + im * im);
    high_feat[0][j] = std::log1p(mag);
    high_feat[1][j] = re / std::max(mag, 1e-6f);
    high_feat[2][j] = im / std::max(mag, 1e-6f);
  }
  for (int b = 0; b < kHigh; ++b) {
    float mag_feat = 0.f;
    float re_feat = 0.f;
    float im_feat = 0.f;
    for (int j = inst->band_begin[b]; j < inst->band_end[b]; ++j) {
      const float w = inst->hi[b][j];
      if (w == 0.f) {
        continue;
      }
      mag_feat += w * high_feat[0][j];
      re_feat += w * high_feat[1][j];
      im_feat += w * high_feat[2][j];
    }
    inst->feat[0][kLow + b] = mag_feat;
    inst->feat[1][kLow + b] = re_feat;
    inst->feat[2][kLow + b] = im_feat;
  }

  float flat[3 * kBands];
  if (inst->bands_nhwc) {
    for (int f = 0; f < kBands; ++f) {
      for (int c = 0; c < 3; ++c) {
        flat[f * 3 + c] = inst->feat[c][f];
      }
    }
  } else {
    for (int c = 0; c < 3; ++c) {
      for (int f = 0; f < kBands; ++f) {
        flat[c * kBands + f] = inst->feat[c][f];
      }
    }
  }
  write_quant(inst->bands_in, flat, 3 * kBands);
  inst->model->run(inst->run_mode);

  dl::TensorBase* mask_tensor = inst->mask_out;
  {
    const float scale = std::ldexp(1.f, mask_tensor->get_exponent());
    if (mask_tensor->get_dtype() == dl::DATA_TYPE_INT16) {
      const auto* mq = mask_tensor->get_element_ptr<int16_t>();
      for (int f = 0; f < kBands; ++f) {
        if (inst->mask_nchw) {
          inst->mask[f][0] = mq[f] * scale;
          inst->mask[f][1] = mq[kBands + f] * scale;
        } else {
          inst->mask[f][0] = mq[2 * f] * scale;
          inst->mask[f][1] = mq[2 * f + 1] * scale;
        }
      }
    } else if (mask_tensor->get_dtype() == dl::DATA_TYPE_INT8) {
      const auto* mq = mask_tensor->get_element_ptr<int8_t>();
      for (int f = 0; f < kBands; ++f) {
        if (inst->mask_nchw) {
          inst->mask[f][0] = mq[f] * scale;
          inst->mask[f][1] = mq[kBands + f] * scale;
        } else {
          inst->mask[f][0] = mq[2 * f] * scale;
          inst->mask[f][1] = mq[2 * f + 1] * scale;
        }
      }
    } else {
      const auto* mq = mask_tensor->get_element_ptr<float>();
      for (int f = 0; f < kBands; ++f) {
        if (inst->mask_nchw) {
          inst->mask[f][0] = mq[f];
          inst->mask[f][1] = mq[kBands + f];
        } else {
          inst->mask[f][0] = mq[2 * f];
          inst->mask[f][1] = mq[2 * f + 1];
        }
      }
    }
  }
  carry_states(inst);

  const float observation_adding = inst->observation_adding;
  const bool apply_oa = observation_adding > 0.0f;
  const float keep = 1.0f - observation_adding;
  for (int f = 0; f < kLow; ++f) {
    float mr = inst->mask[f][0];
    float mi = inst->mask[f][1];
    if (apply_oa) {
      mr = keep * mr + observation_adding;
      mi = keep * mi;
    }
    inst->filtered[f].r = inst->spec[f].r * mr - inst->spec[f].i * mi;
    inst->filtered[f].i = inst->spec[f].r * mi + inst->spec[f].i * mr;
  }
  for (int j = 0; j < 192; ++j) {
    float mr = 0.f;
    float mi = 0.f;
    for (int b = inst->expand_begin[j]; b < inst->expand_end[j]; ++b) {
      const float w = inst->hi[b][j];
      if (w == 0.f) {
        continue;
      }
      mr += w * inst->mask[kLow + b][0];
      mi += w * inst->mask[kLow + b][1];
    }
    if (apply_oa) {
      mr = keep * mr + observation_adding;
      mi = keep * mi;
    }
    const int f = kLow + j;
    inst->filtered[f].r = inst->spec[f].r * mr - inst->spec[f].i * mi;
    inst->filtered[f].i = inst->spec[f].r * mi + inst->spec[f].i * mr;
  }
  inst->filtered[0].i = 0.f;
  inst->filtered[kBins - 1].i = 0.f;
  kiss_fftri(inst->inv, inst->filtered, inst->timebuf);

  const float inv_n = 1.f / static_cast<float>(kFft);
  for (int i = 0; i < kFft; ++i) {
    const float frame = inst->timebuf[i] * inv_n * inst->window[i];
    inst->ola_y[i] += frame;
    inst->ola_w[i] += inst->window[i] * inst->window[i];
  }
  if (emit && out_pcm16 != nullptr) {
    for (int i = 0; i < kHop; ++i) {
      const float denom = std::max(inst->ola_w[i], 1e-8f);
      out_pcm16[i] = detail::to_pcm16(static_cast<double>(inst->ola_y[i] / denom));
    }
  }
  for (int i = 0; i < kHop; ++i) {
    inst->ola_y[i] = inst->ola_y[i + kHop];
    inst->ola_y[i + kHop] = 0.f;
    inst->ola_w[i] = inst->ola_w[i + kHop];
    inst->ola_w[i + kHop] = 0.f;
  }
}

Status initialize_instance(Instance* inst, const Config& config) noexcept {
  inst->run_mode = to_runtime_mode(config.runtime_mode);
  inst->observation_adding = config.observation_adding;

  inst->fwd_bytes = kiss_cfg_bytes(0);
  inst->fwd_mem = inst->allocator.alloc(inst->fwd_bytes, false, inst->allocator.ctx);
  if (inst->fwd_mem == nullptr) {
    return Status::kOutOfMemory;
  }
  if (!is_aligned(inst->fwd_mem)) {
    return Status::kInvalidArg;
  }
  inst->fwd = kiss_fftr_alloc(kFft, 0, inst->fwd_mem, &inst->fwd_bytes);
  if (inst->fwd == nullptr) {
    return Status::kOutOfMemory;
  }

  inst->inv_bytes = kiss_cfg_bytes(1);
  inst->inv_mem = inst->allocator.alloc(inst->inv_bytes, false, inst->allocator.ctx);
  if (inst->inv_mem == nullptr) {
    return Status::kOutOfMemory;
  }
  if (!is_aligned(inst->inv_mem)) {
    return Status::kInvalidArg;
  }
  inst->inv = kiss_fftr_alloc(kFft, 1, inst->inv_mem, &inst->inv_bytes);
  if (inst->inv == nullptr) {
    return Status::kOutOfMemory;
  }

  inst->model_mem = inst->allocator.alloc(sizeof(dl::Model), true, inst->allocator.ctx);
  if (inst->model_mem == nullptr) {
    return Status::kOutOfMemory;
  }
  if (!is_aligned(inst->model_mem)) {
    return Status::kInvalidArg;
  }
  if (config.model_source == ModelSource::kFlashPartition) {
    inst->model = new (inst->model_mem)
        dl::Model(config.partition_label, fbs::MODEL_LOCATION_IN_FLASH_PARTITION,
                  static_cast<int>(config.arena_bytes), dl::MEMORY_MANAGER_GREEDY, nullptr,
                  config.param_copy);
  } else {
    inst->model = new (inst->model_mem)
        dl::Model(static_cast<const char*>(config.model_buffer),
                  fbs::MODEL_LOCATION_IN_FLASH_RODATA, static_cast<int>(config.arena_bytes),
                  dl::MEMORY_MANAGER_GREEDY, nullptr, config.param_copy);
  }

  const Status status = bind_ports(inst);
  if (status != Status::kOk) {
    return status;
  }
  init_window_and_erb(inst);
  clear_states(inst);
  inst->frames = 0;
  inst->primed = false;
  inst->flushed = false;
  // Execute the zero-input causal burn-in here, while the caller is still in
  // create_and_init(). This moves every ESP-DL GRU lazy allocation out of the
  // real-time path and leaves the instance ready for a single-inference first
  // process_256() call. It also matches Python StreamingLBMCRN's burn-in
  // state; the first real hop is still frame 1 and is discarded.
  process_frame(inst, nullptr, nullptr, false);
  return Status::kOk;
}

}  // namespace

const char* component_version() noexcept { return LBMCRN_COMPONENT_VERSION; }

const char* model_identity() noexcept { return kFrozenModelIdentity; }

ResourceRequirements query_resources() noexcept {
  ResourceRequirements out{};
  out.backend = "esp-idf-espdl-int16";
  out.state_bytes = sizeof(Instance) + sizeof(dl::Model);
  out.psram_workspace_bytes = 279656;
  out.internal_sram_bytes = 560 + kiss_cfg_bytes(0) + kiss_cfg_bytes(1);
  out.model_package_bytes = kInt16PackageBytes;
  out.notes =
      "ESP-IDF/ESP-DL INT16 target backend. state_bytes is the per-instance "
      "DSP/OLA/ERB state plus the dl::Model object allocated through "
      "Config::allocator. PSRAM/SRAM figures are the measured cold-start "
      "deltas for the frozen package on XIAO ESP32-S3 in the probe scope "
      "(not full-application usage); small per-instance state-snapshot "
      "buffers are additionally allocated in internal RAM at create time.";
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

  const Status status = initialize_instance(inst, config);
  if (status != Status::kOk) {
    release_allocations(inst);
    allocator.free(self_mem, allocator.ctx);
    return status;
  }
  inst->initialized = true;
  *out_inst = inst;
  return Status::kOk;
}

Status reset(Instance* inst) noexcept {
  if (inst == nullptr || !inst->initialized) {
    return Status::kNotInitialized;
  }
  std::memset(inst->prev, 0, sizeof(inst->prev));
  std::memset(inst->ola_y, 0, sizeof(inst->ola_y));
  std::memset(inst->ola_w, 0, sizeof(inst->ola_w));
  inst->frames = 0;
  inst->primed = false;
  inst->flushed = false;
  clear_states(inst);
  // Replay the same zero-input burn-in used by create_and_init so reset()
  // restores an identical post-burn-in model/OLA state without allocating.
  process_frame(inst, nullptr, nullptr, false);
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
  if (inst->primed && out_pcm16 == nullptr) {
    return Status::kInvalidArg;
  }

  if (!inst->primed) {
    // The zero-input burn-in was already executed by create_and_init()/reset().
    // Run only the first real frame [0, hop0] and discard its output, keeping
    // the Python StreamingLBMCRN one-hop alignment.
    process_frame(inst, in_pcm16, nullptr, false);
    inst->primed = true;
    inst->frames += 1u;
    *out_samples = 0;
    if (out_pcm16 != nullptr) {
      std::memset(out_pcm16, 0, kHopSamples * sizeof(int16_t));
    }
    return Status::kOk;
  }

  process_frame(inst, in_pcm16, out_pcm16, true);
  inst->frames += 1u;
  *out_samples = kHopSamples;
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
    std::memset(inst->ola_y, 0, sizeof(inst->ola_y));
    std::memset(inst->ola_w, 0, sizeof(inst->ola_w));
    inst->flushed = true;
    return Status::kOk;
  }
  if (out_pcm16 == nullptr) {
    return Status::kInvalidArg;
  }
  for (int i = 0; i < kHop; ++i) {
    const float denom = std::max(inst->ola_w[i], 1e-8f);
    out_pcm16[i] = detail::to_pcm16(static_cast<double>(inst->ola_y[i] / denom));
  }
  std::memset(inst->ola_y, 0, sizeof(inst->ola_y));
  std::memset(inst->ola_w, 0, sizeof(inst->ola_w));
  inst->flushed = true;
  *out_samples = kHopSamples;
  return Status::kOk;
}

void destroy(Instance* inst) noexcept {
  if (inst == nullptr) {
    return;
  }
  const Allocator allocator = inst->allocator;
  void* self_mem = inst->self_mem;
  release_allocations(inst);
  inst->initialized = false;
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
  *out_count = 0;
  *out_exponent = 0;
  if (inst->mask_out == nullptr ||
      inst->mask_out->get_dtype() != dl::DATA_TYPE_INT16) {
    return Status::kUnsupported;
  }
  if (capacity < kMaskInt16Values) {
    return Status::kInvalidArg;
  }
  const auto* q = inst->mask_out->get_element_ptr<int16_t>();
  for (size_t f = 0; f < kMaskBands; ++f) {
    if (inst->mask_nchw) {
      out_codes[f] = q[f];
      out_codes[kMaskBands + f] = q[kMaskBands + f];
    } else {
      out_codes[f] = q[2 * f];
      out_codes[kMaskBands + f] = q[2 * f + 1];
    }
  }
  *out_count = kMaskInt16Values;
  *out_exponent = inst->mask_out->get_exponent();
  return Status::kOk;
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

#endif  // ESP_PLATFORM