#pragma once

// PCM16 conversion shared by the host reference and ESP-IDF target backends.
//
// Contract (CONTEXT §7 / evaluation): clip(rint(float64(y) * 32768), -32768,
// 32767). `std::rint` uses the current rounding mode, which is
// round-to-nearest-ties-to-even by default on both host and Xtensa.

#include <cmath>
#include <cstdint>

namespace lbmcrn {
namespace detail {

inline int16_t to_pcm16(double y) noexcept {
  // NaN must not reach the static_cast (it would be undefined behaviour).
  // The comparisons below also map +Inf and -Inf to the saturation limits.
  if (std::isnan(y)) {
    return 0;
  }
  if (y >= 1.0) {
    return 32767;
  }
  if (y <= -1.0) {
    return -32768;
  }
  double v = std::rint(y * 32768.0);
  if (v > 32767.0) {
    v = 32767.0;
  }
  if (v < -32768.0) {
    v = -32768.0;
  }
  return static_cast<int16_t>(v);
}

}  // namespace detail
}  // namespace lbmcrn