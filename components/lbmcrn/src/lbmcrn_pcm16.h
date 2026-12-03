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