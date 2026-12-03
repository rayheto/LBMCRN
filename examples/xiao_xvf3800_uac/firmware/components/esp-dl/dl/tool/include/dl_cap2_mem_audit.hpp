#pragma once

// One-time allocation audit for the GRU RAM-placement experiment.
//
// It reports where each GRU array actually lives (pointer test, not the
// requested caps), its requested and heap-reported block size, alignment and
// sharing.  Logging happens once during model construction / first frame and
// never inside the per-frame path.  Explicit PSRAM placements abort on a
// failed or internal placement instead of silently continuing, because the
// project disables assert().

#ifdef CAP2_MEM_AUDIT

#include <cstdint>
#include <cstdlib>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_memory_utils.h"

namespace dl {
namespace cap2mem {

inline const char *region(const void *p)
{
    if (p == nullptr) {
        return "null";
    }
    if (esp_ptr_internal(p)) {
        return "INTERNAL";
    }
    if (esp_ptr_external_ram(p)) {
        return "PSRAM";
    }
    return "OTHER";
}

inline void report(const char *node, const char *role, const void *p, size_t req, uint32_t caps,
                   int exponent = 0, int shared = -1)
{
    unsigned actual = p ? (unsigned)heap_caps_get_allocated_size((void *)p) : 0;
    ESP_LOGI("CAP2MEM",
             "node=%s role=%s req=%u actual=%u ptr=%p region=%s caps=0x%x exp=%d shared=%d align=%u",
             node, role, (unsigned)req, actual, p, region(p), (unsigned)caps, exponent, shared,
             (unsigned)(p ? ((uintptr_t)p & 15) : 0));
}

inline void require(const void *p, const char *role, size_t bytes, bool external)
{
    if (p == nullptr || (external && !esp_ptr_external_ram(p))) {
        ESP_LOGE("CAP2MEM", "require FAILED node_role=%s bytes=%u ptr=%p region=%s external=%d", role,
                 (unsigned)bytes, p, region(p), (int)external);
        abort();
    }
}

} // namespace cap2mem
} // namespace dl

#endif // CAP2_MEM_AUDIT