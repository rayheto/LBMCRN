#ifdef CAP2_BUILD_TIMING

#include "dl_cap2_profile.hpp"
#include "esp_cpu.h"
#include <cstring>

namespace dl {
namespace cap2 {

volatile uint32_t g_node_cycles[kMaxNodes];
volatile uint32_t g_node_calls[kMaxNodes];
volatile uint32_t g_node_depth = 0;
volatile uint32_t g_gru_cycles[kGruSteps];
volatile uint32_t g_gru_calls[kGruSteps];

static uint32_t s_start[kMaxNodes];

uint32_t now()
{
    return (uint32_t)esp_cpu_get_cycle_count();
}

void reset()
{
    std::memset((void *)g_node_cycles, 0, sizeof(g_node_cycles));
    std::memset((void *)g_node_calls, 0, sizeof(g_node_calls));
    std::memset((void *)g_gru_cycles, 0, sizeof(g_gru_cycles));
    std::memset((void *)g_gru_calls, 0, sizeof(g_gru_calls));
    std::memset(s_start, 0, sizeof(s_start));
    g_node_depth = 0;
}

void node_begin(int i)
{
    if (i >= 0 && i < kMaxNodes) {
        s_start[i] = now();
        ++g_node_calls[i];
    }
}

void node_end(int i)
{
    if (i >= 0 && i < kMaxNodes) {
        g_node_cycles[i] += now() - s_start[i];
    }
}

void gru_step(int step, uint32_t cycles)
{
    if (step >= 0 && step < kGruSteps) {
        g_gru_cycles[step] += cycles;
        ++g_gru_calls[step];
    }
}

}  // namespace cap2
}  // namespace dl

#endif