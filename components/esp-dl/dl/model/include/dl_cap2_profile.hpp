// Compile-time hooks for TIMING build: per-node and per-GRU-step cycle accounting.
// Only compiled into the TIMING build; RELEASE and CAPTURE define nothing here.
#pragma once

#ifdef CAP2_BUILD_TIMING

#include <cstdint>

namespace dl {
namespace cap2 {

constexpr int kMaxNodes = 256;
constexpr int kGruSteps = 8;

extern volatile uint32_t g_node_cycles[kMaxNodes];
extern volatile uint32_t g_node_calls[kMaxNodes];
extern volatile uint32_t g_node_depth;  // reentrancy guard
extern volatile uint32_t g_gru_cycles[kGruSteps];
extern volatile uint32_t g_gru_calls[kGruSteps];

void reset();
void node_begin(int i);
void node_end(int i);
void gru_step(int step, uint32_t cycles);
uint32_t now();

}  // namespace cap2
}  // namespace dl

#endif