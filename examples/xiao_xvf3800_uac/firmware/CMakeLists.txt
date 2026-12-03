cmake_minimum_required(VERSION 3.16)

# Non-vendored third-party components are pinned in main/idf_component.yml. The
# component manager materialises them under managed_components/ on the first
# build; that directory is generated and not tracked. ESP-DL (with the r5
# kernel/placement patches), kissfft and the patched usb_device_uac are
# vendored under components/.
set(PROJECT_VER "xvf16-uac-r5")

# Single source of truth for the vendored dependencies: components/esp-dl,
# components/kissfft and components/lbmcrn live at the repository root. The
# board-specific usb_device_uac component stays under firmware/components.
get_filename_component(LBMCRN_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
list(APPEND EXTRA_COMPONENT_DIRS "${LBMCRN_REPO_ROOT}/components")

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(lbmcrn_xvf16_uac)

if(NOT IDF_TARGET STREQUAL "esp32s3")
    message(FATAL_ERROR "This example targets esp32s3; the vendored ESP-DL archive is esp32s3-only")
endif()

# Build mode is a fixed switch over one source tree.
# release : no tracing; deployment build used for measurements
# timing  : per-node and per-GRU-step cycle accounting, in-RAM aggregation
# capture : per-stage tensor snapshots for audio error localization
set(CAP2_BUILD_MODE "release" CACHE STRING "release|timing|capture")
if(CAP2_BUILD_MODE STREQUAL "timing")
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_BUILD_TIMING=1" APPEND)
elseif(CAP2_BUILD_MODE STREQUAL "capture")
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_BUILD_CAPTURE=1" APPEND)
elseif(NOT CAP2_BUILD_MODE STREQUAL "release")
    message(FATAL_ERROR "CAP2_BUILD_MODE must be release, timing or capture")
endif()
message(STATUS "CAP2_BUILD_MODE=${CAP2_BUILD_MODE}")

# A/B switch for the analysis window source. Default uses the frozen PyTorch
# reference coefficients; set to 1 to restore the legacy double-cosine version.
set(CAP2_WINDOW_COMPUTED "0" CACHE STRING "0=frozen reference window, 1=legacy double-cosine")
if(CAP2_WINDOW_COMPUTED)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_WINDOW_COMPUTED=1" APPEND)
endif()
message(STATUS "CAP2_WINDOW_COMPUTED=${CAP2_WINDOW_COMPUTED}")

# Keep GRU hot state, gate tables and gate outputs in internal RAM.
set(CAP2_GRU_INTERNAL "0" CACHE STRING "1=GRU hot data in internal RAM")
if(CAP2_GRU_INTERNAL)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_GRU_INTERNAL=1" APPEND)
endif()
message(STATUS "CAP2_GRU_INTERNAL=${CAP2_GRU_INTERNAL}")

# GRU RAM-placement profile (gru-memory-v1).  The profile overrides
# CAP2_GRU_INTERNAL for every GRU array it covers, so no allocation is left on
# the legacy macro:
#   internal   : v3 layout (shared LUT + hot work arrays in internal RAM)
#   lut_psram  : shared sigmoid/tanh tables in PSRAM, hot work arrays internal
#   all_psram  : shared tables and all GRU work arrays explicitly in PSRAM
set(CAP2_GRU_MEM_PROFILE "internal" CACHE STRING "internal|lut_psram|all_psram")
if(CAP2_GRU_MEM_PROFILE STREQUAL "internal")
    message(STATUS "CAP2_GRU_MEM_PROFILE=internal (legacy CAP2_GRU_INTERNAL decides placement)")
elseif(CAP2_GRU_MEM_PROFILE STREQUAL "lut_psram")
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_GRU_LUT_PSRAM=1" APPEND)
elseif(CAP2_GRU_MEM_PROFILE STREQUAL "all_psram")
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_GRU_LUT_PSRAM=1" APPEND)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_GRU_HOT_PSRAM=1" APPEND)
else()
    message(FATAL_ERROR "CAP2_GRU_MEM_PROFILE must be internal, lut_psram or all_psram")
endif()
if(NOT CAP2_GRU_MEM_PROFILE STREQUAL "internal" AND CAP2_GRU_INTERNAL)
    message(STATUS "CAP2_GRU_MEM_PROFILE=${CAP2_GRU_MEM_PROFILE} overrides CAP2_GRU_INTERNAL for GRU arrays")
endif()
message(STATUS "CAP2_GRU_MEM_PROFILE=${CAP2_GRU_MEM_PROFILE}")

# One-time allocation audit (actual pointer region, block size, sharing).
idf_build_set_property(COMPILE_DEFINITIONS "CAP2_MEM_AUDIT=1" APPEND)

# Share the identical sigmoid/tanh tables between GRU nodes (same gate exponent).
set(CAP2_GRU_SHARED_LUT "0" CACHE STRING "1=share identical GRU LUTs")
if(CAP2_GRU_SHARED_LUT)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_GRU_SHARED_LUT=1" APPEND)
endif()
message(STATUS "CAP2_GRU_SHARED_LUT=${CAP2_GRU_SHARED_LUT}")

# Batch eight subband streams per native KN matmul tile.
set(CAP2_GRU_BATCH "0" CACHE STRING "1=batch GRU subbands")
if(CAP2_GRU_BATCH)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_GRU_BATCH=1" APPEND)
endif()
message(STATUS "CAP2_GRU_BATCH=${CAP2_GRU_BATCH}")

# Power-of-two multiply and hardware floor for input quantisation.
set(CAP2_FAST_QUANT "0" CACHE STRING "1=hardware floor + exact reciprocal in write_quant")
if(CAP2_FAST_QUANT)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_FAST_QUANT=1" APPEND)
endif()
message(STATUS "CAP2_FAST_QUANT=${CAP2_FAST_QUANT}")

# Tiled two-axis transpose for int16 layout nodes.
set(CAP2_FAST_TRANSPOSE "0" CACHE STRING "1=tiled int16 swap transpose")
if(CAP2_FAST_TRANSPOSE)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_FAST_TRANSPOSE=1" APPEND)
endif()
message(STATUS "CAP2_FAST_TRANSPOSE=${CAP2_FAST_TRANSPOSE}")

# Real I2S transport (XVF3800 48 kHz slave, ch1 in). Adds driver + 3:1 resampler.
set(CAP2_I2S "0" CACHE STRING "1=build real I2S mode")
if(CAP2_I2S)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_I2S=1" APPEND)
endif()
message(STATUS "CAP2_I2S=${CAP2_I2S}")
# Additional performance options
set(CAP2_MATMUL_GEMM "0" CACHE STRING "1=fold rank-2-weight MatMul into one native GEMM")
if(CAP2_MATMUL_GEMM)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_MATMUL_GEMM=1" APPEND)
endif()
message(STATUS "CAP2_MATMUL_GEMM=${CAP2_MATMUL_GEMM}")

set(CAP2_GRU_TILE "8" CACHE STRING "GRU subbands per batch tile (4/8/16/32)")
idf_build_set_property(COMPILE_DEFINITIONS "CAP2_GRU_TILE=${CAP2_GRU_TILE}" APPEND)
message(STATUS "CAP2_GRU_TILE=${CAP2_GRU_TILE}")

set(CAP2_CTRL_PRIO "5" CACHE STRING "I2S control probe task priority")
idf_build_set_property(COMPILE_DEFINITIONS "CAP2_CTRL_PRIO=${CAP2_CTRL_PRIO}" APPEND)
message(STATUS "CAP2_CTRL_PRIO=${CAP2_CTRL_PRIO}")

set(CAP2_VIEW_TRANSPOSE "0" CACHE STRING "1=copy/gather transposes that only move size-1 axes")
if(CAP2_VIEW_TRANSPOSE)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_VIEW_TRANSPOSE=1" APPEND)
endif()
message(STATUS "CAP2_VIEW_TRANSPOSE=${CAP2_VIEW_TRANSPOSE}")

set(CAP2_CONCAT_FAST "0" CACHE STRING "1=inline 1/2-element concat copies")
if(CAP2_CONCAT_FAST)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_CONCAT_FAST=1" APPEND)
endif()
message(STATUS "CAP2_CONCAT_FAST=${CAP2_CONCAT_FAST}")

set(CAP2_TIMEFC_UNPACK "0" CACHE STRING "1=unpack (N/8)HWC8 time_fc weight and use native GEMM")
if(CAP2_TIMEFC_UNPACK)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_TIMEFC_UNPACK=1" APPEND)
endif()
message(STATUS "CAP2_TIMEFC_UNPACK=${CAP2_TIMEFC_UNPACK}")

set(CAP2_LUT_FAST "0" CACHE STRING "1=branchless clamped GRU LUT getter")
if(CAP2_LUT_FAST)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_LUT_FAST=1" APPEND)
endif()

set(CAP2_GRU_DIAG "0" CACHE STRING "diagnostic only: skip LUT lookups")
if(CAP2_GRU_DIAG)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_GRU_DIAG=1" APPEND)
endif()

set(CAP2_MIX_GEMV "0" CACHE STRING "1=grouped 16-channel mix MatMul dot products")
if(CAP2_MIX_GEMV)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_MIX_GEMV=${CAP2_MIX_GEMV}" APPEND)
endif()
message(STATUS "CAP2_MIX_GEMV=${CAP2_MIX_GEMV}")

set(CAP2_GRU_FUSE_GATES "0" CACHE STRING "1=fuse bias into gate/candidate computation")
if(CAP2_GRU_FUSE_GATES)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_GRU_FUSE_GATES=1" APPEND)
endif()
message(STATUS "CAP2_GRU_FUSE_GATES=${CAP2_GRU_FUSE_GATES}")

set(CAP2_I2S_POLY3 "0" CACHE STRING "1=three-phase 96-tap upsampling")
if(CAP2_I2S_POLY3)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_I2S_POLY3=1" APPEND)
endif()
message(STATUS "CAP2_I2S_POLY3=${CAP2_I2S_POLY3}")

# Provenance string printed at boot (no spaces, so it survives the compiler command line).
set(CAP2_BUILD_DESC "${CAP2_BUILD_MODE},gui=${CAP2_GRU_INTERNAL},gls=${CAP2_GRU_SHARED_LUT},gb=${CAP2_GRU_BATCH},gtile=${CAP2_GRU_TILE},fq=${CAP2_FAST_QUANT},ft=${CAP2_FAST_TRANSPOSE},cf=${CAP2_CONCAT_FAST},vt=${CAP2_VIEW_TRANSPOSE},gemv=${CAP2_MIX_GEMV},fc=${CAP2_TIMEFC_UNPACK},i2s=${CAP2_I2S},poly3=${CAP2_I2S_POLY3},ctrl=${CAP2_CTRL_PRIO},lut=${CAP2_LUT_FAST},gmp=${CAP2_GRU_MEM_PROFILE},audit=1")
idf_build_set_property(COMPILE_DEFINITIONS "CAP2_BUILD_DESC=\"${CAP2_BUILD_DESC}\"" APPEND)
message(STATUS "CAP2_BUILD_DESC=${CAP2_BUILD_DESC}")
