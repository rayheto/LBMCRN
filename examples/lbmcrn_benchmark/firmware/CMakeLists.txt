cmake_minimum_required(VERSION 3.16)

# Pure-inference benchmark for components/lbmcrn. No I2S, USB audio, GPIO or
# board task bindings. The vendored dependencies live at the repository root.
set(PROJECT_VER "lbmcrn-benchmark")
get_filename_component(LBMCRN_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
list(APPEND EXTRA_COMPONENT_DIRS "${LBMCRN_REPO_ROOT}/components")

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(lbmcrn_benchmark)

if(NOT IDF_TARGET STREQUAL "esp32s3")
    message(FATAL_ERROR "This benchmark targets esp32s3; the vendored ESP-DL archive is esp32s3-only")
endif()

# r5 recipe: release build, all_psram GRU placement, shared LUTs, batched GRU,
# hardware quantisation, tiled transpose, inline concat, view transpose,
# grouped mix GEMV, unpacked time_fc and the branchless LUT getter.

set(CAP2_BUILD_MODE "release" CACHE STRING "release|timing|capture")
if(CAP2_BUILD_MODE STREQUAL "timing")
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_BUILD_TIMING=1" APPEND)
elseif(CAP2_BUILD_MODE STREQUAL "capture")
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_BUILD_CAPTURE=1" APPEND)
elseif(NOT CAP2_BUILD_MODE STREQUAL "release")
    message(FATAL_ERROR "CAP2_BUILD_MODE must be release, timing or capture")
endif()
message(STATUS "CAP2_BUILD_MODE=${CAP2_BUILD_MODE}")

set(CAP2_WINDOW_COMPUTED "0" CACHE STRING "0=frozen reference window, 1=legacy double-cosine")
if(CAP2_WINDOW_COMPUTED)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_WINDOW_COMPUTED=1" APPEND)
endif()
message(STATUS "CAP2_WINDOW_COMPUTED=${CAP2_WINDOW_COMPUTED}")

set(CAP2_GRU_INTERNAL "1" CACHE STRING "1=GRU hot data in internal RAM")
if(CAP2_GRU_INTERNAL)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_GRU_INTERNAL=1" APPEND)
endif()
message(STATUS "CAP2_GRU_INTERNAL=${CAP2_GRU_INTERNAL}")

set(CAP2_GRU_MEM_PROFILE "all_psram" CACHE STRING "internal|lut_psram|all_psram")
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

idf_build_set_property(COMPILE_DEFINITIONS "CAP2_MEM_AUDIT=1" APPEND)

set(CAP2_GRU_SHARED_LUT "1" CACHE STRING "1=share identical GRU LUTs")
if(CAP2_GRU_SHARED_LUT)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_GRU_SHARED_LUT=1" APPEND)
endif()
message(STATUS "CAP2_GRU_SHARED_LUT=${CAP2_GRU_SHARED_LUT}")

set(CAP2_GRU_BATCH "1" CACHE STRING "1=batch GRU subbands")
if(CAP2_GRU_BATCH)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_GRU_BATCH=1" APPEND)
endif()
message(STATUS "CAP2_GRU_BATCH=${CAP2_GRU_BATCH}")

set(CAP2_FAST_QUANT "1" CACHE STRING "1=hardware floor + exact reciprocal in write_quant")
if(CAP2_FAST_QUANT)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_FAST_QUANT=1" APPEND)
endif()
message(STATUS "CAP2_FAST_QUANT=${CAP2_FAST_QUANT}")

set(CAP2_FAST_TRANSPOSE "1" CACHE STRING "1=tiled int16 swap transpose")
if(CAP2_FAST_TRANSPOSE)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_FAST_TRANSPOSE=1" APPEND)
endif()
message(STATUS "CAP2_FAST_TRANSPOSE=${CAP2_FAST_TRANSPOSE}")

set(CAP2_I2S "0" CACHE STRING "unused in the pure-inference benchmark")
set(CAP2_MATMUL_GEMM "0" CACHE STRING "1=fold rank-2-weight MatMul into one native GEMM")
if(CAP2_MATMUL_GEMM)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_MATMUL_GEMM=1" APPEND)
endif()
message(STATUS "CAP2_MATMUL_GEMM=${CAP2_MATMUL_GEMM}")

set(CAP2_GRU_TILE "8" CACHE STRING "GRU subbands per batch tile (4/8/16/32)")
idf_build_set_property(COMPILE_DEFINITIONS "CAP2_GRU_TILE=${CAP2_GRU_TILE}" APPEND)
message(STATUS "CAP2_GRU_TILE=${CAP2_GRU_TILE}")

set(CAP2_CTRL_PRIO "5" CACHE STRING "unused in the pure-inference benchmark")
idf_build_set_property(COMPILE_DEFINITIONS "CAP2_CTRL_PRIO=${CAP2_CTRL_PRIO}" APPEND)

set(CAP2_VIEW_TRANSPOSE "1" CACHE STRING "1=copy/gather transposes that only move size-1 axes")
if(CAP2_VIEW_TRANSPOSE)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_VIEW_TRANSPOSE=1" APPEND)
endif()
message(STATUS "CAP2_VIEW_TRANSPOSE=${CAP2_VIEW_TRANSPOSE}")

set(CAP2_CONCAT_FAST "1" CACHE STRING "1=inline 1/2-element concat copies")
if(CAP2_CONCAT_FAST)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_CONCAT_FAST=1" APPEND)
endif()
message(STATUS "CAP2_CONCAT_FAST=${CAP2_CONCAT_FAST}")

set(CAP2_TIMEFC_UNPACK "1" CACHE STRING "1=unpack (N/8)HWC8 time_fc weight and use native GEMM")
if(CAP2_TIMEFC_UNPACK)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_TIMEFC_UNPACK=1" APPEND)
endif()
message(STATUS "CAP2_TIMEFC_UNPACK=${CAP2_TIMEFC_UNPACK}")

set(CAP2_LUT_FAST "1" CACHE STRING "1=branchless clamped GRU LUT getter")
if(CAP2_LUT_FAST)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_LUT_FAST=1" APPEND)
endif()
message(STATUS "CAP2_LUT_FAST=${CAP2_LUT_FAST}")

set(CAP2_GRU_DIAG "0" CACHE STRING "diagnostic only: skip LUT lookups")
if(CAP2_GRU_DIAG)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_GRU_DIAG=1" APPEND)
endif()

set(CAP2_MIX_GEMV "2" CACHE STRING "1=grouped 16-channel mix MatMul dot products")
if(CAP2_MIX_GEMV)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_MIX_GEMV=${CAP2_MIX_GEMV}" APPEND)
endif()
message(STATUS "CAP2_MIX_GEMV=${CAP2_MIX_GEMV}")

set(CAP2_GRU_FUSE_GATES "0" CACHE STRING "1=fuse bias into gate/candidate computation")
if(CAP2_GRU_FUSE_GATES)
    idf_build_set_property(COMPILE_DEFINITIONS "CAP2_GRU_FUSE_GATES=1" APPEND)
endif()
message(STATUS "CAP2_GRU_FUSE_GATES=${CAP2_GRU_FUSE_GATES}")

set(CAP2_I2S_POLY3 "0" CACHE STRING "unused in the pure-inference benchmark")

# Provenance string printed at boot (no spaces, so it survives the compiler command line).
set(CAP2_BUILD_DESC "${CAP2_BUILD_MODE},gui=${CAP2_GRU_INTERNAL},gls=${CAP2_GRU_SHARED_LUT},gb=${CAP2_GRU_BATCH},gtile=${CAP2_GRU_TILE},fq=${CAP2_FAST_QUANT},ft=${CAP2_FAST_TRANSPOSE},cf=${CAP2_CONCAT_FAST},vt=${CAP2_VIEW_TRANSPOSE},gemv=${CAP2_MIX_GEMV},fc=${CAP2_TIMEFC_UNPACK},i2s=0,poly3=0,ctrl=${CAP2_CTRL_PRIO},lut=${CAP2_LUT_FAST},gmp=${CAP2_GRU_MEM_PROFILE},audit=1")
idf_build_set_property(COMPILE_DEFINITIONS "CAP2_BUILD_DESC=\"${CAP2_BUILD_DESC}\"" APPEND)
message(STATUS "CAP2_BUILD_DESC=${CAP2_BUILD_DESC}")
# Optional numeric-verification dumps. Both default off so normal benchmark
# output stays compact; they are printed after phase 1 and never affect the
# measured real-time path.
set(LBMCRN_BENCH_DUMP_MASK "0" CACHE STRING "1=dump 64x258 INT16 mask codes over UART")
if(LBMCRN_BENCH_DUMP_MASK)
    idf_build_set_property(COMPILE_DEFINITIONS "LBMCRN_BENCH_DUMP_MASK=1" APPEND)
endif()
message(STATUS "LBMCRN_BENCH_DUMP_MASK=${LBMCRN_BENCH_DUMP_MASK}")

set(LBMCRN_BENCH_DUMP_PCM "0" CACHE STRING "1=dump phase-1 PCM16 output over UART")
if(LBMCRN_BENCH_DUMP_PCM)
    idf_build_set_property(COMPILE_DEFINITIONS "LBMCRN_BENCH_DUMP_PCM=1" APPEND)
endif()
message(STATUS "LBMCRN_BENCH_DUMP_PCM=${LBMCRN_BENCH_DUMP_PCM}")
