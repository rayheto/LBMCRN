#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_dir="$script_dir/firmware"
build_dir="${LBMCRN_BUILD_DIR:-$script_dir/build}"

: "${IDF_PATH:?Source ESP-IDF 5.5 (export.sh) before running this script}"

# The firmware/CMakeLists.txt defaults already encode the r5 recipe; repeat it
# here so the build command is self-documenting and immune to stale caches.
idf.py -C "$project_dir" -B "$build_dir" \
    -D CAP2_BUILD_MODE=release \
    -D CAP2_GRU_INTERNAL=1 -D CAP2_GRU_MEM_PROFILE=all_psram \
    -D CAP2_GRU_SHARED_LUT=1 -D CAP2_GRU_BATCH=1 -D CAP2_GRU_TILE=8 \
    -D CAP2_FAST_QUANT=1 -D CAP2_FAST_TRANSPOSE=1 \
    -D CAP2_CONCAT_FAST=1 -D CAP2_VIEW_TRANSPOSE=1 \
    -D CAP2_MIX_GEMV=2 -D CAP2_TIMEFC_UNPACK=1 -D CAP2_LUT_FAST=1 \
    -D LBMCRN_BENCH_DUMP_MASK="${LBMCRN_BENCH_DUMP_MASK:-0}" \
    -D LBMCRN_BENCH_DUMP_PCM="${LBMCRN_BENCH_DUMP_PCM:-0}" \
    "$@"