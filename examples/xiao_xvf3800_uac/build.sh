#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_dir="$script_dir/firmware"
build_dir="${LBMCRN_BUILD_DIR:-$script_dir/build}"

: "${IDF_PATH:?Source ESP-IDF 5.5 (export.sh) before running this script}"

idf.py -C "$project_dir" -B "$build_dir" "$@"
