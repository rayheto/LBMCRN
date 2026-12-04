cmake_minimum_required(VERSION 3.16)

# Pure-inference benchmark for components/lbmcrn (resolved via Component Manager).
set(PROJECT_VER "lbmcrn-benchmark")

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(lbmcrn_benchmark)
