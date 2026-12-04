cmake_minimum_required(VERSION 3.16)

# XIAO ESP32-S3 + XVF3800 UAC2 microphone example consuming components/lbmcrn
# via the ESP-IDF Component Manager.
set(PROJECT_VER "xvf16-uac-r5")

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(lbmcrn_xvf16_uac)
