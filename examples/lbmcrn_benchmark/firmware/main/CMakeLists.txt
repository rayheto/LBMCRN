idf_component_register(
    SRCS "main.cpp"
    INCLUDE_DIRS "."
    REQUIRES lbmcrn esp_timer esp_psram esp_hw_support esp_driver_usb_serial_jtag
)

# Support both Kconfig (menuconfig / sdkconfig.defaults) and legacy
# -DLBMCRN_BENCH_DUMP_MASK=1 / -DLBMCRN_BENCH_DUMP_PCM=1 CMake overrides.
if(DEFINED LBMCRN_BENCH_DUMP_MASK)
    if(LBMCRN_BENCH_DUMP_MASK)
        target_compile_definitions(${COMPONENT_LIB} PRIVATE LBMCRN_BENCH_DUMP_MASK=1)
    else()
        target_compile_definitions(${COMPONENT_LIB} PRIVATE LBMCRN_BENCH_DUMP_MASK=0)
    endif()
elseif(CONFIG_LBMCRN_BENCH_DUMP_MASK)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE LBMCRN_BENCH_DUMP_MASK=1)
endif()

if(DEFINED LBMCRN_BENCH_DUMP_PCM)
    if(LBMCRN_BENCH_DUMP_PCM)
        target_compile_definitions(${COMPONENT_LIB} PRIVATE LBMCRN_BENCH_DUMP_PCM=1)
    else()
        target_compile_definitions(${COMPONENT_LIB} PRIVATE LBMCRN_BENCH_DUMP_PCM=0)
    endif()
elseif(CONFIG_LBMCRN_BENCH_DUMP_PCM)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE LBMCRN_BENCH_DUMP_PCM=1)
endif()
