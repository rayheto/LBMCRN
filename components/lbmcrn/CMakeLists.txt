# components/lbmcrn
#
# Host builds (plain CMake / unit-test harness) register the contract/reference
# backend; ESP-IDF target builds register the real INT16 backend. The public
# header is dependency-free, so ESP-DL and kissfft stay private.

if(IDF_TARGET)
    idf_component_register(
        SRCS "src/espdl_backend.cpp"
        INCLUDE_DIRS "include"
        PRIV_REQUIRES esp-dl kissfft
    )

    # Apply the Kconfig-driven r5 kernel and GRU placement macros to the
    # ESP-IDF build so both esp-dl and lbmcrn compile with the same recipe.
    # Guard each macro against legacy project-level -DCAP2_* CMake cache
    # overrides so existing examples never see conflicting definitions.
    set(_lbmcrn_cap2_defs "")

    if(NOT DEFINED CAP2_GRU_MEM_PROFILE)
        if(CONFIG_LBMCRN_GRU_MEM_ALL_PSRAM)
            list(APPEND _lbmcrn_cap2_defs "CAP2_GRU_LUT_PSRAM=1" "CAP2_GRU_HOT_PSRAM=1")
        elseif(CONFIG_LBMCRN_GRU_MEM_LUT_PSRAM)
            list(APPEND _lbmcrn_cap2_defs "CAP2_GRU_LUT_PSRAM=1")
        elseif(CONFIG_LBMCRN_GRU_MEM_INTERNAL)
            if(NOT DEFINED CAP2_GRU_INTERNAL)
                list(APPEND _lbmcrn_cap2_defs "CAP2_GRU_INTERNAL=1")
            endif()
        endif()
    endif()

    if(NOT DEFINED CAP2_GRU_SHARED_LUT AND CONFIG_LBMCRN_GRU_SHARED_LUT)
        list(APPEND _lbmcrn_cap2_defs "CAP2_GRU_SHARED_LUT=1")
    endif()
    if(NOT DEFINED CAP2_GRU_BATCH AND CONFIG_LBMCRN_GRU_BATCH)
        list(APPEND _lbmcrn_cap2_defs "CAP2_GRU_BATCH=1")
    endif()
    if(NOT DEFINED CAP2_GRU_TILE AND DEFINED CONFIG_LBMCRN_GRU_TILE)
        list(APPEND _lbmcrn_cap2_defs "CAP2_GRU_TILE=${CONFIG_LBMCRN_GRU_TILE}")
    endif()
    if(NOT DEFINED CAP2_FAST_QUANT AND CONFIG_LBMCRN_FAST_QUANT)
        list(APPEND _lbmcrn_cap2_defs "CAP2_FAST_QUANT=1")
    endif()
    if(NOT DEFINED CAP2_FAST_TRANSPOSE AND CONFIG_LBMCRN_FAST_TRANSPOSE)
        list(APPEND _lbmcrn_cap2_defs "CAP2_FAST_TRANSPOSE=1")
    endif()
    if(NOT DEFINED CAP2_VIEW_TRANSPOSE AND CONFIG_LBMCRN_VIEW_TRANSPOSE)
        list(APPEND _lbmcrn_cap2_defs "CAP2_VIEW_TRANSPOSE=1")
    endif()
    if(NOT DEFINED CAP2_CONCAT_FAST AND CONFIG_LBMCRN_CONCAT_FAST)
        list(APPEND _lbmcrn_cap2_defs "CAP2_CONCAT_FAST=1")
    endif()
    if(NOT DEFINED CAP2_TIMEFC_UNPACK AND CONFIG_LBMCRN_TIMEFC_UNPACK)
        list(APPEND _lbmcrn_cap2_defs "CAP2_TIMEFC_UNPACK=1")
    endif()
    if(NOT DEFINED CAP2_LUT_FAST AND CONFIG_LBMCRN_LUT_FAST)
        list(APPEND _lbmcrn_cap2_defs "CAP2_LUT_FAST=1")
    endif()
    if(NOT DEFINED CAP2_MIX_GEMV AND DEFINED CONFIG_LBMCRN_MIX_GEMV AND CONFIG_LBMCRN_MIX_GEMV GREATER 0)
        list(APPEND _lbmcrn_cap2_defs "CAP2_MIX_GEMV=${CONFIG_LBMCRN_MIX_GEMV}")
    endif()
    if(CONFIG_LBMCRN_MEM_AUDIT)
        list(APPEND _lbmcrn_cap2_defs "CAP2_MEM_AUDIT=1")
    endif()

    if(NOT DEFINED CAP2_BUILD_MODE)
        if(CONFIG_LBMCRN_BUILD_MODE_TIMING)
            list(APPEND _lbmcrn_cap2_defs "CAP2_BUILD_TIMING=1")
        elseif(CONFIG_LBMCRN_BUILD_MODE_CAPTURE)
            list(APPEND _lbmcrn_cap2_defs "CAP2_BUILD_CAPTURE=1")
        endif()
    endif()

    if(NOT DEFINED CAP2_WINDOW_COMPUTED AND CONFIG_LBMCRN_WINDOW_COMPUTED)
        list(APPEND _lbmcrn_cap2_defs "CAP2_WINDOW_COMPUTED=1")
    endif()

    if(_lbmcrn_cap2_defs)
        idf_build_set_property(COMPILE_DEFINITIONS "${_lbmcrn_cap2_defs}" APPEND)
    endif()
else()
    idf_component_register(
        SRCS "src/host_reference.cpp"
        INCLUDE_DIRS "include"
    )
endif()

target_compile_features(${COMPONENT_LIB} PUBLIC cxx_std_17)
