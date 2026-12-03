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
else()
    idf_component_register(
        SRCS "src/host_reference.cpp"
        INCLUDE_DIRS "include"
    )
endif()

target_compile_features(${COMPONENT_LIB} PUBLIC cxx_std_17)