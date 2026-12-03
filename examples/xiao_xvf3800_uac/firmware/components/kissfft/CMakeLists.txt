idf_component_register(SRCS "kiss_fft.c" "kiss_fftr.c" INCLUDE_DIRS ".")
target_compile_options(${COMPONENT_LIB} PRIVATE -O3)
