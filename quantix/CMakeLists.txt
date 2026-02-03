# Add base include directory and all subdirectories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/include
)

include(${CMAKE_SOURCE_DIR}/cmake/cuda_flags.cmake)

# Add the lut3_llm library
if(BUILD_PYTHON_BINDINGS)
    # Build with Python bindings
    add_library(lut3_llm SHARED
        csrc/fpx_linear.cu
        csrc/pybind.cpp
    )
else()
    # Build without Python bindings (CUDA kernels only)
    add_library(lut3_llm SHARED
        csrc/fpx_linear.cu
    )
endif()

# Set the output name to match the Python module name
set_target_properties(lut3_llm PROPERTIES OUTPUT_NAME "lut3_llm")
set_target_properties(lut3_llm PROPERTIES PREFIX "") # Ensure no "lib" prefix

target_compile_options(lut3_llm PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
    ${CUDA_COMMON_FLAGS}
    --ptxas-options=${CUDA_PTXAS_FLAGS}
    $<$<CONFIG:Debug>:${CUDA_DEBUG_FLAGS}>
    >
    $<$<COMPILE_LANGUAGE:CXX>:
    -fPIC
    >
)
