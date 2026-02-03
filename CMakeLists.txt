cmake_minimum_required(VERSION 3.23)
project(Quant_LLM)

enable_language(CUDA CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_ARCHITECTURES 89)

# Options to include components
option(BUILD_QUANT_LLM "Build the lut3_llm library" ON)
option(BUILD_TESTS "Build the tests" ON)

# Enable debug mode and low bit mode
option(DEBUG_MODE "Enable debug mode" OFF)

# Optional: Find Python and PyTorch for Python bindings
option(BUILD_PYTHON_BINDINGS "Build Python bindings" OFF)

if(BUILD_PYTHON_BINDINGS)
    include(cmake/TorchAndPython.cmake)
endif()

if(DEBUG_MODE)
    add_compile_definitions(DEBUG_MODE)
endif()

# Include subdirectories
if(BUILD_QUANT_LLM)
    add_subdirectory(quantix)
endif()

if(BUILD_TESTS)
    add_subdirectory(tests/cpp)
endif()
