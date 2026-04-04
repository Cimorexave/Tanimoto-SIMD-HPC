cmake_minimum_required(VERSION 3.14)
project(Tanimoto-SIMD-HPC
    VERSION 1.0.0
    LANGUAGES CXX
    DESCRIPTION "High-performance Tanimoto similarity calculator using SIMD and OpenMP"
)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Build type configuration
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release")
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Output directories
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# Include CMake modules
list(APPEND CMAKE_MODULE_PATH ${CMAKE_SOURCE_DIR}/cmake)

# Platform-specific settings
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # GCC/Clang options
    set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
    set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g -DDEBUG")
    
    # Common warnings
    add_compile_options(
        -Wall
        -Wextra
        -Wpedantic
        -Wshadow
        -Wconversion
        -Wsign-conversion
        -Werror
    )
    
    # Architecture-specific optimizations
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        add_compile_options(-march=native)
    endif()
    
elseif(MSVC)
    # MSVC options
    set(CMAKE_CXX_FLAGS_RELEASE "/O2 /DNDEBUG")
    set(CMAKE_CXX_FLAGS_DEBUG "/Od /Zi /DDEBUG")
    
    # Disable specific warnings
    add_compile_options(/wd4251 /wd4275)  # DLL interface warnings
endif()

# Find OpenMP
find_package(OpenMP REQUIRED)
if(OpenMP_FOUND)
    message(STATUS "OpenMP found: ${OpenMP_CXX_VERSION}")
    add_compile_options(${OpenMP_CXX_FLAGS})
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
else()
    message(FATAL_ERROR "OpenMP not found - required for parallelization")
endif()

# SIMD feature detection
include(cmake/SIMDDetection.cmake)

# Detect available SIMD instruction sets
detect_simd_features(
    SUPPORTED_SETS AVX512 AVX2 SSE4.2
    OUTPUT_VARIABLE SIMD_FEATURES
)

message(STATUS "Detected SIMD features: ${SIMD_FEATURES}")

# Set compile definitions based on detected features
foreach(feature ${SIMD_FEATURES})
    string(TOUPPER ${feature} FEATURE_UPPER)
    add_compile_definitions(HAS_${FEATURE_UPPER}=1)
endforeach()

# Fallback mechanism
if(NOT "AVX512" IN_LIST SIMD_FEATURES)
    message(WARNING "AVX-512 not available, using AVX2 fallback")
endif()

# Optional dependencies
option(BUILD_PYTHON_BINDINGS "Build Python bindings" ON)
option(BUILD_TESTS "Build tests" ON)
option(BUILD_BENCHMARKS "Build benchmarks" OFF)

# Testing framework
if(BUILD_TESTS)
    enable_testing()
    find_package(GTest CONFIG REQUIRED)
endif()

# Benchmarking
if(BUILD_BENCHMARKS)
    find_package(benchmark CONFIG REQUIRED)
endif()

# Python bindings
if(BUILD_PYTHON_BINDINGS)
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
    find_package(pybind11 CONFIG REQUIRED)
    message(STATUS "Python bindings enabled: Python ${Python3_VERSION}")
    
    # Create Python package directory
    file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/python/tanimoto_simd)
endif()

# Add subdirectories
add_subdirectory(src)