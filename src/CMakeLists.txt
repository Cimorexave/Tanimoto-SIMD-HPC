# Static library with SIMD kernels
add_library(tanimoto_core STATIC
    cpp/core/tanimoto.cpp
    cpp/core/simd_dispatch.cpp
    cpp/core/memory_align.cpp
)

target_include_directories(tanimoto_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        cpp/core
)

target_link_libraries(tanimoto_core
    PUBLIC
        OpenMP::OpenMP_CXX
)

# Add SIMD feature definitions
target_compile_definitions(tanimoto_core
    PRIVATE
        ${SIMD_FEATURE_DEFINITIONS}
)

# Installation
install(TARGETS tanimoto_core
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)

install(DIRECTORY ${CMAKE_SOURCE_DIR}/include/tanimoto
    DESTINATION include
    FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h"
)

# Testing
if(BUILD_TESTS)
    # Test executable
    add_executable(tanimoto_tests
        cpp/tests/test_tanimoto.cpp
        cpp/tests/test_simd.cpp
    )
    
    target_link_libraries(tanimoto_tests
        PRIVATE
            tanimoto_core
            GTest::gtest
            GTest::gtest_main
    )
    
    target_include_directories(tanimoto_tests
        PRIVATE
            cpp/tests
    )
    
    # Add tests
    add_test(NAME tanimoto_tests COMMAND tanimoto_tests)
    
    # Installation (optional)
    install(TARGETS tanimoto_tests
        RUNTIME DESTINATION bin
    )
endif()

# Python bindings
if(BUILD_PYTHON_BINDINGS)
    # Python module
    pybind11_add_module(_native
        cpp/python/pybind_module.cpp
    )
    
    target_link_libraries(_native
        PRIVATE
            tanimoto_core
            pybind11::module
    )
    
    target_include_directories(_native
        PRIVATE
            cpp/python
    )
    
    # Set output name and location
    set_target_properties(_native PROPERTIES
        OUTPUT_NAME "_native"
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/python/tanimoto_simd
    )
    
    # Installation
    install(TARGETS _native
        LIBRARY DESTINATION python/tanimoto_simd
    )
    
    # Install Python package files
    install(DIRECTORY ${CMAKE_SOURCE_DIR}/src/python/tanimoto_simd
        DESTINATION python
        FILES_MATCHING PATTERN "*.py"
    )
    
    # Install Python tests
    install(DIRECTORY ${CMAKE_SOURCE_DIR}/src/python/tests
        DESTINATION python/tanimoto_simd
        FILES_MATCHING PATTERN "*.py"
    )
    
    # Install Python examples
    install(DIRECTORY ${CMAKE_SOURCE_DIR}/src/python/examples
        DESTINATION python/tanimoto_simd
        FILES_MATCHING PATTERN "*.py"
    )
endif()

# Benchmarks
if(BUILD_BENCHMARKS)
    # Simple benchmark
    add_executable(benchmark_simple
        ${CMAKE_SOURCE_DIR}/benchmarks/benchmark_simple.cpp
    )
    
    target_link_libraries(benchmark_simple
        PRIVATE
            tanimoto_core
            benchmark::benchmark
    )
    
    # POPCNT test
    add_executable(test_popcnt
        ${CMAKE_SOURCE_DIR}/benchmarks/test_popcnt.cpp
    )
    
    target_link_libraries(test_popcnt
        PRIVATE
            tanimoto_core
    )
    
    # Installation
    install(TARGETS benchmark_simple test_popcnt
        RUNTIME DESTINATION bin
    )
endif()