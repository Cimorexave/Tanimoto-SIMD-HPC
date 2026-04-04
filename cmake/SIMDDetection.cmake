# SIMDDetection.cmake - Detect available SIMD instruction sets
#
# This module detects which SIMD instruction sets are available on the current
# processor and compiler combination.
#
# Functions:
#   detect_simd_features(SUPPORTED_SETS <list> OUTPUT_VARIABLE <var>)
#
# Example:
#   detect_simd_features(
#       SUPPORTED_SETS AVX512 AVX2 SSE4.2
#       OUTPUT_VARIABLE SIMD_FEATURES
#   )

function(detect_simd_features)
    set(options)
    set(oneValueArgs OUTPUT_VARIABLE)
    set(multiValueArgs SUPPORTED_SETS)
    cmake_parse_arguments(DETECT "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})
    
    if(NOT DETECT_OUTPUT_VARIABLE)
        message(FATAL_ERROR "OUTPUT_VARIABLE must be specified")
    endif()
    
    if(NOT DETECT_SUPPORTED_SETS)
        set(DETECT_SUPPORTED_SETS AVX512 AVX2 SSE4.2)
    endif()
    
    set(detected_features)
    
    # Check each SIMD feature
    foreach(feature ${DETECT_SUPPORTED_SETS})
        string(TOUPPER ${feature} FEATURE_UPPER)
        
        if(${feature} STREQUAL "AVX512")
            check_avx512_support(${FEATURE_UPPER}_AVAILABLE)
        elseif(${feature} STREQUAL "AVX2")
            check_avx2_support(${FEATURE_UPPER}_AVAILABLE)
        elseif(${feature} STREQUAL "SSE4.2")
            check_sse42_support(${FEATURE_UPPER}_AVAILABLE)
        else()
            message(WARNING "Unknown SIMD feature: ${feature}")
            continue()
        endif()
        
        if(${FEATURE_UPPER}_AVAILABLE)
            list(APPEND detected_features ${feature})
            message(STATUS "SIMD feature ${feature} is available")
        else()
            message(STATUS "SIMD feature ${feature} is NOT available")
        endif()
    endforeach()
    
    set(${DETECT_OUTPUT_VARIABLE} ${detected_features} PARENT_SCOPE)
endfunction()

# Check AVX-512 support
function(check_avx512_support result_var)
    if(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
        # MSVC supports AVX-512 with /arch:AVX512 flag
        set(test_source "
            #include <immintrin.h>
            int main() {
                __m512i a = _mm512_set1_epi32(1);
                __m512i b = _mm512_set1_epi32(2);
                __m512i c = _mm512_add_epi32(a, b);
                return _mm512_extract_epi32(c, 0) - 3;
            }
        ")
        
        try_compile(AVX512_AVAILABLE
            ${CMAKE_BINARY_DIR}
            SOURCES ${CMAKE_CURRENT_BINARY_DIR}/test_avx512.cpp
            CMAKE_FLAGS -DCMAKE_CXX_FLAGS="/arch:AVX512"
            OUTPUT_VARIABLE output
        )
        
    else()
        # GCC/Clang use -mavx512f flag
        set(test_source "
            #include <immintrin.h>
            int main() {
                __m512i a = _mm512_set1_epi32(1);
                __m512i b = _mm512_set1_epi32(2);
                __m512i c = _mm512_add_epi32(a, b);
                return _mm512_extract_epi32(c, 0) - 3;
            }
        ")
        
        try_compile(AVX512_AVAILABLE
            ${CMAKE_BINARY_DIR}
            SOURCES ${CMAKE_CURRENT_BINARY_DIR}/test_avx512.cpp
            CMAKE_FLAGS -DCMAKE_CXX_FLAGS="-mavx512f"
            OUTPUT_VARIABLE output
        )
    endif()
    
    set(${result_var} ${AVX512_AVAILABLE} PARENT_SCOPE)
endfunction()

# Check AVX2 support
function(check_avx2_support result_var)
    if(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
        set(test_source "
            #include <immintrin.h>
            int main() {
                __m256i a = _mm256_set1_epi32(1);
                __m256i b = _mm256_set1_epi32(2);
                __m256i c = _mm256_add_epi32(a, b);
                return _mm256_extract_epi32(c, 0) - 3;
            }
        ")
        
        try_compile(AVX2_AVAILABLE
            ${CMAKE_BINARY_DIR}
            SOURCES ${CMAKE_CURRENT_BINARY_DIR}/test_avx2.cpp
            CMAKE_FLAGS -DCMAKE_CXX_FLAGS="/arch:AVX2"
            OUTPUT_VARIABLE output
        )
        
    else()
        set(test_source "
            #include <immintrin.h>
            int main() {
                __m256i a = _mm256_set1_epi32(1);
                __m256i b = _mm256_set1_epi32(2);
                __m256i c = _mm256_add_epi32(a, b);
                return _mm256_extract_epi32(c, 0) - 3;
            }
        ")
        
        try_compile(AVX2_AVAILABLE
            ${CMAKE_BINARY_DIR}
            SOURCES ${CMAKE_CURRENT_BINARY_DIR}/test_avx2.cpp
            CMAKE_FLAGS -DCMAKE_CXX_FLAGS="-mavx2"
            OUTPUT_VARIABLE output
        )
    endif()
    
    set(${result_var} ${AVX2_AVAILABLE} PARENT_SCOPE)
endfunction()

# Check SSE4.2 support
function(check_sse42_support result_var)
    if(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
        set(test_source "
            #include <nmmintrin.h>
            int main() {
                __m128i a = _mm_set1_epi32(1);
                __m128i b = _mm_set1_epi32(2);
                __m128i c = _mm_add_epi32(a, b);
                return _mm_extract_epi32(c, 0) - 3;
            }
        ")
        
        try_compile(SSE42_AVAILABLE
            ${CMAKE_BINARY_DIR}
            SOURCES ${CMAKE_CURRENT_BINARY_DIR}/test_sse42.cpp
            CMAKE_FLAGS -DCMAKE_CXX_FLAGS="/arch:SSE2"
            OUTPUT_VARIABLE output
        )
        
    else()
        set(test_source "
            #include <nmmintrin.h>
            int main() {
                __m128i a = _mm_set1_epi32(1);
                __m128i b = _mm_set1_epi32(2);
                __m128i c = _mm_add_epi32(a, b);
                return _mm_extract_epi32(c, 0) - 3;
            }
        ")
        
        try_compile(SSE42_AVAILABLE
            ${CMAKE_BINARY_DIR}
            SOURCES ${CMAKE_CURRENT_BINARY_DIR}/test_sse42.cpp
            CMAKE_FLAGS -DCMAKE_CXX_FLAGS="-msse4.2"
            OUTPUT_VARIABLE output
        )
    endif()
    
    set(${result_var} ${SSE42_AVAILABLE} PARENT_SCOPE)
endfunction()

# Helper function to write test source file
function(write_test_source filename content)
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/${filename} "${content}")
endfunction()

# Write test sources when needed
if(NOT EXISTS ${CMAKE_CURRENT_BINARY_DIR}/test_avx512.cpp)
    write_test_source(test_avx512.cpp "
        #include <immintrin.h>
        int main() {
            __m512i a = _mm512_set1_epi32(1);
            __m512i b = _mm512_set1_epi32(2);
            __m512i c = _mm512_add_epi32(a, b);
            return _mm512_extract_epi32(c, 0) - 3;
        }
    ")
endif()

if(NOT EXISTS ${CMAKE_CURRENT_BINARY_DIR}/test_avx2.cpp)
    write_test_source(test_avx2.cpp "
        #include <immintrin.h>
        int main() {
            __m256i a = _mm256_set1_epi32(1);
            __m256i b = _mm256_set1_epi32(2);
            __m256i c = _mm256_add_epi32(a, b);
            return _mm256_extract_epi32(c, 0) - 3;
        }
    ")
endif()

if(NOT EXISTS ${CMAKE_CURRENT_BINARY_DIR}/test_sse42.cpp)
    write_test_source(test_sse42.cpp "
        #include <nmmintrin.h>
        int main() {
            __m128i a = _mm_set1_epi32(1);
            __m128i b = _mm_set1_epi32(2);
            __m128i c = _mm_add_epi32(a, b);
            return _mm_extract_epi32(c, 0) - 3;
        }
    ")
endif()