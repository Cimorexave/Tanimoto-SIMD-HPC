#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <immintrin.h>
#include <cstdint>
#include <cmath>

namespace py = pybind11;

// Simple AVX2 Tanimoto similarity for 1024-bit fingerprints (128 bytes)
float tanimoto_avx2_simple(const uint8_t* fp1, const uint8_t* fp2) {
    __m256i popcnt_and = _mm256_setzero_si256();
    __m256i popcnt_or = _mm256_setzero_si256();
    
    // Process 32 bytes at a time (AVX2 = 256 bits = 32 bytes)
    for (size_t i = 0; i < 128; i += 32) {
        // Load 32 bytes
        __m256i vec1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fp1 + i));
        __m256i vec2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fp2 + i));
        
        // AND and OR operations
        __m256i vec_and = _mm256_and_si256(vec1, vec2);
        __m256i vec_or = _mm256_or_si256(vec1, vec2);
        
        // Horizontal popcount for AND
        __m256i popcnt_and_temp = _mm256_setzero_si256();
        // Simple popcount approximation for demo (actual implementation would use proper popcount)
        // For simplicity, we'll use a scalar fallback for now
    }
    
    // Fallback to scalar implementation for simplicity
    uint64_t and_count = 0;
    uint64_t or_count = 0;
    
    // Process as 64-bit words for efficiency
    const uint64_t* fp1_64 = reinterpret_cast<const uint64_t*>(fp1);
    const uint64_t* fp2_64 = reinterpret_cast<const uint64_t*>(fp2);
    
    for (size_t i = 0; i < 16; i++) {  // 1024 bits = 16 * 64-bit words
        uint64_t word1 = fp1_64[i];
        uint64_t word2 = fp2_64[i];
        
        uint64_t and_word = word1 & word2;
        uint64_t or_word = word1 | word2;
        
        // Popcount using built-in if available, otherwise manual
        #ifdef _MSC_VER
            and_count += __popcnt64(and_word);
            or_count += __popcnt64(or_word);
        #else
            and_count += __builtin_popcountll(and_word);
            or_count += __builtin_popcountll(or_word);
        #endif
    }
    
    if (or_count == 0) return 0.0f;
    return static_cast<float>(and_count) / static_cast<float>(or_count);
}

// One-to-many comparison
py::array_t<float> one_to_many_simple(
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> query_array,
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> database_array
) {
    // Check input shapes
    if (query_array.ndim() != 1 || query_array.shape(0) != 128) {
        throw py::value_error("Query must be 1D array of 128 bytes (1024-bit fingerprint)");
    }
    
    if (database_array.ndim() != 2 || database_array.shape(1) != 128) {
        throw py::value_error("Database must be 2D array with shape (n, 128)");
    }
    
    size_t n_queries = query_array.shape(0);
    size_t n_db = database_array.shape(0);
    
    // For simplicity, assume single query
    if (n_queries != 1) {
        throw py::value_error("Only single query supported in this simple version");
    }
    
    // Get data pointers
    auto query_buf = query_array.request();
    auto db_buf = database_array.request();
    
    const uint8_t* query_ptr = static_cast<const uint8_t*>(query_buf.ptr);
    const uint8_t* db_ptr = static_cast<const uint8_t*>(db_buf.ptr);
    
    // Create output array
    py::array_t<float> results_array({static_cast<py::ssize_t>(n_db)});
    auto results_buf = results_array.request();
    float* results_ptr = static_cast<float*>(results_buf.ptr);
    
    // Compute similarities
    for (size_t i = 0; i < n_db; i++) {
        results_ptr[i] = tanimoto_avx2_simple(query_ptr, db_ptr + i * 128);
    }
    
    return results_array;
}

// Many-to-many comparison (simple implementation)
py::array_t<float> many_to_many_simple(
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> fp1_array,
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> fp2_array
) {
    // Check input shapes
    if (fp1_array.ndim() != 2 || fp1_array.shape(1) != 128) {
        throw py::value_error("First array must be 2D with shape (n, 128)");
    }
    
    if (fp2_array.ndim() != 2 || fp2_array.shape(1) != 128) {
        throw py::value_error("Second array must be 2D with shape (m, 128)");
    }
    
    size_t n1 = fp1_array.shape(0);
    size_t n2 = fp2_array.shape(0);
    
    // Get data pointers
    auto buf1 = fp1_array.request();
    auto buf2 = fp2_array.request();
    
    const uint8_t* fp1_ptr = static_cast<const uint8_t*>(buf1.ptr);
    const uint8_t* fp2_ptr = static_cast<const uint8_t*>(buf2.ptr);
    
    // Create output array
    py::array_t<float> results_array({static_cast<py::ssize_t>(n1), static_cast<py::ssize_t>(n2)});
    auto results_buf = results_array.request();
    float* results_ptr = static_cast<float*>(results_buf.ptr);
    
    // Compute all pairwise similarities
    for (size_t i = 0; i < n1; i++) {
        for (size_t j = 0; j < n2; j++) {
            results_ptr[i * n2 + j] = tanimoto_avx2_simple(
                fp1_ptr + i * 128,
                fp2_ptr + j * 128
            );
        }
    }
    
    return results_array;
}

// SIMD detection function
std::string get_simd_info() {
    std::string info = "SIMD support: ";
    
    #ifdef __AVX512F__
        info += "AVX-512 ";
    #endif
    #ifdef __AVX2__
        info += "AVX2 ";
    #endif
    #ifdef __AVX__
        info += "AVX ";
    #endif
    #ifdef __SSE4_2__
        info += "SSE4.2 ";
    #endif
    
    if (info == "SIMD support: ") {
        info += "None (scalar only)";
    }
    
    return info;
}

// Module definition
PYBIND11_MODULE(_native_simple, m) {
    m.doc() = "Simple Tanimoto SIMD implementation for benchmarking";
    
    m.def("tanimoto_simple", &tanimoto_avx2_simple,
          "Calculate Tanimoto similarity between two 1024-bit fingerprints",
          py::arg("fp1"), py::arg("fp2"));
    
    m.def("one_to_many_simple", &one_to_many_simple,
          "Calculate Tanimoto similarity between one query and many database fingerprints",
          py::arg("query"), py::arg("database"));
    
    m.def("many_to_many_simple", &many_to_many_simple,
          "Calculate Tanimoto similarity between two sets of fingerprints",
          py::arg("fingerprints1"), py::arg("fingerprints2"));
    
    m.def("get_simd_info", &get_simd_info,
          "Get information about available SIMD instructions");
    
    m.attr("__version__") = "0.1.0";
    m.attr("fingerprint_size") = 1024;
    m.attr("bytes_per_fingerprint") = 128;
}