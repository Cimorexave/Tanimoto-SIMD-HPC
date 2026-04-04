#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <immintrin.h>  // AVX2, AVX512
#include <cstdint>

namespace py = pybind11;

// Simple AVX2-optimized popcount for demonstration
inline int avx2_popcount(const uint8_t* data, size_t size) {
    int count = 0;
    size_t i = 0;
    
    // Process 32 bytes at a time with AVX2
    for (; i + 31 < size; i += 32) {
        __m256i vec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        
        // Count bits using popcnt intrinsic (requires AVX2)
        alignas(32) uint64_t temp[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(temp), vec);
        
        for (int j = 0; j < 4; j++) {
            count += _mm_popcnt_u64(temp[j]);
        }
    }
    
    // Process remaining bytes
    for (; i < size; i++) {
        count += __builtin_popcount(data[i]);
    }
    
    return count;
}

// Simple Tanimoto similarity using AVX2
float tanimoto_avx2(const uint8_t* fp1, const uint8_t* fp2, size_t size) {
    int intersection = 0;
    int union_count = 0;
    
    // Process 32 bytes at a time
    size_t i = 0;
    for (; i + 31 < size; i += 32) {
        __m256i vec1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fp1 + i));
        __m256i vec2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fp2 + i));
        
        __m256i vec_and = _mm256_and_si256(vec1, vec2);
        __m256i vec_or = _mm256_or_si256(vec1, vec2);
        
        // Count bits in AND and OR results
        alignas(32) uint64_t and_temp[4], or_temp[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(and_temp), vec_and);
        _mm256_store_si256(reinterpret_cast<__m256i*>(or_temp), vec_or);
        
        for (int j = 0; j < 4; j++) {
            intersection += _mm_popcnt_u64(and_temp[j]);
            union_count += _mm_popcnt_u64(or_temp[j]);
        }
    }
    
    // Process remaining bytes
    for (; i < size; i++) {
        uint8_t b1 = fp1[i];
        uint8_t b2 = fp2[i];
        intersection += __builtin_popcount(b1 & b2);
        union_count += __builtin_popcount(b1 | b2);
    }
    
    if (union_count == 0) return 0.0f;
    return static_cast<float>(intersection) / union_count;
}

// Python wrapper function
float tanimoto_simd(py::array_t<uint8_t> fp1_array, py::array_t<uint8_t> fp2_array) {
    auto buf1 = fp1_array.request();
    auto buf2 = fp2_array.request();
    
    if (buf1.size != buf2.size) {
        throw std::runtime_error("Fingerprints must have same size");
    }
    
    const uint8_t* fp1 = static_cast<const uint8_t*>(buf1.ptr);
    const uint8_t* fp2 = static_cast<const uint8_t*>(buf2.ptr);
    size_t size = buf1.size;
    
    return tanimoto_avx2(fp1, fp2, size);
}

// Module definition
PYBIND11_MODULE(test_simd, m) {
    m.doc() = "Test SIMD-optimized Tanimoto similarity";
    m.def("tanimoto_simd", &tanimoto_simd, "Compute Tanimoto similarity using AVX2");
    m.def("avx2_popcount", [](py::array_t<uint8_t> arr) {
        auto buf = arr.request();
        return avx2_popcount(static_cast<const uint8_t*>(buf.ptr), buf.size);
    }, "Count bits using AVX2");
}