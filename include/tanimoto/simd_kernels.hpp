#ifndef TANIMOTO_SIMD_KERNELS_HPP
#define TANIMOTO_SIMD_KERNELS_HPP

#include "tanimoto.hpp"
#include <immintrin.h>
#include <type_traits>

namespace tanimoto {

// SIMD width constants
constexpr size_t AVX512_REGISTER_BITS = 512;
constexpr size_t AVX512_REGISTER_BYTES = AVX512_REGISTER_BITS / 8;  // 64 bytes
constexpr size_t AVX512_REGISTER_WORDS = AVX512_REGISTER_BITS / 64; // 8 64-bit words

constexpr size_t AVX2_REGISTER_BITS = 256;
constexpr size_t AVX2_REGISTER_BYTES = AVX2_REGISTER_BITS / 8;      // 32 bytes
constexpr size_t AVX2_REGISTER_WORDS = AVX2_REGISTER_BITS / 64;     // 4 64-bit words

// SIMD popcount implementations
#if defined(__AVX512VPOPCNTDQ__) && defined(__AVX512F__)
inline __m512i avx512_popcnt_epi64(__m512i x) {
    return _mm512_popcnt_epi64(x);
}
#else
// Fallback implementation for AVX-512 without VPOPCNTDQ
inline __m512i avx512_popcnt_epi64(__m512i x) {
    // For systems with AVX-512 but without VPOPCNTDQ,
    // we need to handle popcount differently
    // This is a simplified implementation - in practice we might
    // want to use a different approach
    
    // Extract to scalar and use scalar popcnt
    alignas(64) uint64_t temp[8];
    _mm512_store_si512(reinterpret_cast<__m512i*>(temp), x);
    
    // Use scalar popcnt
    __m512i result = _mm512_setzero_si512();
    uint64_t* res_ptr = reinterpret_cast<uint64_t*>(&result);
    for (int i = 0; i < 8; ++i) {
        res_ptr[i] = popcnt_u64(temp[i]);
    }
    
    return result;
}
#endif

#if defined(__AVX2__)
inline __m256i avx2_popcnt_epi64(__m256i x) {
    // AVX2 doesn't have native 64-bit popcount
    // We need to implement it using 32-bit operations or scalar fallback
    
    // Extract 128-bit lanes
    __m128i x_low = _mm256_extracti128_si256(x, 0);
    __m128i x_high = _mm256_extracti128_si256(x, 1);
    
    // Convert to scalar for popcount (not ideal, but works)
    alignas(32) uint64_t temp[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(temp), x);
    
    // Use scalar popcnt
    __m256i result = _mm256_setzero_si256();
    uint64_t* res_ptr = reinterpret_cast<uint64_t*>(&result);
    for (int i = 0; i < 4; ++i) {
        res_ptr[i] = popcnt_u64(temp[i]);
    }
    
    return result;
}
#endif

// AVX2 implementation for 1024-bit fingerprints
template<>
inline float tanimoto_avx2<1024>(const FingerprintView<1024>& fp1, const FingerprintView<1024>& fp2) {
#if defined(__AVX2__)
    const uint64_t* data1 = fp1.data();
    const uint64_t* data2 = fp2.data();
    
    // 1024 bits = 4 AVX2 registers (256 bits each)
    __m256i and_acc = _mm256_setzero_si256();
    __m256i or_acc = _mm256_setzero_si256();
    
    // Process 4 x 64-bit words per iteration (one AVX2 register)
    for (size_t i = 0; i < 4; ++i) {
        // Load 4 x 64-bit words
        __m256i vec1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(data1 + i * 4));
        __m256i vec2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(data2 + i * 4));
        
        // Compute AND and OR
        __m256i and_vec = _mm256_and_si256(vec1, vec2);
        __m256i or_vec = _mm256_or_si256(vec1, vec2);
        
        // Accumulate popcounts
        and_acc = _mm256_add_epi64(and_acc, avx2_popcnt_epi64(and_vec));
        or_acc = _mm256_add_epi64(or_acc, avx2_popcnt_epi64(or_vec));
    }
    
    // Horizontal sum of accumulator
    alignas(32) uint64_t and_result[4];
    alignas(32) uint64_t or_result[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(and_result), and_acc);
    _mm256_store_si256(reinterpret_cast<__m256i*>(or_result), or_acc);
    
    uint64_t intersection = and_result[0] + and_result[1] + and_result[2] + and_result[3];
    uint64_t union_cnt = or_result[0] + or_result[1] + or_result[2] + or_result[3];
    
    if (union_cnt == 0) {
        return 1.0f;
    }
    
    return static_cast<float>(intersection) / static_cast<float>(union_cnt);
#else
    // Fallback to scalar implementation if AVX2 not available
    return tanimoto_scalar(fp1, fp2);
#endif
}

// AVX-512 implementation for 1024-bit fingerprints
template<>
inline float tanimoto_avx512<1024>(const FingerprintView<1024>& fp1, const FingerprintView<1024>& fp2) {
#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
    const uint64_t* data1 = fp1.data();
    const uint64_t* data2 = fp2.data();
    
    // 1024 bits = 2 AVX-512 registers (512 bits each)
    __m512i and_acc = _mm512_setzero_si512();
    __m512i or_acc = _mm512_setzero_si512();
    
    // Process 8 x 64-bit words per iteration (one AVX-512 register)
    for (size_t i = 0; i < 2; ++i) {
        // Load 8 x 64-bit words
        __m512i vec1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(data1 + i * 8));
        __m512i vec2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(data2 + i * 8));
        
        // Compute AND and OR
        __m512i and_vec = _mm512_and_si512(vec1, vec2);
        __m512i or_vec = _mm512_or_si512(vec1, vec2);
        
        // Accumulate popcounts using native AVX-512 VPOPCNTDQ
        and_acc = _mm512_add_epi64(and_acc, _mm512_popcnt_epi64(and_vec));
        or_acc = _mm512_add_epi64(or_acc, _mm512_popcnt_epi64(or_vec));
    }
    
    // Horizontal sum of accumulator
    alignas(64) uint64_t and_result[8];
    alignas(64) uint64_t or_result[8];
    _mm512_store_si512(reinterpret_cast<__m512i*>(and_result), and_acc);
    _mm512_store_si512(reinterpret_cast<__m512i*>(or_result), or_acc);
    
    uint64_t intersection = 0;
    uint64_t union_cnt = 0;
    for (size_t i = 0; i < 8; ++i) {
        intersection += and_result[i];
        union_cnt += or_result[i];
    }
    
    if (union_cnt == 0) {
        return 1.0f;
    }
    
    return static_cast<float>(intersection) / static_cast<float>(union_cnt);
#else
    // Fallback to AVX2 or scalar implementation
    #if defined(__AVX2__)
        return tanimoto_avx2<1024>(fp1, fp2);
    #else
        return tanimoto_scalar(fp1, fp2);
    #endif
#endif
}

// AVX2 implementation for 2048-bit fingerprints
template<>
inline float tanimoto_avx2<2048>(const FingerprintView<2048>& fp1, const FingerprintView<2048>& fp2) {
#if defined(__AVX2__)
    const uint64_t* data1 = fp1.data();
    const uint64_t* data2 = fp2.data();
    
    // 2048 bits = 8 AVX2 registers (256 bits each)
    __m256i and_acc = _mm256_setzero_si256();
    __m256i or_acc = _mm256_setzero_si256();
    
    // Process 4 x 64-bit words per iteration (one AVX2 register)
    for (size_t i = 0; i < 8; ++i) {
        // Load 4 x 64-bit words
        __m256i vec1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(data1 + i * 4));
        __m256i vec2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(data2 + i * 4));
        
        // Compute AND and OR
        __m256i and_vec = _mm256_and_si256(vec1, vec2);
        __m256i or_vec = _mm256_or_si256(vec1, vec2);
        
        // Accumulate popcounts
        and_acc = _mm256_add_epi64(and_acc, avx2_popcnt_epi64(and_vec));
        or_acc = _mm256_add_epi64(or_acc, avx2_popcnt_epi64(or_vec));
    }
    
    // Horizontal sum of accumulator
    alignas(32) uint64_t and_result[4];
    alignas(32) uint64_t or_result[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(and_result), and_acc);
    _mm256_store_si256(reinterpret_cast<__m256i*>(or_result), or_acc);
    
    uint64_t intersection = and_result[0] + and_result[1] + and_result[2] + and_result[3];
    uint64_t union_cnt = or_result[0] + or_result[1] + or_result[2] + or_result[3];
    
    if (union_cnt == 0) {
        return 1.0f;
    }
    
    return static_cast<float>(intersection) / static_cast<float>(union_cnt);
#else
    // Fallback to scalar implementation if AVX2 not available
    return tanimoto_scalar(fp1, fp2);
#endif
}

// AVX-512 implementation for 2048-bit fingerprints
template<>
inline float tanimoto_avx512<2048>(const FingerprintView<2048>& fp1, const FingerprintView<2048>& fp2) {
#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
    const uint64_t* data1 = fp1.data();
    const uint64_t* data2 = fp2.data();
    
    // 2048 bits = 4 AVX-512 registers (512 bits each)
    __m512i and_acc = _mm512_setzero_si512();
    __m512i or_acc = _mm512_setzero_si512();
    
    // Process 8 x 64-bit words per iteration (one AVX-512 register)
    for (size_t i = 0; i < 4; ++i) {
        // Load 8 x 64-bit words
        __m512i vec1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(data1 + i * 8));
        __m512i vec2 = _mm512_load_si512(reinterpret_cast<const __m512i*>(data2 + i * 8));
        
        // Compute AND and OR
        __m512i and_vec = _mm512_and_si512(vec1, vec2);
        __m512i or_vec = _mm512_or_si512(vec1, vec2);
        
        // Accumulate popcounts using native AVX-512 VPOPCNTDQ
        and_acc = _mm512_add_epi64(and_acc, _mm512_popcnt_epi64(and_vec));
        or_acc = _mm512_add_epi64(or_acc, _mm512_popcnt_epi64(or_vec));
    }
    
    // Horizontal sum of accumulator
    alignas(64) uint64_t and_result[8];
    alignas(64) uint64_t or_result[8];
    _mm512_store_si512(reinterpret_cast<__m512i*>(and_result), and_acc);
    _mm512_store_si512(reinterpret_cast<__m512i*>(or_result), or_acc);
    
    uint64_t intersection = 0;
    uint64_t union_cnt = 0;
    for (size_t i = 0; i < 8; ++i) {
        intersection += and_result[i];
        union_cnt += or_result[i];
    }
    
    if (union_cnt == 0) {
        return 1.0f;
    }
    
    return static_cast<float>(intersection) / static_cast<float>(union_cnt);
#else
    // Fallback to AVX2 or scalar implementation
    #if defined(__AVX2__)
        return tanimoto_avx2<2048>(fp1, fp2);
    #else
        return tanimoto_scalar(fp1, fp2);
    #endif
#endif
}

// SIMD dispatch mechanism
enum class SIMDLevel {
    SCALAR,
    AVX2,
    AVX512
};

// Runtime SIMD level detection
SIMDLevel detect_simd_level() {
#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
    return SIMDLevel::AVX512;
#elif defined(__AVX2__)
    return SIMDLevel::AVX2;
#else
    return SIMDLevel::SCALAR;
#endif
}

// String representation of SIMD level
const char* simd_level_to_string(SIMDLevel level);

// Generic SIMD dispatch function
template<size_t Bits>
float tanimoto_simd(const FingerprintView<Bits>& fp1, const FingerprintView<Bits>& fp2, SIMDLevel level = SIMDLevel::AVX512) {
    switch (level) {
        case SIMDLevel::AVX512:
            return tanimoto_avx512<Bits>(fp1, fp2);
        case SIMDLevel::AVX2:
            return tanimoto_avx2<Bits>(fp1, fp2);
        case SIMDLevel::SCALAR:
        default:
            return tanimoto_scalar<Bits>(fp1, fp2);
    }
}

// Auto-dispatch function (uses runtime detection)
template<size_t Bits>
float tanimoto_auto(const FingerprintView<Bits>& fp1, const FingerprintView<Bits>& fp2) {
    static SIMDLevel level = detect_simd_level();
    return tanimoto_simd<Bits>(fp1, fp2, level);
}

// Batch SIMD operations
template<size_t Bits, SIMDLevel Level = SIMDLevel::AVX512>
void tanimoto_one_to_many_simd(
    const FingerprintView<Bits>& query,
    const FingerprintView<Bits>* database,
    size_t num_fingerprints,
    float* results
) {
    for (size_t i = 0; i < num_fingerprints; ++i) {
        results[i] = tanimoto_simd<Bits>(query, database[i], Level);
    }
}

template<size_t Bits, SIMDLevel Level = SIMDLevel::AVX512>
void tanimoto_many_to_many_simd(
    const FingerprintView<Bits>* fingerprints1,
    size_t num_fingerprints1,
    const FingerprintView<Bits>* fingerprints2,
    size_t num_fingerprints2,
    float* results
) {
    for (size_t i = 0; i < num_fingerprints1; ++i) {
        for (size_t j = 0; j < num_fingerprints2; ++j) {
            results[i * num_fingerprints2 + j] = tanimoto_simd<Bits>(fingerprints1[i], fingerprints2[j], Level);
        }
    }
}

} // namespace tanimoto

#endif // TANIMOTO_SIMD_KERNELS_HPP