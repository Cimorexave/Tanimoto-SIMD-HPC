#include "tanimoto/simd_kernels.hpp"
#include <cstring>

namespace tanimoto {

// CPU feature detection
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif

// CPUID wrapper
void cpuid(int cpu_info[4], int info_type) {
#if defined(_MSC_VER)
    __cpuid(cpu_info, info_type);
#elif defined(__GNUC__) || defined(__clang__)
    __cpuid_count(info_type, 0, cpu_info[0], cpu_info[1], cpu_info[2], cpu_info[3]);
#else
    cpu_info[0] = cpu_info[1] = cpu_info[2] = cpu_info[3] = 0;
#endif
}

// Check for AVX-512 support (requires OS support for extended registers)
bool has_avx512() {
#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
    // Check CPUID for AVX-512F and AVX-512VPOPCNTDQ
    int cpu_info[4];
    
    // Check for AVX-512F (bit 16 of EBX from leaf 7)
    cpuid(cpu_info, 7);
    if (!(cpu_info[1] & (1 << 16))) {
        return false; // No AVX-512F
    }
    
    // Check for AVX-512VPOPCNTDQ (bit 14 of ECX from leaf 7)
    if (!(cpu_info[2] & (1 << 14))) {
        return false; // No VPOPCNTDQ
    }
    
    // Check OS support for extended registers (XGETBV with XCR0)
#if defined(_MSC_VER)
    unsigned long long xcr0 = _xgetbv(_XCR_XFEATURE_ENABLED_MASK);
#elif defined(__GNUC__) || defined(__clang__)
    unsigned long long xcr0;
    asm volatile("xgetbv" : "=A"(xcr0) : "c"(0) : "%edx");
#else
    unsigned long long xcr0 = 0;
#endif
    
    // Check that OS has enabled AVX-512 registers (bits 7-5: OPMASK, ZMM_Hi256, Hi16_ZMM)
    if ((xcr0 & 0xE0) != 0xE0) {
        return false; // OS doesn't support AVX-512
    }
    
    return true;
#else
    return false;
#endif
}

// Check for AVX2 support
bool has_avx2() {
#if defined(__AVX2__)
    int cpu_info[4];
    
    // Check for AVX2 (bit 5 of EBX from leaf 7)
    cpuid(cpu_info, 7);
    if (!(cpu_info[1] & (1 << 5))) {
        return false;
    }
    
    // Check OS support for AVX (XGETBV with XCR0)
#if defined(_MSC_VER)
    unsigned long long xcr0 = _xgetbv(_XCR_XFEATURE_ENABLED_MASK);
#elif defined(__GNUC__) || defined(__clang__)
    unsigned long long xcr0;
    asm volatile("xgetbv" : "=A"(xcr0) : "c"(0) : "%edx");
#else
    unsigned long long xcr0 = 0;
#endif
    
    // Check that OS has enabled AVX registers (bits 2-1: XMM and YMM)
    if ((xcr0 & 0x6) != 0x6) {
        return false;
    }
    
    return true;
#else
    return false;
#endif
}

// Runtime SIMD level detection with CPUID
SIMDLevel detect_simd_level_runtime() {
    // Check from most advanced to least
    if (has_avx512()) {
        return SIMDLevel::AVX512;
    } else if (has_avx2()) {
        return SIMDLevel::AVX2;
    } else {
        return SIMDLevel::SCALAR;
    }
}

// Global SIMD level (initialized on first use)
SIMDLevel get_simd_level() {
    static SIMDLevel level = detect_simd_level_runtime();
    return level;
}

// String representation of SIMD level
const char* simd_level_to_string(SIMDLevel level) {
    switch (level) {
        case SIMDLevel::AVX512: return "AVX-512";
        case SIMDLevel::AVX2: return "AVX2";
        case SIMDLevel::SCALAR: return "Scalar";
        default: return "Unknown";
    }
}

// SIMD-optimized batch operations with automatic dispatch
template<size_t Bits>
void tanimoto_one_to_many_auto(
    const FingerprintView<Bits>& query,
    const FingerprintView<Bits>* database,
    size_t num_fingerprints,
    float* results
) {
    SIMDLevel level = get_simd_level();
    
    switch (level) {
        case SIMDLevel::AVX512:
            tanimoto_one_to_many_simd<Bits, SIMDLevel::AVX512>(query, database, num_fingerprints, results);
            break;
        case SIMDLevel::AVX2:
            tanimoto_one_to_many_simd<Bits, SIMDLevel::AVX2>(query, database, num_fingerprints, results);
            break;
        case SIMDLevel::SCALAR:
        default:
            tanimoto_one_to_many_scalar<Bits>(query, database, num_fingerprints, results);
            break;
    }
}

template<size_t Bits>
void tanimoto_many_to_many_auto(
    const FingerprintView<Bits>* fingerprints1,
    size_t num_fingerprints1,
    const FingerprintView<Bits>* fingerprints2,
    size_t num_fingerprints2,
    float* results
) {
    SIMDLevel level = get_simd_level();
    
    switch (level) {
        case SIMDLevel::AVX512:
            tanimoto_many_to_many_simd<Bits, SIMDLevel::AVX512>(
                fingerprints1, num_fingerprints1,
                fingerprints2, num_fingerprints2,
                results
            );
            break;
        case SIMDLevel::AVX2:
            tanimoto_many_to_many_simd<Bits, SIMDLevel::AVX2>(
                fingerprints1, num_fingerprints1,
                fingerprints2, num_fingerprints2,
                results
            );
            break;
        case SIMDLevel::SCALAR:
        default:
            tanimoto_many_to_many_scalar<Bits>(
                fingerprints1, num_fingerprints1,
                fingerprints2, num_fingerprints2,
                results
            );
            break;
    }
}

// Explicit template instantiations
template void tanimoto_one_to_many_auto<1024>(
    const FingerprintView<1024>& query,
    const FingerprintView<1024>* database,
    size_t num_fingerprints,
    float* results
);

template void tanimoto_one_to_many_auto<2048>(
    const FingerprintView<2048>& query,
    const FingerprintView<2048>* database,
    size_t num_fingerprints,
    float* results
);

template void tanimoto_many_to_many_auto<1024>(
    const FingerprintView<1024>* fingerprints1,
    size_t num_fingerprints1,
    const FingerprintView<1024>* fingerprints2,
    size_t num_fingerprints2,
    float* results
);

template void tanimoto_many_to_many_auto<2048>(
    const FingerprintView<2048>* fingerprints1,
    size_t num_fingerprints1,
    const FingerprintView<2048>* fingerprints2,
    size_t num_fingerprints2,
    float* results
);

} // namespace tanimoto