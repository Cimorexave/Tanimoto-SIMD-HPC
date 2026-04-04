#ifndef TANIMOTO_TANIMOTO_HPP
#define TANIMOTO_TANIMOTO_HPP

#include <cstdint>
#include <cstddef>
#include <type_traits>
#include <immintrin.h>

namespace tanimoto {

// Constants
constexpr size_t FINGERPRINT_1024_BITS = 1024;
constexpr size_t FINGERPRINT_1024_BYTES = FINGERPRINT_1024_BITS / 8;  // 128 bytes
constexpr size_t FINGERPRINT_1024_WORDS = FINGERPRINT_1024_BITS / 64; // 16 64-bit words

constexpr size_t FINGERPRINT_2048_BITS = 2048;
constexpr size_t FINGERPRINT_2048_BYTES = FINGERPRINT_2048_BITS / 8;  // 256 bytes
constexpr size_t FINGERPRINT_2048_WORDS = FINGERPRINT_2048_BITS / 64; // 32 64-bit words

// Forward declarations
template<size_t Bits>
class FingerprintView;

// Memory alignment utilities
void* aligned_alloc(size_t alignment, size_t size);
void aligned_free(void* ptr);

// Bit counting utilities
uint64_t popcnt_u64(uint64_t x);
uint64_t popcnt_array(const uint64_t* data, size_t num_words);

// Scalar Tanimoto similarity calculation
template<size_t Bits>
float tanimoto_scalar(const FingerprintView<Bits>& fp1, const FingerprintView<Bits>& fp2);

// SIMD Tanimoto similarity calculation (declarations only, implementations in simd_kernels.hpp)
template<size_t Bits>
float tanimoto_avx2(const FingerprintView<Bits>& fp1, const FingerprintView<Bits>& fp2);

template<size_t Bits>
float tanimoto_avx512(const FingerprintView<Bits>& fp1, const FingerprintView<Bits>& fp2);

// Fingerprint view class - provides a view into fingerprint data
template<size_t Bits>
class FingerprintView {
    static_assert(Bits == 1024 || Bits == 2048, "Only 1024-bit and 2048-bit fingerprints are supported");
    
public:
    static constexpr size_t num_bits = Bits;
    static constexpr size_t num_bytes = Bits / 8;
    static constexpr size_t num_words = Bits / 64;
    
    FingerprintView(const uint8_t* data) : data_(reinterpret_cast<const uint64_t*>(data)) {}
    FingerprintView(const uint64_t* data) : data_(data) {}
    
    // Accessors
    const uint64_t* data() const { return data_; }
    const uint64_t& operator[](size_t i) const { return data_[i]; }
    
    // Calculate intersection count (bits in common)
    uint64_t intersection_count(const FingerprintView<Bits>& other) const {
        uint64_t count = 0;
        for (size_t i = 0; i < num_words; ++i) {
            count += popcnt_u64(data_[i] & other.data_[i]);
        }
        return count;
    }
    
    // Calculate union count (total bits set in either fingerprint)
    uint64_t union_count(const FingerprintView<Bits>& other) const {
        uint64_t count = 0;
        for (size_t i = 0; i < num_words; ++i) {
            count += popcnt_u64(data_[i] | other.data_[i]);
        }
        return count;
    }
    
    // Calculate popcount (number of bits set)
    uint64_t popcount() const {
        return popcnt_array(data_, num_words);
    }
    
private:
    const uint64_t* data_;
};

// Specializations for common fingerprint sizes
using FingerprintView1024 = FingerprintView<1024>;
using FingerprintView2048 = FingerprintView<2048>;

// Scalar implementation of Tanimoto similarity
template<size_t Bits>
float tanimoto_scalar(const FingerprintView<Bits>& fp1, const FingerprintView<Bits>& fp2) {
    uint64_t intersection = 0;
    uint64_t union_cnt = 0;
    
    for (size_t i = 0; i < FingerprintView<Bits>::num_words; ++i) {
        uint64_t a = fp1[i];
        uint64_t b = fp2[i];
        uint64_t and_val = a & b;
        uint64_t or_val = a | b;
        
        intersection += popcnt_u64(and_val);
        union_cnt += popcnt_u64(or_val);
    }
    
    if (union_cnt == 0) {
        return 1.0f; // Both fingerprints are all zeros
    }
    
    return static_cast<float>(intersection) / static_cast<float>(union_cnt);
}

// Batch calculation functions
template<size_t Bits>
void tanimoto_one_to_many_scalar(
    const FingerprintView<Bits>& query,
    const FingerprintView<Bits>* database,
    size_t num_fingerprints,
    float* results
) {
    for (size_t i = 0; i < num_fingerprints; ++i) {
        results[i] = tanimoto_scalar(query, database[i]);
    }
}

template<size_t Bits>
void tanimoto_many_to_many_scalar(
    const FingerprintView<Bits>* fingerprints1,
    size_t num_fingerprints1,
    const FingerprintView<Bits>* fingerprints2,
    size_t num_fingerprints2,
    float* results
) {
    for (size_t i = 0; i < num_fingerprints1; ++i) {
        for (size_t j = 0; j < num_fingerprints2; ++j) {
            results[i * num_fingerprints2 + j] = tanimoto_scalar(fingerprints1[i], fingerprints2[j]);
        }
    }
}

} // namespace tanimoto

#endif // TANIMOTO_TANIMOTO_HPP