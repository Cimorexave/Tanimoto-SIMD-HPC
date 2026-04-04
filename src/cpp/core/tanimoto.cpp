#include "tanimoto/tanimoto.hpp"
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#include <malloc.h>
#else
#include <stdlib.h>
#endif

namespace tanimoto {

// Memory alignment utilities
void* aligned_alloc(size_t alignment, size_t size) {
    // Ensure alignment is power of 2 and at least sizeof(void*)
    if (alignment < sizeof(void*)) {
        alignment = sizeof(void*);
    }
    
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, size) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

void aligned_free(void* ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

// Bit counting utilities using hardware POPCNT instruction when available
uint64_t popcnt_u64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#elif defined(_MSC_VER) && defined(_WIN64)
    return __popcnt64(x);
#elif defined(_MSC_VER) && defined(_WIN32)
    return __popcnt(x & 0xFFFFFFFF) + __popcnt(x >> 32);
#else
    // Fallback software implementation
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (x * 0x0101010101010101ULL) >> 56;
#endif
}

uint64_t popcnt_array(const uint64_t* data, size_t num_words) {
    uint64_t total = 0;
    for (size_t i = 0; i < num_words; ++i) {
        total += popcnt_u64(data[i]);
    }
    return total;
}

// Explicit template instantiations for common fingerprint sizes
template class FingerprintView<1024>;
template class FingerprintView<2048>;

template float tanimoto_scalar<1024>(const FingerprintView<1024>&, const FingerprintView<1024>&);
template float tanimoto_scalar<2048>(const FingerprintView<2048>&, const FingerprintView<2048>&);

template void tanimoto_one_to_many_scalar<1024>(
    const FingerprintView<1024>& query,
    const FingerprintView<1024>* database,
    size_t num_fingerprints,
    float* results
);

template void tanimoto_one_to_many_scalar<2048>(
    const FingerprintView<2048>& query,
    const FingerprintView<2048>* database,
    size_t num_fingerprints,
    float* results
);

template void tanimoto_many_to_many_scalar<1024>(
    const FingerprintView<1024>* fingerprints1,
    size_t num_fingerprints1,
    const FingerprintView<1024>* fingerprints2,
    size_t num_fingerprints2,
    float* results
);

template void tanimoto_many_to_many_scalar<2048>(
    const FingerprintView<2048>* fingerprints1,
    size_t num_fingerprints1,
    const FingerprintView<2048>* fingerprints2,
    size_t num_fingerprints2,
    float* results
);

} // namespace tanimoto