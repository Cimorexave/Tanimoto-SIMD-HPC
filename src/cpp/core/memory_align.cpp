#include "tanimoto/memory.hpp"
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#ifdef _WIN32
#include <malloc.h>
#else
#include <stdlib.h>
#endif

namespace tanimoto {

// Implementation of aligned_alloc and aligned_free (already in tanimoto.cpp)
// These are duplicated here for completeness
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

// MemoryPool implementation
MemoryPool::MemoryPool(size_t block_size, size_t alignment) 
    : block_size_(block_size), alignment_(alignment), 
      allocated_count_(0), total_capacity_(0), free_list_(nullptr) {
    
    // Ensure block size is multiple of alignment
    if (block_size_ % alignment_ != 0) {
        block_size_ = ((block_size_ + alignment_ - 1) / alignment_) * alignment_;
    }
}

MemoryPool::~MemoryPool() {
    // Free all allocated blocks
    // In a real implementation, we would track all allocated blocks
    // and free them here
}

void* MemoryPool::allocate() {
    // Simple implementation - just allocate new block
    // In a real implementation, we would reuse blocks from free_list_
    void* ptr = aligned_alloc(alignment_, block_size_);
    if (ptr) {
        allocated_count_++;
        total_capacity_ += block_size_;
    }
    return ptr;
}

void MemoryPool::deallocate(void* ptr) {
    if (!ptr) return;
    
    // Simple implementation - just free the block
    // In a real implementation, we would add to free_list_ for reuse
    aligned_free(ptr);
    allocated_count_--;
}

// Helper function to allocate aligned array of fingerprints
template<size_t Bits>
uint64_t* allocate_aligned_fingerprints(size_t count, size_t alignment) {
    size_t bytes_per_fp = Bits / 8;
    size_t total_bytes = count * bytes_per_fp;
    
    // Ensure total_bytes is multiple of alignment for proper alignment of each fingerprint
    if (total_bytes % alignment != 0) {
        total_bytes = ((total_bytes + alignment - 1) / alignment) * alignment;
    }
    
    return static_cast<uint64_t*>(aligned_alloc(alignment, total_bytes));
}

// Explicit template instantiations
template uint64_t* allocate_aligned_fingerprints<1024>(size_t, size_t);
template uint64_t* allocate_aligned_fingerprints<2048>(size_t, size_t);

// Function to check if memory range is cache-line aligned
bool is_cache_aligned(const void* ptr, size_t size) {
    uintptr_t start = reinterpret_cast<uintptr_t>(ptr);
    uintptr_t end = start + size;
    
    // Check start alignment
    if ((start & (CACHE_LINE_SIZE - 1)) != 0) {
        return false;
    }
    
    // Check that size is multiple of cache line size
    if ((size & (CACHE_LINE_SIZE - 1)) != 0) {
        return false;
    }
    
    return true;
}

// Function to pad size to cache line boundary
size_t pad_to_cache_line(size_t size) {
    return ((size + CACHE_LINE_SIZE - 1) / CACHE_LINE_SIZE) * CACHE_LINE_SIZE;
}

// Function to pad size to alignment boundary
size_t pad_to_alignment(size_t size, size_t alignment) {
    return ((size + alignment - 1) / alignment) * alignment;
}

// Copy with alignment handling
void* aligned_memcpy(void* dest, const void* src, size_t n, size_t alignment) {
    if (!dest || !src || n == 0) {
        return dest;
    }
    
    // Check if both pointers are aligned
    if (is_aligned(dest, alignment) && is_aligned(src, alignment)) {
        // Use regular memcpy for aligned data
        return std::memcpy(dest, src, n);
    } else {
        // For unaligned data, we need to handle it carefully
        // This is a simple implementation - in practice we might want
        // to use SIMD instructions for unaligned loads/stores
        return std::memcpy(dest, src, n);
    }
}

// Prefetch utilities
void prefetch_for_read(const void* ptr) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 3); // 0 = read, 3 = high temporal locality
#elif defined(_MSC_VER)
    _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T0);
#endif
}

void prefetch_for_write(void* ptr) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 1, 3); // 1 = write, 3 = high temporal locality
#elif defined(_MSC_VER)
    _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T0);
#endif
}

} // namespace tanimoto