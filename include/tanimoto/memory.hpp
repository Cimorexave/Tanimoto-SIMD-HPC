#ifndef TANIMOTO_MEMORY_HPP
#define TANIMOTO_MEMORY_HPP

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <memory>
#include <limits>
#include <cstring>

namespace tanimoto {

// Memory alignment constants
constexpr size_t CACHE_LINE_SIZE = 64; // 64 bytes for most modern CPUs
constexpr size_t AVX512_ALIGNMENT = 64; // AVX-512 requires 64-byte alignment
constexpr size_t AVX2_ALIGNMENT = 32;   // AVX2 requires 32-byte alignment
constexpr size_t DEFAULT_ALIGNMENT = AVX512_ALIGNMENT;

// Check if pointer is aligned to specified boundary
inline bool is_aligned(const void* ptr, size_t alignment) {
    return (reinterpret_cast<uintptr_t>(ptr) & (alignment - 1)) == 0;
}

// Aligned memory allocation
void* aligned_alloc(size_t alignment, size_t size);
void aligned_free(void* ptr);

// Aligned allocator for STL containers
template<typename T, size_t Alignment = DEFAULT_ALIGNMENT>
class AlignedAllocator {
public:
    using value_type = T;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using propagate_on_container_move_assignment = std::true_type;
    using is_always_equal = std::true_type;
    
    template<typename U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };
    
    AlignedAllocator() = default;
    
    template<typename U>
    AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}
    
    T* allocate(size_type n) {
        if (n > std::numeric_limits<size_type>::max() / sizeof(T)) {
            throw std::bad_alloc();
        }
        
        void* ptr = aligned_alloc(Alignment, n * sizeof(T));
        if (!ptr) {
            throw std::bad_alloc();
        }
        
        return static_cast<T*>(ptr);
    }
    
    void deallocate(T* ptr, size_type) noexcept {
        aligned_free(ptr);
    }
    
    template<typename U>
    bool operator==(const AlignedAllocator<U, Alignment>&) const noexcept {
        return true;
    }
    
    template<typename U>
    bool operator!=(const AlignedAllocator<U, Alignment>&) const noexcept {
        return false;
    }
};

// Aligned buffer for fingerprint data
template<size_t Bits, size_t Alignment = DEFAULT_ALIGNMENT>
class AlignedFingerprintBuffer {
public:
    static constexpr size_t num_bytes = Bits / 8;
    static constexpr size_t num_words = Bits / 64;
    
    AlignedFingerprintBuffer() : data_(static_cast<uint64_t*>(aligned_alloc(Alignment, num_bytes))) {
        if (data_) {
            std::fill(data_, data_ + num_words, 0);
        }
    }
    
    explicit AlignedFingerprintBuffer(const uint8_t* source)
        : data_(static_cast<uint64_t*>(aligned_alloc(Alignment, num_bytes))) {
        if (data_ && source) {
            memcpy(data_, source, num_bytes);
        }
    }
    
    ~AlignedFingerprintBuffer() {
        if (data_) {
            aligned_free(data_);
        }
    }
    
    // Move constructor
    AlignedFingerprintBuffer(AlignedFingerprintBuffer&& other) noexcept 
        : data_(other.data_) {
        other.data_ = nullptr;
    }
    
    // Move assignment
    AlignedFingerprintBuffer& operator=(AlignedFingerprintBuffer&& other) noexcept {
        if (this != &other) {
            if (data_) {
                aligned_free(data_);
            }
            data_ = other.data_;
            other.data_ = nullptr;
        }
        return *this;
    }
    
    // Delete copy operations
    AlignedFingerprintBuffer(const AlignedFingerprintBuffer&) = delete;
    AlignedFingerprintBuffer& operator=(const AlignedFingerprintBuffer&) = delete;
    
    // Accessors
    uint64_t* data() { return data_; }
    const uint64_t* data() const { return data_; }
    
    uint8_t* bytes() { return reinterpret_cast<uint8_t*>(data_); }
    const uint8_t* bytes() const { return reinterpret_cast<const uint8_t*>(data_); }
    
    bool valid() const { return data_ != nullptr; }
    
    // Check alignment
    bool is_aligned() const {
        return tanimoto::is_aligned(data_, Alignment);
    }
    
    // Copy from unaligned source with alignment
    void copy_from(const uint8_t* source) {
        if (data_ && source) {
            memcpy(data_, source, num_bytes);
        }
    }
    
    // Copy to unaligned destination
    void copy_to(uint8_t* dest) const {
        if (data_ && dest) {
            memcpy(dest, data_, num_bytes);
        }
    }
    
private:
    uint64_t* data_;
};

// Helper functions for batch allocation
template<size_t Bits, size_t Alignment = DEFAULT_ALIGNMENT>
AlignedFingerprintBuffer<Bits, Alignment>* allocate_fingerprint_batch(size_t count) {
    size_t total_size = count * (Bits / 8);
    uint8_t* raw_data = static_cast<uint8_t*>(aligned_alloc(Alignment, total_size));
    
    if (!raw_data) {
        return nullptr;
    }
    
    // Create array of views
    auto* buffers = new AlignedFingerprintBuffer<Bits, Alignment>[count];
    for (size_t i = 0; i < count; ++i) {
        // Manually construct each buffer with pre-allocated memory
        uint8_t* ptr = raw_data + i * (Bits / 8);
        // Note: This is a simplified approach - in practice we'd need to manage memory differently
    }
    
    // For now, return nullptr as this is a placeholder
    // TODO: Implement proper batch allocation
    return nullptr;
}

// Memory pool for repeated allocations
class MemoryPool {
public:
    MemoryPool(size_t block_size, size_t alignment = DEFAULT_ALIGNMENT);
    ~MemoryPool();
    
    void* allocate();
    void deallocate(void* ptr);
    
    size_t block_size() const { return block_size_; }
    size_t alignment() const { return alignment_; }
    size_t allocated_count() const { return allocated_count_; }
    size_t total_capacity() const { return total_capacity_; }
    
private:
    size_t block_size_;
    size_t alignment_;
    size_t allocated_count_;
    size_t total_capacity_;
    void* free_list_;
};

} // namespace tanimoto

#endif // TANIMOTO_MEMORY_HPP