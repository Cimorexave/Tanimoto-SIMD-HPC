#ifndef TANIMOTO_PARALLEL_HPP
#define TANIMOTO_PARALLEL_HPP

#include "tanimoto.hpp"
#include "simd_kernels.hpp"
#include <omp.h>
#include <cstddef>
#include <algorithm>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif

namespace tanimoto {

// OpenMP configuration
struct OpenMPConfig {
    int num_threads = 0;           // 0 = use default
    int chunk_size = 0;            // 0 = use default scheduling
    bool dynamic_scheduling = true;
    bool nested_parallelism = false;
    bool thread_affinity = false;
};

// Get default OpenMP configuration
OpenMPConfig get_default_openmp_config() {
    OpenMPConfig config;
    config.num_threads = omp_get_max_threads();
    config.chunk_size = 0;  // Let OpenMP decide
    config.dynamic_scheduling = true;
    config.nested_parallelism = false;
    config.thread_affinity = false;
    return config;
}

// Set OpenMP configuration
void set_openmp_config(const OpenMPConfig& config) {
    if (config.num_threads > 0) {
        omp_set_num_threads(config.num_threads);
    }
    
    if (config.nested_parallelism) {
        omp_set_nested(1);
    } else {
        omp_set_nested(0);
    }
    
    // Note: Thread affinity control is platform-specific
    // and may require additional setup
}

// Parallel one-to-many comparison with OpenMP
template<size_t Bits, SIMDLevel Level = SIMDLevel::AVX512>
void tanimoto_one_to_many_parallel(
    const FingerprintView<Bits>& query,
    const FingerprintView<Bits>* database,
    size_t num_fingerprints,
    float* results,
    const OpenMPConfig& config = get_default_openmp_config()
) {
    // Set OpenMP configuration
    int original_threads = omp_get_max_threads();
    if (config.num_threads > 0) {
        omp_set_num_threads(config.num_threads);
    }
    
    // Choose scheduling based on configuration
    if (config.dynamic_scheduling) {
        if (config.chunk_size > 0) {
            #pragma omp parallel for schedule(dynamic, config.chunk_size)
            for (size_t i = 0; i < num_fingerprints; ++i) {
                results[i] = tanimoto_simd<Bits>(query, database[i], Level);
            }
        } else {
            #pragma omp parallel for schedule(dynamic)
            for (size_t i = 0; i < num_fingerprints; ++i) {
                results[i] = tanimoto_simd<Bits>(query, database[i], Level);
            }
        }
    } else {
        if (config.chunk_size > 0) {
            #pragma omp parallel for schedule(static, config.chunk_size)
            for (size_t i = 0; i < num_fingerprints; ++i) {
                results[i] = tanimoto_simd<Bits>(query, database[i], Level);
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < num_fingerprints; ++i) {
                results[i] = tanimoto_simd<Bits>(query, database[i], Level);
            }
        }
    }
    
    // Restore original thread count
    if (config.num_threads > 0) {
        omp_set_num_threads(original_threads);
    }
}

// Parallel many-to-many comparison with OpenMP (blocked for cache efficiency)
template<size_t Bits, SIMDLevel Level = SIMDLevel::AVX512>
void tanimoto_many_to_many_parallel(
    const FingerprintView<Bits>* fingerprints1,
    size_t num_fingerprints1,
    const FingerprintView<Bits>* fingerprints2,
    size_t num_fingerprints2,
    float* results,
    const OpenMPConfig& config = get_default_openmp_config(),
    size_t block_size = 64  // Cache-friendly block size
) {
    // Set OpenMP configuration
    int original_threads = omp_get_max_threads();
    if (config.num_threads > 0) {
        omp_set_num_threads(config.num_threads);
    }
    
    // Blocked parallel processing for cache efficiency
    #pragma omp parallel
    {
        // Each thread processes blocks of fingerprints
        #pragma omp for schedule(dynamic) collapse(2)
        for (size_t i_block = 0; i_block < num_fingerprints1; i_block += block_size) {
            for (size_t j_block = 0; j_block < num_fingerprints2; j_block += block_size) {
                // Process block
                size_t i_end = std::min(i_block + block_size, num_fingerprints1);
                size_t j_end = std::min(j_block + block_size, num_fingerprints2);
                
                for (size_t i = i_block; i < i_end; ++i) {
                    for (size_t j = j_block; j < j_end; ++j) {
                        results[i * num_fingerprints2 + j] = 
                            tanimoto_simd<Bits>(fingerprints1[i], fingerprints2[j], Level);
                    }
                }
            }
        }
    }
    
    // Restore original thread count
    if (config.num_threads > 0) {
        omp_set_num_threads(original_threads);
    }
}

// Parallel one-to-many with automatic SIMD dispatch
template<size_t Bits>
void tanimoto_one_to_many_parallel_auto(
    const FingerprintView<Bits>& query,
    const FingerprintView<Bits>* database,
    size_t num_fingerprints,
    float* results,
    const OpenMPConfig& config = get_default_openmp_config()
) {
    SIMDLevel level = get_simd_level();
    
    switch (level) {
        case SIMDLevel::AVX512:
            tanimoto_one_to_many_parallel<Bits, SIMDLevel::AVX512>(
                query, database, num_fingerprints, results, config
            );
            break;
        case SIMDLevel::AVX2:
            tanimoto_one_to_many_parallel<Bits, SIMDLevel::AVX2>(
                query, database, num_fingerprints, results, config
            );
            break;
        case SIMDLevel::SCALAR:
        default:
            tanimoto_one_to_many_parallel<Bits, SIMDLevel::SCALAR>(
                query, database, num_fingerprints, results, config
            );
            break;
    }
}

// Thread-local resources for performance optimization
template<typename T>
class ThreadLocalStorage {
public:
    ThreadLocalStorage(size_t size_per_thread) 
        : size_per_thread_(size_per_thread) {
        int max_threads = omp_get_max_threads();
        data_.resize(max_threads * size_per_thread_);
    }
    
    T* get_thread_data() {
        int thread_id = omp_get_thread_num();
        return &data_[thread_id * size_per_thread_];
    }
    
    const T* get_thread_data() const {
        int thread_id = omp_get_thread_num();
        return &data_[thread_id * size_per_thread_];
    }
    
    size_t size_per_thread() const { return size_per_thread_; }
    size_t total_size() const { return data_.size(); }
    
private:
    size_t size_per_thread_;
    std::vector<T> data_;
};

// Performance monitoring utilities
class ParallelPerformanceMonitor {
public:
    ParallelPerformanceMonitor() {
        reset();
    }
    
    void start() {
        start_time_ = omp_get_wtime();
    }
    
    void stop() {
        end_time_ = omp_get_wtime();
        elapsed_time_ = end_time_ - start_time_;
    }
    
    double elapsed_time() const { return elapsed_time_; }
    
    double compute_throughput(size_t num_operations) const {
        if (elapsed_time_ <= 0.0) return 0.0;
        return num_operations / elapsed_time_;
    }
    
    double compute_speedup(double serial_time) const {
        if (elapsed_time_ <= 0.0) return 1.0;
        return serial_time / elapsed_time_;
    }
    
    double compute_efficiency(double serial_time, int num_threads) const {
        double speedup = compute_speedup(serial_time);
        return speedup / num_threads;
    }
    
    void reset() {
        start_time_ = 0.0;
        end_time_ = 0.0;
        elapsed_time_ = 0.0;
    }
    
private:
    double start_time_;
    double end_time_;
    double elapsed_time_;
};

// Utility to get OpenMP thread information
struct ThreadInfo {
    int thread_id;
    int num_threads;
    int processor_id;
};

ThreadInfo get_thread_info() {
    ThreadInfo info;
    info.thread_id = omp_get_thread_num();
    info.num_threads = omp_get_num_threads();
    
    // Get processor ID (platform-specific)
    #ifdef _WIN32
        info.processor_id = GetCurrentProcessorNumber();
    #elif defined(__linux__)
        info.processor_id = sched_getcpu();
    #else
        info.processor_id = -1;
    #endif
    
    return info;
}

// NUMA-aware allocation (simplified)
template<typename T>
T* numa_aware_alloc(size_t size, int numa_node = -1) {
    // Simplified implementation - in practice would use platform-specific APIs
    // like numa_alloc_onnode() on Linux or VirtualAllocExNuma() on Windows
    return new T[size];
}

template<typename T>
void numa_aware_free(T* ptr) {
    delete[] ptr;
}

} // namespace tanimoto

#endif // TANIMOTO_PARALLEL_HPP