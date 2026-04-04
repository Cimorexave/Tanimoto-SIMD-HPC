#include "tanimoto/tanimoto.hpp"
#include "tanimoto/simd_kernels.hpp"
#include "tanimoto/parallel.hpp"
#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <iomanip>
#include <cmath>

using namespace tanimoto;
using namespace std::chrono;

// Generate random fingerprints
template<size_t Bits>
std::vector<FingerprintView<Bits>> generate_random_fingerprints(size_t count, std::mt19937_64& rng) {
    std::vector<FingerprintView<Bits>> fingerprints;
    std::vector<uint64_t*> allocated_ptrs;
    
    std::uniform_int_distribution<uint64_t> dist(0, UINT64_MAX);
    
    for (size_t i = 0; i < count; ++i) {
        uint64_t* data = static_cast<uint64_t*>(aligned_alloc(64, Bits / 8));
        for (size_t j = 0; j < Bits / 64; ++j) {
            data[j] = dist(rng);
        }
        fingerprints.emplace_back(data);
        allocated_ptrs.push_back(data);
    }
    
    // Note: Memory leak for simplicity in benchmark
    // In real code, we would need to track and free these allocations
    return fingerprints;
}

// Benchmark single comparison
template<size_t Bits>
void benchmark_single_comparison(const std::vector<FingerprintView<Bits>>& fingerprints) {
    if (fingerprints.size() < 2) return;
    
    std::cout << "\n=== Benchmarking Single Comparison (" << Bits << "-bit) ===\n";
    
    // Warm up
    for (int i = 0; i < 100; ++i) {
        tanimoto_scalar(fingerprints[0], fingerprints[1]);
    }
    
    // Benchmark scalar
    auto start = high_resolution_clock::now();
    const int iterations = 100000;
    float result = 0.0f;
    for (int i = 0; i < iterations; ++i) {
        result += tanimoto_scalar(fingerprints[i % (fingerprints.size() - 1)], 
                                 fingerprints[(i + 1) % (fingerprints.size() - 1)]);
    }
    auto end = high_resolution_clock::now();
    auto scalar_time = duration_cast<microseconds>(end - start).count() / 1000.0;
    
    std::cout << "Scalar: " << std::fixed << std::setprecision(2) 
              << scalar_time << " ms for " << iterations << " comparisons (" 
              << (iterations / scalar_time * 1000) << " comparisons/sec)\n";
    
    // Benchmark AVX2 if available
    SIMDLevel level = detect_simd_level();
    if (level >= SIMDLevel::AVX2) {
        start = high_resolution_clock::now();
        for (int i = 0; i < iterations; ++i) {
            result += tanimoto_avx2(fingerprints[i % (fingerprints.size() - 1)], 
                                   fingerprints[(i + 1) % (fingerprints.size() - 1)]);
        }
        end = high_resolution_clock::now();
        auto avx2_time = duration_cast<microseconds>(end - start).count() / 1000.0;
        
        std::cout << "AVX2:   " << std::fixed << std::setprecision(2) 
                  << avx2_time << " ms for " << iterations << " comparisons (" 
                  << (iterations / avx2_time * 1000) << " comparisons/sec)\n";
        std::cout << "Speedup: " << std::setprecision(2) 
                  << (scalar_time / avx2_time) << "x\n";
    }
    
    // Use result to prevent compiler optimization
    std::cout << "(Result sum: " << result << " - ignore this)\n";
}

// Benchmark one-to-many comparison
template<size_t Bits>
void benchmark_one_to_many(const std::vector<FingerprintView<Bits>>& fingerprints) {
    if (fingerprints.size() < 100) return;
    
    std::cout << "\n=== Benchmarking One-to-Many (" << Bits << "-bit) ===\n";
    
    const size_t query_count = 10;
    const size_t db_size = 1000;
    
    // Prepare results array
    std::vector<float> results(db_size);
    
    // Benchmark scalar
    auto start = high_resolution_clock::now();
    for (size_t q = 0; q < query_count; ++q) {
        tanimoto_one_to_many_scalar(
            fingerprints[q],
            &fingerprints[query_count],
            db_size,
            results.data()
        );
    }
    auto end = high_resolution_clock::now();
    auto scalar_time = duration_cast<microseconds>(end - start).count() / 1000.0;
    size_t total_comparisons = query_count * db_size;
    
    std::cout << "Scalar: " << std::fixed << std::setprecision(2) 
              << scalar_time << " ms for " << total_comparisons << " comparisons (" 
              << (total_comparisons / scalar_time * 1000) << " comparisons/sec)\n";
    
    // Benchmark with OpenMP
    SIMDLevel level = detect_simd_level();
    OpenMPConfig config;
    config.num_threads = omp_get_max_threads();
    
    start = high_resolution_clock::now();
    for (size_t q = 0; q < query_count; ++q) {
        tanimoto_one_to_many_parallel_auto(
            fingerprints[q],
            &fingerprints[query_count],
            db_size,
            results.data(),
            config
        );
    }
    end = high_resolution_clock::now();
    auto parallel_time = duration_cast<microseconds>(end - start).count() / 1000.0;
    
    std::cout << "Parallel (" << config.num_threads << " threads): " 
              << std::fixed << std::setprecision(2) 
              << parallel_time << " ms for " << total_comparisons << " comparisons (" 
              << (total_comparisons / parallel_time * 1000) << " comparisons/sec)\n";
    std::cout << "Speedup: " << std::setprecision(2) 
              << (scalar_time / parallel_time) << "x\n";
    std::cout << "Efficiency: " << std::setprecision(2) 
              << (scalar_time / parallel_time / config.num_threads * 100) << "%\n";
}

// Benchmark many-to-many comparison
template<size_t Bits>
void benchmark_many_to_many(const std::vector<FingerprintView<Bits>>& fingerprints) {
    if (fingerprints.size() < 200) return;
    
    std::cout << "\n=== Benchmarking Many-to-Many (" << Bits << "-bit) ===\n";
    
    const size_t set1_size = 100;
    const size_t set2_size = 100;
    
    // Prepare results matrix
    std::vector<float> results(set1_size * set2_size);
    
    // Benchmark scalar
    auto start = high_resolution_clock::now();
    tanimoto_many_to_many_scalar(
        &fingerprints[0],
        set1_size,
        &fingerprints[set1_size],
        set2_size,
        results.data()
    );
    auto end = high_resolution_clock::now();
    auto scalar_time = duration_cast<microseconds>(end - start).count() / 1000.0;
    size_t total_comparisons = set1_size * set2_size;
    
    std::cout << "Scalar: " << std::fixed << std::setprecision(2) 
              << scalar_time << " ms for " << total_comparisons << " comparisons (" 
              << (total_comparisons / scalar_time * 1000) << " comparisons/sec)\n";
    
    // Benchmark with OpenMP
    OpenMPConfig config;
    config.num_threads = omp_get_max_threads();
    
    start = high_resolution_clock::now();
    tanimoto_many_to_many_parallel_auto(
        &fingerprints[0],
        set1_size,
        &fingerprints[set1_size],
        set2_size,
        results.data(),
        config
    );
    end = high_resolution_clock::now();
    auto parallel_time = duration_cast<microseconds>(end - start).count() / 1000.0;
    
    std::cout << "Parallel (" << config.num_threads << " threads): " 
              << std::fixed << std::setprecision(2) 
              << parallel_time << " ms for " << total_comparisons << " comparisons (" 
              << (total_comparisons / parallel_time * 1000) << " comparisons/sec)\n";
    std::cout << "Speedup: " << std::setprecision(2) 
              << (scalar_time / parallel_time) << "x\n";
}

// Memory bandwidth test
template<size_t Bits>
void benchmark_memory_bandwidth(const std::vector<FingerprintView<Bits>>& fingerprints) {
    std::cout << "\n=== Memory Bandwidth Test (" << Bits << "-bit) ===\n";
    
    const size_t num_fp = 10000;
    if (fingerprints.size() < num_fp) return;
    
    // Simple memory copy benchmark for comparison
    size_t total_bytes = num_fp * (Bits / 8);
    
    auto start = high_resolution_clock::now();
    for (size_t i = 0; i < 100; ++i) {
        // Just access memory to measure bandwidth
        volatile uint64_t sum = 0;
        for (size_t j = 0; j < num_fp; ++j) {
            for (size_t k = 0; k < Bits / 64; ++k) {
                sum += fingerprints[j][k];
            }
        }
    }
    auto end = high_resolution_clock::now();
    auto time_ms = duration_cast<microseconds>(end - start).count() / 1000.0;
    
    double bandwidth = (total_bytes * 100) / (time_ms * 1e6); // GB/s
    std::cout << "Memory bandwidth estimate: " << std::fixed << std::setprecision(2) 
              << bandwidth << " GB/s\n";
}

int main() {
    std::cout << "Tanimoto-SIMD-HPC Performance Benchmark\n";
    std::cout << "=======================================\n";
    
    // Initialize random number generator
    std::mt19937_64 rng(42);
    
    // Detect SIMD level
    SIMDLevel level = detect_simd_level();
    std::cout << "Detected SIMD level: " << simd_level_to_string(level) << "\n";
    std::cout << "OpenMP max threads: " << omp_get_max_threads() << "\n";
    
    // Generate test data
    std::cout << "\nGenerating test fingerprints...\n";
    auto fingerprints_1024 = generate_random_fingerprints<1024>(10000, rng);
    auto fingerprints_2048 = generate_random_fingerprints<2048>(5000, rng);
    std::cout << "Generated " << fingerprints_1024.size() << " 1024-bit fingerprints\n";
    std::cout << "Generated " << fingerprints_2048.size() << " 2048-bit fingerprints\n";
    
    // Run benchmarks
    benchmark_single_comparison(fingerprints_1024);
    benchmark_one_to_many(fingerprints_1024);
    benchmark_many_to_many(fingerprints_1024);
    benchmark_memory_bandwidth(fingerprints_1024);
    
    // Also benchmark 2048-bit fingerprints
    if (fingerprints_2048.size() >= 200) {
        benchmark_single_comparison(fingerprints_2048);
        benchmark_one_to_many(fingerprints_2048);
    }
    
    std::cout << "\n=== Benchmark Complete ===\n";
    
    // Performance summary
    std::cout << "\nPerformance Summary:\n";
    std::cout << "1. SIMD acceleration: " << simd_level_to_string(level) << " available\n";
    std::cout << "2. Parallel scaling: Up to " << omp_get_max_threads() << " threads\n";
    std::cout << "3. Memory alignment: 64-byte aligned for AVX-512 compatibility\n";
    std::cout << "4. Fingerprint sizes: 1024-bit and 2048-bit supported\n";
    
    return 0;
}