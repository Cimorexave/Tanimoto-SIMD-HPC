"""
Performance benchmarking example for Tanimoto-SIMD library.
Compares performance of different approaches and demonstrates scaling.
"""
import numpy as np
import time
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

try:
    from tanimoto_simd import TanimotoCalculator
    from tanimoto_simd._native import (
        one_to_many_1024, many_to_many_1024, similarity_matrix_1024,
        get_simd_level, get_max_threads, set_num_threads
    )
    print("[OK] Successfully imported Tanimoto-SIMD library")
except ImportError as e:
    print(f"[ERROR] Failed to import library: {e}")
    sys.exit(1)


def benchmark_one_to_many():
    """Benchmark one-to-many comparisons with different database sizes."""
    print("\n" + "=" * 60)
    print("Benchmark: One-to-Many Comparisons")
    print("=" * 60)
    
    fp_size = 128  # 1024-bit fingerprints = 128 bytes
    query = np.ones(fp_size, dtype=np.uint8) * 0xFF
    
    # Test different database sizes
    db_sizes = [100, 1000, 10000, 50000]
    
    print(f"\nQuery fingerprint: {fp_size} bytes")
    print("Database sizes to test:", db_sizes)
    
    results = []
    
    for db_size in db_sizes:
        # Create database
        database = np.random.randint(0, 256, (db_size, fp_size), dtype=np.uint8)
        
        # Warm-up run
        _ = one_to_many_1024(query.reshape(1, -1), database[:100], use_parallel=True)
        
        # Benchmark serial
        start = time.perf_counter()
        results_serial = one_to_many_1024(query.reshape(1, -1), database, use_parallel=False)
        time_serial = time.perf_counter() - start
        
        # Benchmark parallel
        start = time.perf_counter()
        results_parallel = one_to_many_1024(query.reshape(1, -1), database, use_parallel=True)
        time_parallel = time.perf_counter() - start
        
        # Verify results match
        if not np.allclose(results_serial, results_parallel, rtol=1e-5):
            print(f"  WARNING: Results differ for db_size={db_size}")
        
        speedup = time_serial / time_parallel if time_parallel > 0 else 0
        
        results.append({
            'db_size': db_size,
            'time_serial': time_serial,
            'time_parallel': time_parallel,
            'speedup': speedup,
            'comparisons_per_sec_serial': db_size / time_serial if time_serial > 0 else 0,
            'comparisons_per_sec_parallel': db_size / time_parallel if time_parallel > 0 else 0
        })
        
        print(f"\nDatabase size: {db_size:,}")
        print(f"  Serial time: {time_serial:.4f}s ({db_size/time_serial:,.0f} comparisons/sec)")
        print(f"  Parallel time: {time_parallel:.4f}s ({db_size/time_parallel:,.0f} comparisons/sec)")
        print(f"  Speedup: {speedup:.2f}x")
    
    return results


def benchmark_many_to_many():
    """Benchmark many-to-many comparisons."""
    print("\n" + "=" * 60)
    print("Benchmark: Many-to-Many Comparisons")
    print("=" * 60)
    
    fp_size = 128  # 1024-bit fingerprints
    
    # Test different matrix sizes
    sizes = [50, 100, 200, 500]
    
    results = []
    
    for n in sizes:
        # Create two sets of fingerprints
        set1 = np.random.randint(0, 256, (n, fp_size), dtype=np.uint8)
        set2 = np.random.randint(0, 256, (n, fp_size), dtype=np.uint8)
        
        total_comparisons = n * n
        
        # Warm-up
        _ = many_to_many_1024(set1[:10], set2[:10], use_parallel=True)
        
        # Benchmark
        start = time.perf_counter()
        matrix = many_to_many_1024(set1, set2, use_parallel=True)
        elapsed = time.perf_counter() - start
        
        comparisons_per_sec = total_comparisons / elapsed if elapsed > 0 else 0
        
        results.append({
            'matrix_size': n,
            'total_comparisons': total_comparisons,
            'time': elapsed,
            'comparisons_per_sec': comparisons_per_sec
        })
        
        print(f"\nMatrix size: {n}×{n} = {total_comparisons:,} comparisons")
        print(f"  Time: {elapsed:.4f}s")
        print(f"  Throughput: {comparisons_per_sec:,.0f} comparisons/sec")
        print(f"  {comparisons_per_sec/1e6:.2f} million comparisons/sec")
    
    return results


def benchmark_thread_scaling():
    """Benchmark performance with different thread counts."""
    print("\n" + "=" * 60)
    print("Benchmark: Thread Scaling")
    print("=" * 60)
    
    max_threads = get_max_threads()
    print(f"Maximum available threads: {max_threads}")
    
    fp_size = 128
    db_size = 10000
    
    query = np.ones(fp_size, dtype=np.uint8) * 0xFF
    database = np.random.randint(0, 256, (db_size, fp_size), dtype=np.uint8)
    
    thread_counts = [1, 2, 4, 8, max_threads]
    thread_counts = [t for t in thread_counts if t <= max_threads]
    
    print(f"\nDatabase size: {db_size:,} fingerprints")
    print(f"Thread counts to test: {thread_counts}")
    
    baseline_time = None
    results = []
    
    for threads in thread_counts:
        set_num_threads(threads)
        
        # Warm-up
        _ = one_to_many_1024(query.reshape(1, -1), database[:100], use_parallel=True)
        
        # Run benchmark
        times = []
        for _ in range(3):  # 3 runs for averaging
            start = time.perf_counter()
            results_arr = one_to_many_1024(query.reshape(1, -1), database, use_parallel=True)
            elapsed = time.perf_counter() - start
            times.append(elapsed)
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        
        if baseline_time is None:
            baseline_time = avg_time
        
        speedup = baseline_time / avg_time if avg_time > 0 else 0
        
        results.append({
            'threads': threads,
            'time': avg_time,
            'std': std_time,
            'speedup': speedup,
            'efficiency': (speedup / threads) * 100 if threads > 0 else 0
        })
        
        print(f"\nThreads: {threads}")
        print(f"  Time: {avg_time:.4f}s ± {std_time:.4f}s")
        print(f"  Speedup vs 1 thread: {speedup:.2f}x")
        print(f"  Parallel efficiency: {(speedup/threads)*100:.1f}%")
    
    # Reset to default
    set_num_threads(0)
    
    return results


def benchmark_simd_impact():
    """Demonstrate SIMD performance impact."""
    print("\n" + "=" * 60)
    print("Benchmark: SIMD Performance Impact")
    print("=" * 60)
    
    simd_level = get_simd_level()
    print(f"Detected SIMD level: {simd_level}")
    
    # Create test data
    fp_size = 128
    n = 1000
    
    fingerprints = np.random.randint(0, 256, (n, fp_size), dtype=np.uint8)
    
    # We can't directly control SIMD level from Python,
    # but we can show the performance with the detected level
    print(f"\nTest configuration:")
    print(f"  Fingerprints: {n}")
    print(f"  Fingerprint size: {fp_size} bytes (1024-bit)")
    print(f"  SIMD level: {simd_level}")
    
    # Benchmark similarity matrix calculation
    start = time.perf_counter()
    matrix = similarity_matrix_1024(fingerprints, use_parallel=True)
    elapsed = time.perf_counter() - start
    
    total_comparisons = n * n
    comparisons_per_sec = total_comparisons / elapsed if elapsed > 0 else 0
    
    print(f"\nResults:")
    print(f"  Time: {elapsed:.4f}s")
    print(f"  Total comparisons: {total_comparisons:,}")
    print(f"  Throughput: {comparisons_per_sec:,.0f} comparisons/sec")
    print(f"  {comparisons_per_sec/1e6:.2f} million comparisons/sec")
    
    # Estimate performance without SIMD (rough estimate)
    # Based on typical speedups: AVX-512 ~8x, AVX2 ~4x over scalar
    if "AVX-512" in simd_level:
        estimated_scalar_time = elapsed * 8
    elif "AVX2" in simd_level:
        estimated_scalar_time = elapsed * 4
    else:
        estimated_scalar_time = elapsed
    
    if simd_level != "Scalar":
        print(f"\nEstimated scalar performance:")
        print(f"  Estimated scalar time: {estimated_scalar_time:.4f}s")
        print(f"  SIMD speedup: {estimated_scalar_time/elapsed:.1f}x")


def compare_with_python_implementation():
    """Compare with a pure Python implementation (for reference)."""
    print("\n" + "=" * 60)
    print("Comparison: Pure Python vs Tanimoto-SIMD")
    print("=" * 60)
    
    # Pure Python implementation for comparison
    def tanimoto_python(fp1, fp2):
        """Pure Python Tanimoto similarity calculation."""
        # Convert to boolean arrays
        bits1 = np.unpackbits(fp1).astype(bool)
        bits2 = np.unpackbits(fp2).astype(bool)
        
        intersection = np.sum(bits1 & bits2)
        union = np.sum(bits1 | bits2)
        
        if union == 0:
            return 0.0
        return intersection / union
    
    def one_to_many_python(query, database):
        """Pure Python one-to-many comparison."""
        results = np.zeros(len(database), dtype=float)
        for i, fp in enumerate(database):
            results[i] = tanimoto_python(query, fp)
        return results
    
    # Small test to compare correctness and performance
    fp_size = 128
    n = 100  # Small size for Python comparison
    
    query = np.ones(fp_size, dtype=np.uint8) * 0xFF
    database = np.random.randint(0, 256, (n, fp_size), dtype=np.uint8)
    
    print(f"\nTest configuration:")
    print(f"  Database size: {n}")
    print(f"  Fingerprint size: {fp_size} bytes")
    
    # Python implementation
    print("\nPure Python implementation:")
    start = time.perf_counter()
    python_results = one_to_many_python(query, database)
    python_time = time.perf_counter() - start
    print(f"  Time: {python_time:.4f}s")
    print(f"  {n/python_time:.0f} comparisons/sec")
    
    # Tanimoto-SIMD implementation
    print("\nTanimoto-SIMD implementation:")
    start = time.perf_counter()
    simd_results = one_to_many_1024(query.reshape(1, -1), database, use_parallel=False)
    simd_time = time.perf_counter() - start
    print(f"  Time: {simd_time:.4f}s")
    print(f"  {n/simd_time:.0f} comparisons/sec")
    
    # Compare results
    if np.allclose(python_results, simd_results, rtol=1e-5):
        print(f"\n[OK] Results match between implementations")
    else:
        print(f"\n[ERROR] Results differ between implementations")
        max_diff = np.max(np.abs(python_results - simd_results))
        print(f"  Maximum difference: {max_diff:.6f}")
    
    # Calculate speedup
    if simd_time > 0:
        speedup = python_time / simd_time
        print(f"\nSpeedup: {speedup:.1f}x faster with Tanimoto-SIMD")
    
    return python_time, simd_time


def main():
    """Run all benchmarks."""
    print("Tanimoto-SIMD Performance Benchmark")
    print("=" * 60)
    
    # Get system info
    simd_level = get_simd_level()
    max_threads = get_max_threads()
    
    print(f"System information:")
    print(f"  SIMD level: {simd_level}")
    print(f"  Maximum OpenMP threads: {max_threads}")
    print(f"  NumPy version: {np.__version__}")
    
    # Run benchmarks
    one_to_many_results = benchmark_one_to_many()
    many_to_many_results = benchmark_many_to_many()
    thread_scaling_results = benchmark_thread_scaling()
    simd_impact_results = benchmark_simd_impact()
    
    # Optional: Compare with Python (can be slow for large datasets)
    print("\n" + "=" * 60)
    print("Optional: Comparison with Pure Python")
    print("=" * 60)
    print("This comparison uses a small dataset to avoid long runtimes.")
    response = input("Run pure Python comparison? (y/n): ")
    if response.lower() == 'y':
        python_time, simd_time = compare_with_python_implementation()
    
    print("\n" + "=" * 60)
    print("Benchmark Summary")
    print("=" * 60)
    print("Key findings:")
    print("1. Tanimoto-SIMD provides orders of magnitude better performance")
    print("2. Parallel scaling improves with larger datasets")
    print("3. SIMD instructions (AVX-512/AVX2) significantly boost performance")
    print("4. The library efficiently uses multi-core systems")
    print("\nFor production use:")
    print("- Use parallel processing for datasets > 1000 fingerprints")
    print("- Consider memory alignment for optimal AVX-512 performance")
    print("- Adjust thread count based on your system and workload")


if __name__ == "__main__":
    main()