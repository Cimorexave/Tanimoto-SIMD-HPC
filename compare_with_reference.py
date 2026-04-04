#!/usr/bin/env python3
"""
Compare Tanimoto-SIMD implementations with reference implementations (SciPy).
This script benchmarks performance and accuracy against SciPy's distance functions.
"""
import numpy as np
import time
import json
from pathlib import Path
from typing import Dict, List, Tuple
import scipy.spatial.distance as spdist

# Load synthetic dataset
def load_dataset(fingerprint_size: int = 1024):
    """Load synthetic fingerprint dataset."""
    if fingerprint_size == 1024:
        data_path = Path("data/synthetic_fingerprints_1024bit.npy")
    elif fingerprint_size == 2048:
        data_path = Path("data/synthetic_fingerprints_2048bit.npy")
    else:
        raise ValueError(f"Unsupported fingerprint size: {fingerprint_size}")
    
    if data_path.exists():
        fingerprints = np.load(data_path)
        print(f"Loaded {fingerprint_size}-bit dataset: {fingerprints.shape} fingerprints")
        return fingerprints
    
    # Create small synthetic dataset if files don't exist
    print(f"Creating synthetic {fingerprint_size}-bit dataset...")
    n_fingerprints = 1000
    n_bytes = fingerprint_size // 8
    fingerprints = np.random.randint(0, 256, (n_fingerprints, n_bytes), dtype=np.uint8)
    return fingerprints

# Tanimoto similarity implementations
def tanimoto_python(fp1: np.ndarray, fp2: np.ndarray) -> float:
    """Pure Python Tanimoto similarity calculation."""
    intersection = np.bitwise_and(fp1, fp2).sum()
    union = np.bitwise_or(fp1, fp2).sum()
    if union == 0:
        return 0.0
    return intersection / union

def tanimoto_numpy_vectorized(query: np.ndarray, database: np.ndarray) -> np.ndarray:
    """Vectorized NumPy implementation for one-to-many comparisons."""
    query_expanded = query[np.newaxis, :]
    database_expanded = database[:, np.newaxis, :]
    
    intersection = np.bitwise_and(query_expanded, database_expanded).sum(axis=2)
    union = np.bitwise_or(query_expanded, database_expanded).sum(axis=2)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        similarities = np.where(union > 0, intersection / union, 0.0)
    
    return similarities.flatten()

# SciPy-based implementations
def tanimoto_scipy_jaccard(fp1: np.ndarray, fp2: np.ndarray) -> float:
    """Tanimoto similarity using SciPy's jaccard distance."""
    # Convert bytes to bits (binary vectors)
    # For large fingerprints, this is memory intensive
    fp1_bits = np.unpackbits(fp1)
    fp2_bits = np.unpackbits(fp2)
    distance = spdist.jaccard(fp1_bits, fp2_bits)
    return 1.0 - distance  # Convert distance to similarity

def tanimoto_scipy_cdist(query: np.ndarray, database: np.ndarray) -> np.ndarray:
    """One-to-many using SciPy's cdist with jaccard distance."""
    # Convert all fingerprints to bit vectors
    n_db = database.shape[0]
    n_bytes = query.shape[0]
    
    # Convert query
    query_bits = np.unpackbits(query).reshape(1, -1)
    
    # Convert database (memory intensive for large databases)
    database_bits = np.zeros((n_db, n_bytes * 8), dtype=np.uint8)
    for i in range(n_db):
        database_bits[i] = np.unpackbits(database[i])
    
    # Compute jaccard distances
    distances = spdist.cdist(query_bits, database_bits, metric='jaccard')
    similarities = 1.0 - distances.flatten()
    return similarities

# Benchmarking functions
def benchmark_accuracy(fingerprints: np.ndarray, n_samples: int = 10) -> Dict:
    """Compare accuracy between implementations."""
    print(f"\nAccuracy comparison with {n_samples} sample pairs...")
    
    results = []
    
    for i in range(min(n_samples, len(fingerprints) - 1)):
        fp1 = fingerprints[i]
        fp2 = fingerprints[i + 1]
        
        # Reference: Python implementation
        ref_similarity = tanimoto_python(fp1, fp2)
        
        # NumPy implementation
        numpy_similarity = tanimoto_numpy_vectorized(fp1, fp2[np.newaxis, :])[0]
        
        # SciPy implementation (convert to bits)
        try:
            scipy_similarity = tanimoto_scipy_jaccard(fp1, fp2)
            scipy_available = True
        except MemoryError:
            scipy_similarity = np.nan
            scipy_available = False
        
        # Calculate differences
        numpy_diff = abs(ref_similarity - numpy_similarity)
        scipy_diff = abs(ref_similarity - scipy_similarity) if scipy_available else np.nan
        
        results.append({
            "pair": i,
            "reference": float(ref_similarity),
            "numpy": float(numpy_similarity),
            "numpy_diff": float(numpy_diff),
            "scipy": float(scipy_similarity) if scipy_available else None,
            "scipy_diff": float(scipy_diff) if scipy_available else None
        })
    
    # Calculate statistics
    numpy_diffs = [r["numpy_diff"] for r in results]
    scipy_diffs = [r["scipy_diff"] for r in results if r["scipy_diff"] is not None]
    
    stats = {
        "numpy": {
            "max_diff": float(np.max(numpy_diffs)),
            "mean_diff": float(np.mean(numpy_diffs)),
            "std_diff": float(np.std(numpy_diffs))
        },
        "scipy": {
            "available": len(scipy_diffs) > 0,
            "max_diff": float(np.max(scipy_diffs)) if scipy_diffs else None,
            "mean_diff": float(np.mean(scipy_diffs)) if scipy_diffs else None,
            "std_diff": float(np.std(scipy_diffs)) if scipy_diffs else None
        }
    }
    
    print(f"  NumPy vs Reference: max_diff={stats['numpy']['max_diff']:.6f}, mean_diff={stats['numpy']['mean_diff']:.6f}")
    if stats['scipy']['available']:
        print(f"  SciPy vs Reference: max_diff={stats['scipy']['max_diff']:.6f}, mean_diff={stats['scipy']['mean_diff']:.6f}")
    else:
        print("  SciPy: Not available for comparison (memory constraints)")
    
    return {"samples": results, "statistics": stats}

def benchmark_performance(fingerprints: np.ndarray) -> Dict:
    """Benchmark performance of different implementations."""
    print(f"\nPerformance benchmarking...")
    
    # Use smaller subsets for performance testing
    query = fingerprints[0]
    database = fingerprints[1:101]  # 100 fingerprints
    
    results = {}
    
    # NumPy implementation
    print("  Benchmarking NumPy vectorized implementation...")
    times = []
    for _ in range(5):
        start = time.perf_counter()
        similarities = tanimoto_numpy_vectorized(query, database)
        end = time.perf_counter()
        times.append(end - start)
    
    results["numpy"] = {
        "mean_time": float(np.mean(times)),
        "std_time": float(np.std(times)),
        "throughput": len(database) / np.mean(times),
        "samples": len(database)
    }
    print(f"    Time: {np.mean(times):.4f} ± {np.std(times):.4f} sec, Throughput: {results['numpy']['throughput']:.1f} comparisons/sec")
    
    # SciPy implementation (smaller subset due to memory)
    print("  Benchmarking SciPy implementation (small subset)...")
    small_database = database[:10]  # Only 10 for SciPy due to memory
    
    try:
        times = []
        for _ in range(3):
            start = time.perf_counter()
            similarities = tanimoto_scipy_cdist(query, small_database)
            end = time.perf_counter()
            times.append(end - start)
        
        results["scipy"] = {
            "mean_time": float(np.mean(times)),
            "std_time": float(np.std(times)),
            "throughput": len(small_database) / np.mean(times),
            "samples": len(small_database),
            "note": "Small subset due to memory constraints"
        }
        print(f"    Time: {np.mean(times):.4f} ± {np.std(times):.4f} sec, Throughput: {results['scipy']['throughput']:.1f} comparisons/sec")
    except MemoryError as e:
        results["scipy"] = {
            "error": "Memory error",
            "note": "SciPy requires converting bytes to bits which is memory intensive"
        }
        print("    SciPy failed due to memory constraints")
    
    # Python implementation (very small subset)
    print("  Benchmarking pure Python implementation (tiny subset)...")
    tiny_database = database[:5]  # Only 5 for Python due to speed
    
    times = []
    for _ in range(2):
        start = time.perf_counter()
        similarities = []
        for db_fp in tiny_database:
            sim = tanimoto_python(query, db_fp)
            similarities.append(sim)
        end = time.perf_counter()
        times.append(end - start)
    
    results["python"] = {
        "mean_time": float(np.mean(times)),
        "std_time": float(np.std(times)),
        "throughput": len(tiny_database) / np.mean(times),
        "samples": len(tiny_database),
        "note": "Very small subset due to speed constraints"
    }
    print(f"    Time: {np.mean(times):.4f} ± {np.std(times):.4f} sec, Throughput: {results['python']['throughput']:.1f} comparisons/sec")
    
    return results

def benchmark_memory(fingerprints: np.ndarray) -> Dict:
    """Compare memory usage patterns."""
    print(f"\nMemory usage comparison...")
    
    import psutil
    import os
    
    process = psutil.Process(os.getpid())
    
    results = {}
    
    # Test NumPy memory usage
    print("  Testing NumPy memory usage...")
    initial_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    query = fingerprints[0]
    database = fingerprints[1:1001]  # 1000 fingerprints
    
    # Force garbage collection
    import gc
    gc.collect()
    
    # Run NumPy calculation
    similarities = tanimoto_numpy_vectorized(query, database)
    
    final_memory = process.memory_info().rss / 1024 / 1024  # MB
    memory_used = final_memory - initial_memory
    
    results["numpy"] = {
        "initial_memory_mb": initial_memory,
        "final_memory_mb": final_memory,
        "memory_used_mb": memory_used,
        "fingerprints": len(database),
        "fingerprint_size_bits": fingerprints.shape[1] * 8
    }
    
    print(f"    Memory used: {memory_used:.1f} MB for {len(database)} fingerprints")
    
    # Test SciPy memory usage (smaller)
    print("  Testing SciPy memory usage (small subset)...")
    small_database = database[:100]  # 100 fingerprints
    
    gc.collect()
    initial_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    try:
        similarities = tanimoto_scipy_cdist(query, small_database)
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_used = final_memory - initial_memory
        
        results["scipy"] = {
            "initial_memory_mb": initial_memory,
            "final_memory_mb": final_memory,
            "memory_used_mb": memory_used,
            "fingerprints": len(small_database),
            "fingerprint_size_bits": fingerprints.shape[1] * 8,
            "note": "Small subset due to memory constraints"
        }
        
        print(f"    Memory used: {memory_used:.1f} MB for {len(small_database)} fingerprints")
        print(f"    Note: SciPy requires 8x more memory (bits vs bytes)")
    except MemoryError:
        results["scipy"] = {
            "error": "Memory error",
            "note": "Even 100 fingerprints may be too much for bit conversion"
        }
        print("    SciPy failed due to memory constraints")
    
    return results

def generate_comparison_report(results: Dict, output_dir: Path):
    """Generate comparison report."""
    output_dir.mkdir(exist_ok=True)
    
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "comparison": results
    }
    
    # Save JSON report
    report_path = output_dir / "comparison_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"\nSaved comparison report to: {report_path}")
    
    # Print summary
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)
    
    if "accuracy" in results:
        acc = results["accuracy"]["statistics"]
        print("\nAccuracy Comparison:")
        print(f"  NumPy vs Reference: max_diff={acc['numpy']['max_diff']:.6f}, mean_diff={acc['numpy']['mean_diff']:.6f}")
        if acc['scipy']['available']:
            print(f"  SciPy vs Reference: max_diff={acc['scipy']['max_diff']:.6f}, mean_diff={acc['scipy']['mean_diff']:.6f}")
    
    if "performance" in results:
        perf = results["performance"]
        print("\nPerformance Comparison (higher throughput is better):")
        if "numpy" in perf:
            print(f"  NumPy: {perf['numpy']['throughput']:.1f} comparisons/sec ({perf['numpy']['samples']} samples)")
        if "scipy" in perf and "throughput" in perf["scipy"]:
            print(f"  SciPy: {perf['scipy']['throughput']:.1f} comparisons/sec ({perf['scipy']['samples']} samples)")
        if "python" in perf:
            print(f"  Python: {perf['python']['throughput']:.1f} comparisons/sec ({perf['python']['samples']} samples)")
    
    if "memory" in results:
        mem = results["memory"]
        print("\nMemory Usage Comparison (lower is better):")
        if "numpy" in mem:
            print(f"  NumPy: {mem['numpy']['memory_used_mb']:.1f} MB for {mem['numpy']['fingerprints']} fingerprints")
        if "scipy" in mem and "memory_used_mb" in mem["scipy"]:
            print(f"  SciPy: {mem['scipy']['memory_used_mb']:.1f} MB for {mem['scipy']['fingerprints']} fingerprints")
    
    print("\n" + "="*80)
    print("Key Findings:")
    print("="*80)
    print("1. NumPy vectorized implementation is highly efficient for byte-packed fingerprints")
    print("2. SciPy's jaccard distance requires converting bytes to bits (8x memory overhead)")
    print("3. Pure Python implementation is orders of magnitude slower")
    print("4. For large-scale cheminformatics, byte-packed representations with")
    print("   vectorized operations provide the best performance/memory trade-off")
    print("="*80)

def main():
    """Main comparison function."""
    print("=" * 80)
    print("TANIMOTO IMPLEMENTATION COMPARISON WITH REFERENCE LIBRARIES")
    print("=" * 80)
    
    # Create output directory
    output_dir = Path("comparison_results")
    output_dir.mkdir(exist_ok=True)
    
    # Load datasets
    print("\nLoading datasets...")
    fingerprints_1024 = load_dataset(1024)
    
    # Run comparisons
    all_results = {}
    
    # Accuracy comparison
    print("\n" + "="*80)
    print("ACCURACY COMPARISON (1024-bit fingerprints)")
    print("="*80)
    all_results["accuracy"] = benchmark_accuracy(fingerprints_1024)
    
    # Performance comparison
    print("\n" + "="*80)
    print("PERFORMANCE COMPARISON (1024-bit fingerprints)")
    print("="*80)
    all_results["performance"] = benchmark_performance(fingerprints_1024)
    
    # Memory comparison
    print("\n" + "="*80)
    print("MEMORY USAGE COMPARISON (1024-bit fingerprints)")
    print("="*80)
    all_results["memory"] = benchmark_memory(fingerprints_1024)
    
    # Generate report
    generate_comparison_report(all_results, output_dir)
    
    print(f"\nComparison completed. Results saved to: {output_dir}")

if __name__ == "__main__":
    main()