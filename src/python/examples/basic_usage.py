"""
Basic usage example for Tanimoto-SIMD library.
Demonstrates the core functionality with simple examples.
"""
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

try:
    from tanimoto_simd import TanimotoCalculator, one_to_many, similarity_matrix
    from tanimoto_simd._native import (
        tanimoto_1024, tanimoto_2048,
        one_to_many_1024, one_to_many_2048,
        many_to_many_1024, many_to_many_2048,
        similarity_matrix_1024, similarity_matrix_2048,
        get_simd_level, get_max_threads, set_num_threads,
        get_fingerprint_size_1024, get_fingerprint_size_2048,
        check_alignment, performance_hint
    )
    print("[OK] Successfully imported Tanimoto-SIMD library")
except ImportError as e:
    print(f"[ERROR] Failed to import library: {e}")
    print("Make sure the library is built and installed.")
    sys.exit(1)


def print_header(title):
    """Print a formatted header."""
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)


def example_basic_comparisons():
    """Example 1: Basic fingerprint comparisons."""
    print_header("Example 1: Basic Fingerprint Comparisons")
    
    # Get library information
    simd_level = get_simd_level()
    max_threads = get_max_threads()
    print(f"Detected SIMD level: {simd_level}")
    print(f"Maximum OpenMP threads: {max_threads}")
    
    # Create some test fingerprints (1024-bit = 128 bytes)
    fp_size_1024 = get_fingerprint_size_1024()
    fp_size_2048 = get_fingerprint_size_2048()
    print(f"\nFingerprint sizes: 1024-bit = {fp_size_1024} bytes, 2048-bit = {fp_size_2048} bytes")
    
    # Create identical fingerprints (all ones)
    fp1_1024 = np.ones(fp_size_1024, dtype=np.uint8) * 0xFF
    fp2_1024 = np.ones(fp_size_1024, dtype=np.uint8) * 0xFF
    
    # Create completely different fingerprints
    fp3_1024 = np.zeros(fp_size_1024, dtype=np.uint8)
    
    # Calculate similarity
    print("\n--- 1024-bit fingerprints ---")
    sim_identical = tanimoto_1024(fp1_1024.reshape(1, -1), fp2_1024.reshape(1, -1))
    sim_different = tanimoto_1024(fp1_1024.reshape(1, -1), fp3_1024.reshape(1, -1))
    
    print(f"Identical fingerprints similarity: {sim_identical:.4f} (expected: 1.0)")
    print(f"Different fingerprints similarity: {sim_different:.4f} (expected: 0.0)")
    
    # Test with partial similarity
    fp4_1024 = np.zeros(fp_size_1024, dtype=np.uint8)
    fp4_1024[:fp_size_1024//2] = 0xFF  # First half all ones
    
    sim_partial = tanimoto_1024(fp1_1024.reshape(1, -1), fp4_1024.reshape(1, -1))
    expected = 0.5  # Half the bits are 1 in both
    print(f"Partial similarity (50% overlap): {sim_partial:.4f} (expected: {expected:.4f})")
    
    # Test 2048-bit fingerprints
    print("\n--- 2048-bit fingerprints ---")
    fp1_2048 = np.ones(fp_size_2048, dtype=np.uint8) * 0xFF
    fp2_2048 = np.zeros(fp_size_2048, dtype=np.uint8)
    
    sim_2048 = tanimoto_2048(fp1_2048.reshape(1, -1), fp2_2048.reshape(1, -1))
    print(f"2048-bit different fingerprints similarity: {sim_2048:.4f} (expected: 0.0)")


def example_one_to_many():
    """Example 2: One-to-many comparisons."""
    print_header("Example 2: One-to-Many Comparisons")
    
    fp_size = get_fingerprint_size_1024()
    
    # Create a query fingerprint
    query = np.ones(fp_size, dtype=np.uint8) * 0xFF
    
    # Create a database of fingerprints with varying similarity
    db_size = 10
    database = np.zeros((db_size, fp_size), dtype=np.uint8)
    
    # Make fingerprints progressively more similar
    for i in range(db_size):
        similarity_frac = i / (db_size - 1) if db_size > 1 else 1.0
        ones_bytes = int(fp_size * similarity_frac)
        database[i, :ones_bytes] = 0xFF
    
    print(f"Query shape: {query.shape}")
    print(f"Database shape: {database.shape}")
    
    # Calculate similarities (serial)
    print("\n--- Serial calculation ---")
    results_serial = one_to_many_1024(query.reshape(1, -1), database, use_parallel=False)
    print(f"Results shape: {results_serial.shape}")
    print("Similarities:", ", ".join(f"{x:.3f}" for x in results_serial))
    
    # Calculate similarities (parallel)
    print("\n--- Parallel calculation ---")
    results_parallel = one_to_many_1024(query.reshape(1, -1), database, use_parallel=True)
    print(f"Results shape: {results_parallel.shape}")
    
    # Verify results are the same
    if np.allclose(results_serial, results_parallel, rtol=1e-5):
        print("[OK] Serial and parallel results match")
    else:
        print("[ERROR] Serial and parallel results differ!")
    
    # Using the high-level API
    print("\n--- High-level API ---")
    calculator = TanimotoCalculator(fingerprint_bits=1024)
    results_highlevel = calculator.one_to_many(query, database)
    print(f"High-level results shape: {results_highlevel.shape}")
    
    # Using convenience function
    results_conv = one_to_many(query, database)
    print(f"Convenience function results shape: {results_conv.shape}")


def example_many_to_many():
    """Example 3: Many-to-many comparisons."""
    print_header("Example 3: Many-to-Many Comparisons")
    
    fp_size = get_fingerprint_size_1024()
    
    # Create two sets of fingerprints
    n1, n2 = 4, 5
    set1 = np.random.randint(0, 256, (n1, fp_size), dtype=np.uint8)
    set2 = np.random.randint(0, 256, (n2, fp_size), dtype=np.uint8)
    
    print(f"Set 1 shape: {set1.shape}")
    print(f"Set 2 shape: {set2.shape}")
    
    # Calculate similarity matrix
    similarity_matrix = many_to_many_1024(set1, set2, use_parallel=True)
    
    print(f"\nSimilarity matrix shape: {similarity_matrix.shape}")
    print("Matrix (rounded to 3 decimals):")
    for i in range(min(n1, 5)):  # Show first 5 rows
        row = similarity_matrix[i]
        print(f"  Row {i}: {', '.join(f'{x:.3f}' for x in row[:5])}" + 
              ("..." if n2 > 5 else ""))
    
    # Self-similarity matrix
    print("\n--- Self-similarity matrix ---")
    self_matrix = similarity_matrix_1024(set1, use_parallel=True)
    print(f"Self-similarity matrix shape: {self_matrix.shape}")
    
    # Check properties
    print("\nMatrix properties:")
    print(f"  Symmetric: {np.allclose(self_matrix, self_matrix.T, rtol=1e-5)}")
    print(f"  Diagonal is 1.0: {np.allclose(np.diag(self_matrix), 1.0, rtol=1e-5)}")
    
    # Using high-level API
    calculator = TanimotoCalculator(fingerprint_bits=1024)
    matrix_highlevel = calculator.many_to_many(set1, set2)
    print(f"\nHigh-level API matrix shape: {matrix_highlevel.shape}")


def example_performance_tuning():
    """Example 4: Performance tuning and optimization."""
    print_header("Example 4: Performance Tuning")
    
    # Get performance hints
    hint = performance_hint()
    print("Performance hints:")
    print(hint)
    
    # Thread management
    original_threads = get_max_threads()
    print(f"\nOriginal max threads: {original_threads}")
    
    # Try different thread counts
    for threads in [1, 2, min(4, original_threads)]:
        set_num_threads(threads)
        current_max = get_max_threads()
        print(f"  Set to {threads} threads, current max: {current_max}")
    
    # Reset to default
    set_num_threads(0)
    
    # Memory alignment check
    print("\n--- Memory alignment ---")
    fp_size = get_fingerprint_size_1024()
    test_array = np.ones((100, fp_size), dtype=np.uint8)
    
    is_aligned = check_alignment(test_array)
    print(f"Test array is 64-byte aligned: {is_aligned}")
    
    if not is_aligned:
        print("  Note: For optimal AVX-512 performance, use aligned memory.")
        print("  Consider using numpy arrays created with specific alignment.")


def example_error_handling():
    """Example 5: Error handling and edge cases."""
    print_header("Example 5: Error Handling")
    
    fp_size = get_fingerprint_size_1024()
    
    print("Testing error conditions:")
    
    # Test 1: Wrong array dimensions
    print("\n1. Testing wrong dimensions...")
    try:
        fp_3d = np.ones((1, 1, fp_size), dtype=np.uint8)
        tanimoto_1024(fp_3d, fp_3d)
        print("  [ERROR] Should have raised an error for 3D array")
    except Exception as e:
        print(f"  [OK] Correctly raised error: {type(e).__name__}: {str(e)[:80]}...")
    
    # Test 2: Wrong fingerprint size
    print("\n2. Testing wrong fingerprint size...")
    try:
        fp_wrong = np.ones((1, 100), dtype=np.uint8)  # Wrong size
        tanimoto_1024(fp_wrong, fp_wrong)
        print("  [ERROR] Should have raised an error for wrong size")
    except Exception as e:
        print(f"  [OK] Correctly raised error: {type(e).__name__}: {str(e)[:80]}...")
    
    # Test 3: Empty arrays
    print("\n3. Testing empty arrays...")
    try:
        empty_query = np.zeros((0, fp_size), dtype=np.uint8)
        database = np.ones((3, fp_size), dtype=np.uint8)
        results = one_to_many_1024(empty_query, database)
        print(f"  [OK] Empty query handled: results shape {results.shape}")
    except Exception as e:
        print(f"  [ERROR] Error with empty query: {e}")
    
    # Test 4: Invalid thread count
    print("\n4. Testing invalid thread count...")
    try:
        set_num_threads(-1)
        print("  [ERROR] Should have raised an error for negative thread count")
    except Exception as e:
        print(f"  [OK] Correctly raised error: {type(e).__name__}: {str(e)[:80]}...")


def main():
    """Run all examples."""
    print("Tanimoto-SIMD Library Examples")
    print("=" * 60)
    
    # Run examples
    example_basic_comparisons()
    example_one_to_many()
    example_many_to_many()
    example_performance_tuning()
    example_error_handling()
    
    print("\n" + "=" * 60)
    print("All examples completed successfully!")
    print("\nSummary:")
    print("- The library provides high-performance Tanimoto similarity calculations")
    print("- Supports both 1024-bit and 2048-bit molecular fingerprints")
    print("- Uses SIMD instructions (AVX-512/AVX2) for maximum performance")
    print("- Parallel processing with OpenMP for multi-core systems")
    print("- Pythonic API with NumPy integration for easy use")


if __name__ == "__main__":
    main()