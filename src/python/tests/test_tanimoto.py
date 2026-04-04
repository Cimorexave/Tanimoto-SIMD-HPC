"""
Unit tests for the Tanimoto-SIMD Python bindings.
Tests cover basic functionality, edge cases, and performance characteristics.
"""
import numpy as np
import pytest
import sys
import os

# Add parent directory to path to import the module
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
        check_alignment, performance_hint,
        FINGERPRINT_1024_BITS, FINGERPRINT_1024_BYTES,
        FINGERPRINT_2048_BITS, FINGERPRINT_2048_BYTES
    )
    MODULE_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import module: {e}")
    MODULE_AVAILABLE = False
    # Create dummy objects for testing structure
    class Dummy:
        pass
    TanimotoCalculator = Dummy
    one_to_many = lambda *args, **kwargs: None
    similarity_matrix = lambda *args, **kwargs: None


# Skip all tests if module not available
pytestmark = pytest.mark.skipif(not MODULE_AVAILABLE, reason="Native module not available")


class TestConstants:
    """Test module constants and metadata."""
    
    def test_constants(self):
        """Test that constants are correctly defined."""
        assert FINGERPRINT_1024_BITS == 1024
        assert FINGERPRINT_1024_BYTES == 1024 // 8  # 128 bytes
        assert FINGERPRINT_2048_BITS == 2048
        assert FINGERPRINT_2048_BYTES == 2048 // 8  # 256 bytes
        
        # Verify the byte constants match the actual values
        assert get_fingerprint_size_1024() == FINGERPRINT_1024_BYTES
        assert get_fingerprint_size_2048() == FINGERPRINT_2048_BYTES
    
    def test_simd_detection(self):
        """Test SIMD level detection."""
        simd_level = get_simd_level()
        assert simd_level in ["AVX-512", "AVX2", "Scalar"]
        print(f"Detected SIMD level: {simd_level}")
    
    def test_thread_management(self):
        """Test thread management functions."""
        max_threads = get_max_threads()
        assert max_threads > 0
        
        # Test setting threads (should not raise)
        set_num_threads(2)
        set_num_threads(0)  # Reset to default


class TestBasicFunctionality:
    """Test basic Tanimoto similarity calculations."""
    
    def test_single_comparison_1024(self):
        """Test single fingerprint comparison (1024-bit)."""
        # Create two identical fingerprints (all ones)
        fp1 = np.ones((1, FINGERPRINT_1024_BYTES), dtype=np.uint8) * 0xFF
        fp2 = np.ones((1, FINGERPRINT_1024_BYTES), dtype=np.uint8) * 0xFF
        
        # Identical fingerprints should have similarity 1.0
        similarity = tanimoto_1024(fp1, fp2)
        assert np.isclose(similarity, 1.0)
        
        # Create completely different fingerprints
        fp3 = np.zeros((1, FINGERPRINT_1024_BYTES), dtype=np.uint8)
        similarity = tanimoto_1024(fp1, fp3)
        assert np.isclose(similarity, 0.0)
    
    def test_single_comparison_2048(self):
        """Test single fingerprint comparison (2048-bit)."""
        # Create two identical fingerprints (all ones)
        fp1 = np.ones((1, FINGERPRINT_2048_BYTES), dtype=np.uint8) * 0xFF
        fp2 = np.ones((1, FINGERPRINT_2048_BYTES), dtype=np.uint8) * 0xFF
        
        # Identical fingerprints should have similarity 1.0
        similarity = tanimoto_2048(fp1, fp2)
        assert np.isclose(similarity, 1.0)
        
        # Create completely different fingerprints
        fp3 = np.zeros((1, FINGERPRINT_2048_BYTES), dtype=np.uint8)
        similarity = tanimoto_2048(fp1, fp3)
        assert np.isclose(similarity, 0.0)
    
    def test_partial_similarity(self):
        """Test fingerprints with partial similarity."""
        # Create fingerprints with 50% similarity
        bytes_1024 = FINGERPRINT_1024_BYTES
        half_bytes = bytes_1024 // 2
        
        fp1 = np.zeros((1, bytes_1024), dtype=np.uint8)
        fp2 = np.zeros((1, bytes_1024), dtype=np.uint8)
        
        # First half all ones, second half all zeros
        fp1[0, :half_bytes] = 0xFF
        fp2[0, :half_bytes] = 0xFF
        
        # Should have 50% similarity (half the bits are 1 in both)
        similarity = tanimoto_1024(fp1, fp2)
        # For 1024 bits with half ones: intersection = 512, union = 512 + 512 = 1024
        expected = 512 / 1024  # 0.5
        assert np.isclose(similarity, expected, rtol=1e-5)


class TestOneToMany:
    """Test one-to-many comparisons."""
    
    def test_one_to_many_1024(self):
        """Test one query against multiple database fingerprints (1024-bit)."""
        query = np.ones((1, FINGERPRINT_1024_BYTES), dtype=np.uint8) * 0xFF
        
        # Create database with 5 fingerprints
        db_size = 5
        database = np.zeros((db_size, FINGERPRINT_1024_BYTES), dtype=np.uint8)
        
        # Make each fingerprint progressively more similar
        for i in range(db_size):
            similarity_frac = i / (db_size - 1) if db_size > 1 else 1.0
            ones_bytes = int(FINGERPRINT_1024_BYTES * similarity_frac)
            database[i, :ones_bytes] = 0xFF
        
        # Test with and without parallel processing
        results_serial = one_to_many_1024(query, database, use_parallel=False)
        results_parallel = one_to_many_1024(query, database, use_parallel=True)
        
        assert len(results_serial) == db_size
        assert len(results_parallel) == db_size
        
        # Results should be the same (within floating point tolerance)
        assert np.allclose(results_serial, results_parallel, rtol=1e-5)
        
        # Verify ordering (should be decreasing similarity)
        for i in range(db_size - 1):
            assert results_serial[i] >= results_serial[i + 1]
    
    def test_one_to_many_2048(self):
        """Test one query against multiple database fingerprints (2048-bit)."""
        query = np.ones((1, FINGERPRINT_2048_BYTES), dtype=np.uint8) * 0xFF
        
        # Create database with 3 fingerprints
        db_size = 3
        database = np.zeros((db_size, FINGERPRINT_2048_BYTES), dtype=np.uint8)
        
        # Make fingerprints with different similarity levels
        database[0] = 0xFF  # All ones (identical)
        database[1, :FINGERPRINT_2048_BYTES//2] = 0xFF  # Half ones
        database[2] = 0x00  # All zeros
        
        results = one_to_many_2048(query, database, use_parallel=False)
        
        assert len(results) == db_size
        assert np.isclose(results[0], 1.0)  # Identical
        assert np.isclose(results[2], 0.0)  # Completely different


class TestManyToMany:
    """Test many-to-many comparisons."""
    
    def test_many_to_many_1024_small(self):
        """Test small many-to-many comparison (1024-bit)."""
        n1, n2 = 3, 4
        fps1 = np.random.randint(0, 256, (n1, FINGERPRINT_1024_BYTES), dtype=np.uint8)
        fps2 = np.random.randint(0, 256, (n2, FINGERPRINT_1024_BYTES), dtype=np.uint8)
        
        # Test both serial and parallel
        matrix_serial = many_to_many_1024(fps1, fps2, use_parallel=False)
        matrix_parallel = many_to_many_1024(fps1, fps2, use_parallel=True)
        
        assert matrix_serial.shape == (n1, n2)
        assert matrix_parallel.shape == (n1, n2)
        assert np.allclose(matrix_serial, matrix_parallel, rtol=1e-5)
        
        # Verify symmetry for self-comparison
        self_matrix = many_to_many_1024(fps1, fps1, use_parallel=False)
        assert self_matrix.shape == (n1, n1)
        # Diagonal should be 1.0 (identical fingerprints)
        for i in range(n1):
            assert np.isclose(self_matrix[i, i], 1.0)
    
    def test_similarity_matrix_1024(self):
        """Test self-similarity matrix (1024-bit)."""
        n = 5
        fingerprints = np.random.randint(0, 256, (n, FINGERPRINT_1024_BYTES), dtype=np.uint8)
        
        matrix = similarity_matrix_1024(fingerprints, use_parallel=False)
        
        assert matrix.shape == (n, n)
        # Should be symmetric
        assert np.allclose(matrix, matrix.T, rtol=1e-5)
        # Diagonal should be 1.0
        for i in range(n):
            assert np.isclose(matrix[i, i], 1.0)


class TestPythonicAPI:
    """Test the high-level Pythonic API."""
    
    def test_tanimoto_calculator_1024(self):
        """Test TanimotoCalculator for 1024-bit fingerprints."""
        calculator = TanimotoCalculator(fingerprint_bits=1024)
        
        # Create test data
        query = np.ones((1, FINGERPRINT_1024_BYTES), dtype=np.uint8) * 0xFF
        database = np.zeros((3, FINGERPRINT_1024_BYTES), dtype=np.uint8)
        database[0] = 0xFF  # Identical
        database[1, :FINGERPRINT_1024_BYTES//2] = 0xFF  # Half similar
        database[2] = 0x00  # Completely different
        
        # Test single comparison
        sim = calculator.tanimoto(query[0], database[0])
        assert np.isclose(sim, 1.0)
        
        # Test one-to-many
        results = calculator.one_to_many(query[0], database)
        assert len(results) == 3
        assert np.isclose(results[0], 1.0)
        assert np.isclose(results[2], 0.0)
        
        # Test many-to-many
        matrix = calculator.many_to_many(database[:2], database[1:])
        assert matrix.shape == (2, 2)
    
    def test_tanimoto_calculator_2048(self):
        """Test TanimotoCalculator for 2048-bit fingerprints."""
        calculator = TanimotoCalculator(fingerprint_bits=2048)
        
        # Verify it uses 2048-bit
        assert calculator.fingerprint_bits == 2048
        assert calculator.fingerprint_bytes == FINGERPRINT_2048_BYTES
        
        # Create test data
        fp1 = np.ones(FINGERPRINT_2048_BYTES, dtype=np.uint8) * 0xFF
        fp2 = np.zeros(FINGERPRINT_2048_BYTES, dtype=np.uint8)
        
        sim = calculator.tanimoto(fp1, fp2)
        assert np.isclose(sim, 0.0)
    
    def test_auto_detection(self):
        """Test automatic fingerprint size detection."""
        # 1024-bit data
        fp_1024 = np.ones(FINGERPRINT_1024_BYTES, dtype=np.uint8)
        calculator1 = TanimotoCalculator(fingerprint_data=fp_1024)
        assert calculator1.fingerprint_bits == 1024
        
        # 2048-bit data
        fp_2048 = np.ones(FINGERPRINT_2048_BYTES, dtype=np.uint8)
        calculator2 = TanimotoCalculator(fingerprint_data=fp_2048)
        assert calculator2.fingerprint_bits == 2048
        
        # Invalid size should raise error
        invalid_fp = np.ones(100, dtype=np.uint8)
        with pytest.raises(ValueError):
            TanimotoCalculator(fingerprint_data=invalid_fp)
    
    def test_convenience_functions(self):
        """Test convenience functions one_to_many and similarity_matrix."""
        # 1024-bit test
        query = np.ones(FINGERPRINT_1024_BYTES, dtype=np.uint8) * 0xFF
        database = np.zeros((3, FINGERPRINT_1024_BYTES), dtype=np.uint8)
        database[0] = 0xFF
        
        results = one_to_many(query, database)
        assert len(results) == 3
        assert np.isclose(results[0], 1.0)
        
        # Similarity matrix
        matrix = similarity_matrix(database)
        assert matrix.shape == (3, 3)
        assert np.isclose(matrix[0, 0], 1.0)


class TestErrorHandling:
    """Test error conditions and edge cases."""
    
    def test_invalid_input_shapes(self):
        """Test that invalid input shapes raise appropriate errors."""
        # Wrong dimensions
        fp_3d = np.ones((1, 1, FINGERPRINT_1024_BYTES), dtype=np.uint8)
        with pytest.raises(Exception):
            tanimoto_1024(fp_3d, fp_3d)
        
        # Wrong byte count
        fp_wrong_size = np.ones((1, 100), dtype=np.uint8)
        with pytest.raises(Exception):
            tanimoto_1024(fp_wrong_size, fp_wrong_size)
        
        # Mismatched sizes
        fp1 = np.ones((1, FINGERPRINT_1024_BYTES), dtype=np.uint8)
        fp2 = np.ones((1, FINGERPRINT_2048_BYTES), dtype=np.uint8)
        with pytest.raises(Exception):
            tanimoto_1024(fp1, fp2)
    
    def test_empty_input(self):
        """Test handling of empty arrays."""
        # Empty query for one-to-many
        empty_query = np.zeros((0, FINGERPRINT_1024_BYTES), dtype=np.uint8)
        database = np.ones((3, FINGERPRINT_1024_BYTES), dtype=np.uint8)
        
        with pytest.raises(Exception):
            one_to_many_1024(empty_query, database)
        
        # Empty database
        query = np.ones((1, FINGERPRINT_1024_BYTES), dtype=np.uint8)
        empty_db = np.zeros((0, FINGERPRINT_1024_BYTES), dtype=np.uint8)
        
        results = one_to_many_1024(query, empty_db)
        assert len(results) == 0
    
    def test_alignment_check(self):
        """Test memory alignment checking."""
        # Create an array and check its alignment
        arr = np.ones((10, FINGERPRINT_1024_BYTES), dtype=np.uint8)
        is_aligned = check_alignment(arr)
        
        # Note: NumPy arrays may or may not be aligned to 64-byte boundaries
        # The function should not crash regardless
        assert isinstance(is_aligned, bool)


class TestPerformance:
    """Performance-related tests."""
    
    def test_performance_hint(self):
        """Test that performance_hint returns a string."""
        hint = performance_hint()
        assert isinstance(hint, str)
        assert len(hint) > 0
        print(f"\nPerformance hint:\n{hint}")
    
    def test_thread_scaling(self):
        """Test that setting thread count works."""
        original_threads = get_max_threads()
        
        # Try different thread counts
        for threads in [1, 2, min(4, original_threads)]:
            set_num_threads(threads)
            
            # Create a small test
            query = np.ones((1, FINGERPRINT_1024_BYTES), dtype=np.uint8) * 0xFF
            database = np.ones((100, FINGERPRINT_1024_BYTES), dtype=np.uint8) * 0xFF
            
            # Should complete without error
            results = one_to_many_1024(query, database, use_parallel=True)
            assert len(results) == 100
            assert np.allclose(results, 1.0)  # All identical fingerprints
        
        # Reset to default
        set_num_threads(0)


if __name__ == "__main__":
    # Run tests if executed directly
    import pytest
    pytest.main([__file__, "-v"])