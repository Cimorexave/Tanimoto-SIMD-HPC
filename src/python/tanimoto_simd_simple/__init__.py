"""
Simple Tanimoto SIMD implementation for benchmarking.
"""
import numpy as np

try:
    from ._native import (
        tanimoto_simple,
        one_to_many_simple,
        many_to_many_simple,
        get_simd_info
    )
    
    __all__ = [
        'tanimoto_simple',
        'one_to_many_simple',
        'many_to_many_simple',
        'get_simd_info',
        'FINGERPRINT_SIZE',
        'BYTES_PER_FINGERPRINT'
    ]
    
    # Module constants
    FINGERPRINT_SIZE = 1024
    BYTES_PER_FINGERPRINT = 128
    
except ImportError as e:
    print(f"Warning: C++ extension not available: {e}")
    
    # Fallback Python implementation
    def tanimoto_simple(fp1, fp2):
        """Python fallback implementation."""
        fp1 = np.asarray(fp1, dtype=np.uint8)
        fp2 = np.asarray(fp2, dtype=np.uint8)
        
        if fp1.shape != (128,) or fp2.shape != (128,):
            raise ValueError("Fingerprints must be 128 bytes (1024 bits)")
        
        # Convert to 64-bit words for efficiency
        fp1_64 = fp1.view(np.uint64)
        fp2_64 = fp2.view(np.uint64)
        
        and_count = 0
        or_count = 0
        
        for w1, w2 in zip(fp1_64, fp2_64):
            and_word = w1 & w2
            or_word = w1 | w2
            and_count += bin(and_word).count('1')
            or_count += bin(or_word).count('1')
        
        if or_count == 0:
            return 0.0
        return and_count / or_count
    
    def one_to_many_simple(query, database):
        """Python fallback implementation."""
        query = np.asarray(query, dtype=np.uint8)
        database = np.asarray(database, dtype=np.uint8)
        
        if query.shape != (1, 128):
            raise ValueError("Query must have shape (1, 128)")
        if database.shape[1] != 128:
            raise ValueError("Database must have shape (n, 128)")
        
        n_db = database.shape[0]
        results = np.zeros(n_db, dtype=np.float32)
        
        for i in range(n_db):
            results[i] = tanimoto_simple(query[0], database[i])
        
        return results
    
    def many_to_many_simple(fp1, fp2):
        """Python fallback implementation."""
        fp1 = np.asarray(fp1, dtype=np.uint8)
        fp2 = np.asarray(fp2, dtype=np.uint8)
        
        if fp1.shape[1] != 128 or fp2.shape[1] != 128:
            raise ValueError("Fingerprints must have 128 bytes per row")
        
        n1 = fp1.shape[0]
        n2 = fp2.shape[0]
        results = np.zeros((n1, n2), dtype=np.float32)
        
        for i in range(n1):
            for j in range(n2):
                results[i, j] = tanimoto_simple(fp1[i], fp2[j])
        
        return results
    
    def get_simd_info():
        return "Python fallback (no SIMD)"
    
    __all__ = [
        'tanimoto_simple',
        'one_to_many_simple',
        'many_to_many_simple',
        'get_simd_info',
        'FINGERPRINT_SIZE',
        'BYTES_PER_FINGERPRINT'
    ]

# Version
__version__ = '0.1.0'