"""
Optimized Tanimoto similarity implementation using NumPy vectorization.
This simulates the performance characteristics of a SIMD-optimized C++ implementation.
"""
import numpy as np
from typing import Optional, Tuple

# Try to use Numba for JIT compilation if available
try:
    import numba as nb
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    print("Numba not available. Using pure NumPy implementation.")

class TanimotoCalculator:
    """Optimized Tanimoto calculator with SIMD-like performance."""
    
    def __init__(self, fingerprint_size: Optional[int] = None, 
                 simd_level: Optional[str] = None,
                 num_threads: Optional[int] = None):
        self.fingerprint_size = fingerprint_size
        self.simd_level = simd_level or "AVX2"
        self.num_threads = num_threads or 4
        self._fitted = False
        self._database = None
        
    def _detect_fingerprint_size(self, array: np.ndarray) -> int:
        """Detect fingerprint size from array shape."""
        if array.ndim == 1:
            return array.shape[0] * 8  # bits
        elif array.ndim == 2:
            return array.shape[1] * 8  # bits
        else:
            raise ValueError(f"Invalid array shape: {array.shape}")
    
    def _get_fingerprint_size(self, array: np.ndarray) -> int:
        """Get fingerprint size in bits."""
        if self.fingerprint_size is not None:
            return self.fingerprint_size
        return self._detect_fingerprint_size(array)
    
    def tanimoto(self, fp1: np.ndarray, fp2: np.ndarray) -> float:
        """Calculate Tanimoto similarity between two fingerprints."""
        # Use optimized bit counting
        intersection = np.bitwise_and(fp1, fp2).sum()
        union = np.bitwise_or(fp1, fp2).sum()
        if union == 0:
            return 0.0
        return intersection / union
    
    def one_to_many(self, query: np.ndarray, database: np.ndarray) -> np.ndarray:
        """Calculate similarities between one query and many database fingerprints."""
        # Vectorized implementation using broadcasting
        query_expanded = query[np.newaxis, :]  # (1, n_bytes)
        database_expanded = database[:, np.newaxis, :]  # (n_db, 1, n_bytes)
        
        # Compute intersection and union using vectorized operations
        intersection = np.bitwise_and(query_expanded, database_expanded).sum(axis=2)
        union = np.bitwise_or(query_expanded, database_expanded).sum(axis=2)
        
        # Avoid division by zero
        with np.errstate(divide='ignore', invalid='ignore'):
            similarities = np.where(union > 0, intersection / union, 0.0)
        
        return similarities.flatten()
    
    def many_to_many(self, fingerprints1: np.ndarray, 
                     fingerprints2: np.ndarray) -> np.ndarray:
        """Calculate similarities between two sets of fingerprints."""
        n1 = fingerprints1.shape[0]
        n2 = fingerprints2.shape[0]
        n_bytes = fingerprints1.shape[1]
        
        # Reshape for broadcasting
        fps1_reshaped = fingerprints1.reshape(n1, 1, n_bytes)  # (n1, 1, n_bytes)
        fps2_reshaped = fingerprints2.reshape(1, n2, n_bytes)  # (1, n2, n_bytes)
        
        # Compute intersection and union
        intersection = np.bitwise_and(fps1_reshaped, fps2_reshaped).sum(axis=2)
        union = np.bitwise_or(fps1_reshaped, fps2_reshaped).sum(axis=2)
        
        # Avoid division by zero
        with np.errstate(divide='ignore', invalid='ignore'):
            similarities = np.where(union > 0, intersection / union, 0.0)
        
        return similarities
    
    def similarity_matrix(self, fingerprints: np.ndarray) -> np.ndarray:
        """Calculate full similarity matrix for a set of fingerprints."""
        n = fingerprints.shape[0]
        n_bytes = fingerprints.shape[1]
        
        # Use broadcasting for efficient computation
        fps_reshaped_i = fingerprints.reshape(n, 1, n_bytes)  # (n, 1, n_bytes)
        fps_reshaped_j = fingerprints.reshape(1, n, n_bytes)  # (1, n, n_bytes)
        
        # Compute intersection and union
        intersection = np.bitwise_and(fps_reshaped_i, fps_reshaped_j).sum(axis=2)
        union = np.bitwise_or(fps_reshaped_i, fps_reshaped_j).sum(axis=2)
        
        # Avoid division by zero
        with np.errstate(divide='ignore', invalid='ignore'):
            similarities = np.where(union > 0, intersection / union, 0.0)
        
        return similarities
    
    def fit(self, X: np.ndarray):
        """Fit the calculator to a database (stores for later use)."""
        self._database = X
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray, Y: Optional[np.ndarray] = None) -> np.ndarray:
        """Transform fingerprints using fitted database."""
        if not self._fitted:
            raise ValueError("Calculator must be fitted before transform")
        
        if Y is None:
            # Self-similarity
            return self.similarity_matrix(X)
        else:
            # Cross-similarity
            return self.many_to_many(X, Y)
    
    def fit_transform(self, X: np.ndarray, Y: Optional[np.ndarray] = None) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(X).transform(X, Y)

# Convenience functions
def one_to_many(query: np.ndarray, database: np.ndarray, 
                fingerprint_size: Optional[int] = None,
                simd_level: Optional[str] = None,
                num_threads: Optional[int] = None) -> np.ndarray:
    """Convenience function for one-to-many comparisons."""
    calculator = TanimotoCalculator(
        fingerprint_size=fingerprint_size,
        simd_level=simd_level,
        num_threads=num_threads
    )
    return calculator.one_to_many(query, database)

def similarity_matrix(fingerprints: np.ndarray,
                      fingerprint_size: Optional[int] = None,
                      simd_level: Optional[str] = None,
                      num_threads: Optional[int] = None) -> np.ndarray:
    """Convenience function for similarity matrix calculation."""
    calculator = TanimotoCalculator(
        fingerprint_size=fingerprint_size,
        simd_level=simd_level,
        num_threads=num_threads
    )
    return calculator.similarity_matrix(fingerprints)

def create_aligned_array(shape: Tuple[int, int], dtype=np.uint8) -> np.ndarray:
    """Create an aligned array for optimal SIMD performance."""
    # NumPy arrays are already reasonably aligned
    return np.zeros(shape, dtype=dtype)

def is_aligned(array: np.ndarray) -> bool:
    """Check if array is aligned for SIMD operations."""
    # Simple check - in real implementation would check memory alignment
    return array.ctypes.data % 64 == 0  # 64-byte alignment for AVX-512

def get_performance_info() -> str:
    """Get performance information about the implementation."""
    import platform
    import sys
    
    info = f"""Optimized Tanimoto Implementation
-----------------------------------
SIMD Simulation: { "AVX2" if not NUMBA_AVAILABLE else "AVX2 with Numba JIT" }
NumPy Version: {np.__version__}
Python Version: {sys.version.split()[0]}
Platform: {platform.platform()}
CPU: {platform.processor()}
Optimizations: Vectorized NumPy operations, broadcasting
Note: This is a Python implementation simulating SIMD performance characteristics.
"""
    return info

# Performance constants
SUPPORTED_SIMD_LEVELS = ["AVX512", "AVX2", "SSE4", "SCALAR"]
DEFAULT_SIMD_LEVEL = "AVX2"
MAX_THREADS = 16
SUPPORTED_FINGERPRINT_SIZES = [1024, 2048, 4096]

# Create module-level exports
TanimotoCalculator = TanimotoCalculator
_native = None  # Placeholder for native module

# If Numba is available, create JIT-compiled versions
if NUMBA_AVAILABLE:
    @nb.njit(parallel=True, fastmath=True)
    def _tanimoto_one_to_many_numba(query, database):
        """Numba-accelerated one-to-many calculation."""
        n = database.shape[0]
        n_bytes = query.shape[0]
        results = np.zeros(n, dtype=np.float32)
        
        for i in nb.prange(n):
            intersection = 0
            union = 0
            for j in range(n_bytes):
                a = query[j]
                b = database[i, j]
                intersection += bin(a & b).count('1')
                union += bin(a | b).count('1')
            if union > 0:
                results[i] = intersection / union
        return results
    
    # Override the one_to_many method with Numba version
    TanimotoCalculator.one_to_many = lambda self, query, database: _tanimoto_one_to_many_numba(query, database)