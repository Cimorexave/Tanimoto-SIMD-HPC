"""
Mock implementation of tanimoto_simd for benchmarking purposes.
This provides the same API as the real tanimoto_simd module but uses
pure Python/NumPy implementations for testing the benchmarking framework.
"""
import numpy as np
import time
import threading
from typing import Optional, Tuple


class TanimotoCalculator:
    """Mock Tanimoto calculator with the same interface as the real one."""
    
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
    
    def _ensure_aligned(self, array: np.ndarray) -> np.ndarray:
        """Mock alignment check - just returns the array."""
        return array
    
    def _tanimoto_similarity(self, fp1: np.ndarray, fp2: np.ndarray) -> float:
        """Calculate Tanimoto similarity between two fingerprints."""
        # Convert bytes to bits for calculation
        if fp1.dtype == np.uint8:
            # Simple mock implementation
            intersection = np.bitwise_and(fp1, fp2).sum()
            union = np.bitwise_or(fp1, fp2).sum()
            if union == 0:
                return 0.0
            return intersection / union
        else:
            # Assume already in bit format
            intersection = np.logical_and(fp1, fp2).sum()
            union = np.logical_or(fp1, fp2).sum()
            if union == 0:
                return 0.0
            return intersection / union
    
    def tanimoto(self, fp1: np.ndarray, fp2: np.ndarray) -> float:
        """Calculate Tanimoto similarity between two fingerprints."""
        return self._tanimoto_similarity(fp1, fp2)
    
    def one_to_many(self, query: np.ndarray, database: np.ndarray) -> np.ndarray:
        """Calculate similarities between one query and many database fingerprints."""
        n = database.shape[0]
        results = np.zeros(n, dtype=np.float32)
        
        # Mock parallelization
        def process_chunk(start, end):
            for i in range(start, end):
                results[i] = self._tanimoto_similarity(query, database[i])
        
        # Simple threading for mock
        chunk_size = max(1, n // self.num_threads)
        threads = []
        for t in range(self.num_threads):
            start = t * chunk_size
            end = min(n, (t + 1) * chunk_size) if t < self.num_threads - 1 else n
            thread = threading.Thread(target=process_chunk, args=(start, end))
            threads.append(thread)
            thread.start()
        
        for thread in threads:
            thread.join()
        
        return results
    
    def many_to_many(self, fingerprints1: np.ndarray, 
                     fingerprints2: np.ndarray) -> np.ndarray:
        """Calculate similarities between two sets of fingerprints."""
        n1 = fingerprints1.shape[0]
        n2 = fingerprints2.shape[0]
        results = np.zeros((n1, n2), dtype=np.float32)
        
        # Simple double loop for mock
        for i in range(n1):
            for j in range(n2):
                results[i, j] = self._tanimoto_similarity(fingerprints1[i], fingerprints2[j])
        
        return results
    
    def similarity_matrix(self, fingerprints: np.ndarray) -> np.ndarray:
        """Calculate full similarity matrix for a set of fingerprints."""
        n = fingerprints.shape[0]
        results = np.zeros((n, n), dtype=np.float32)
        
        # Upper triangular calculation
        for i in range(n):
            for j in range(i, n):
                sim = self._tanimoto_similarity(fingerprints[i], fingerprints[j])
                results[i, j] = sim
                results[j, i] = sim
        
        return results
    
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
    """Create an aligned array (mock - just returns regular array)."""
    return np.zeros(shape, dtype=dtype)


def is_aligned(array: np.ndarray) -> bool:
    """Check if array is aligned (mock - always returns True)."""
    return True


def get_performance_info() -> str:
    """Get performance information about the implementation."""
    return """Mock Tanimoto SIMD Implementation
-----------------------------------
SIMD Level: AVX2 (mock)
Threads: 4 (mock)
Fingerprint sizes supported: 1024, 2048 bits
Implementation: Pure Python/NumPy mock
Note: This is a mock implementation for benchmarking framework testing.
"""


# Mock native module
class _native:
    """Mock native module."""
    
    @staticmethod
    def tanimoto_one_to_many_avx512(*args, **kwargs):
        raise NotImplementedError("Mock implementation")
    
    @staticmethod
    def tanimoto_one_to_many_avx2(*args, **kwargs):
        raise NotImplementedError("Mock implementation")
    
    @staticmethod
    def tanimoto_many_to_many_avx512(*args, **kwargs):
        raise NotImplementedError("Mock implementation")
    
    @staticmethod
    def tanimoto_many_to_many_avx2(*args, **kwargs):
        raise NotImplementedError("Mock implementation")
    
    @staticmethod
    def get_simd_level():
        return "AVX2"
    
    @staticmethod
    def get_cpu_info():
        return "Mock CPU: Intel(R) Xeon(R) CPU @ 2.30GHz"
    
    @staticmethod
    def set_num_threads(num_threads: int):
        return True


# Create module-level exports
TanimotoCalculator = TanimotoCalculator
_native = _native()

# Performance constants
SUPPORTED_SIMD_LEVELS = ["AVX512", "AVX2", "SSE4", "SCALAR"]
DEFAULT_SIMD_LEVEL = "AVX2"
MAX_THREADS = 16
SUPPORTED_FINGERPRINT_SIZES = [1024, 2048, 4096]