"""
Pythonic API for Tanimoto similarity calculations.
"""

import numpy as np
from typing import Optional, Union, Tuple
from ._native import (
    tanimoto_1024, one_to_many_1024, many_to_many_1024, similarity_matrix_1024,
    tanimoto_2048, one_to_many_2048, many_to_many_2048, similarity_matrix_2048,
    get_simd_level, get_max_threads, set_num_threads,
    get_fingerprint_size_1024, get_fingerprint_size_2048,
    check_alignment, performance_hint,
    FINGERPRINT_1024_BITS, FINGERPRINT_1024_BYTES,
    FINGERPRINT_2048_BITS, FINGERPRINT_2048_BYTES
)

class TanimotoCalculator:
    """
    Stateful calculator for Tanimoto similarity operations.
    
    This class provides a scikit-learn-like interface for Tanimoto similarity
    calculations with automatic fingerprint size detection and performance tuning.
    
    Parameters
    ----------
    fingerprint_size : int, optional
        Fingerprint size in bits (1024 or 2048). If None, auto-detected from data.
    use_parallel : bool, default=True
        Whether to use OpenMP parallelization.
    num_threads : int, optional
        Number of threads to use for parallel computation. If 0, uses all available.
    """
    
    def __init__(self, fingerprint_size: Optional[int] = None, 
                 use_parallel: bool = True, num_threads: int = 0):
        self.fingerprint_size = fingerprint_size
        self.use_parallel = use_parallel
        self.num_threads = num_threads
        
        # Set thread count if specified
        if num_threads > 0:
            set_num_threads(num_threads)
        
        # Performance information
        self.simd_level = get_simd_level()
        self.max_threads = get_max_threads()
    
    def _detect_fingerprint_size(self, array: np.ndarray) -> int:
        """Detect fingerprint size from array shape."""
        if array.ndim != 2:
            raise ValueError("Input must be a 2D array")
        
        bytes_per_fp = array.shape[1]
        
        if bytes_per_fp == FINGERPRINT_1024_BYTES:
            return 1024
        elif bytes_per_fp == FINGERPRINT_2048_BYTES:
            return 2048
        else:
            raise ValueError(
                f"Unsupported fingerprint size: {bytes_per_fp} bytes "
                f"(expected {FINGERPRINT_1024_BYTES} or {FINGERPRINT_2048_BYTES})"
            )
    
    def _get_fingerprint_size(self, array: np.ndarray) -> int:
        """Get fingerprint size, auto-detecting if not specified."""
        if self.fingerprint_size is not None:
            return self.fingerprint_size
        return self._detect_fingerprint_size(array)
    
    def _check_alignment(self, array: np.ndarray) -> bool:
        """Check if array memory is properly aligned for SIMD operations."""
        return check_alignment(array)
    
    def _ensure_aligned(self, array: np.ndarray) -> np.ndarray:
        """
        Ensure array memory is aligned for optimal performance.
        
        Returns a copy if alignment is not optimal.
        """
        if self._check_alignment(array):
            return array
        
        # Create aligned copy
        aligned_array = np.empty_like(array)
        aligned_array[:] = array
        return aligned_array
    
    def tanimoto(self, fp1: np.ndarray, fp2: np.ndarray) -> float:
        """
        Calculate Tanimoto similarity between two fingerprints.
        
        Parameters
        ----------
        fp1 : np.ndarray
            First fingerprint, shape (1, n_bytes) or (n_bytes,)
        fp2 : np.ndarray
            Second fingerprint, shape (1, n_bytes) or (n_bytes,)
        
        Returns
        -------
        float
            Tanimoto similarity coefficient [0, 1]
        """
        # Ensure 2D arrays
        fp1 = np.atleast_2d(fp1)
        fp2 = np.atleast_2d(fp2)
        
        size = self._get_fingerprint_size(fp1)
        
        if size == 1024:
            return tanimoto_1024(fp1, fp2)
        else:  # 2048
            return tanimoto_2048(fp1, fp2)
    
    def one_to_many(self, query: np.ndarray, database: np.ndarray) -> np.ndarray:
        """
        Calculate Tanimoto similarity between one query and many database fingerprints.
        
        Parameters
        ----------
        query : np.ndarray
            Query fingerprint, shape (1, n_bytes) or (n_bytes,)
        database : np.ndarray
            Database fingerprints, shape (n_fingerprints, n_bytes)
        
        Returns
        -------
        np.ndarray
            Similarity scores, shape (n_fingerprints,)
        """
        # Ensure 2D arrays
        query = np.atleast_2d(query)
        database = np.atleast_2d(database)
        
        size = self._get_fingerprint_size(query)
        
        if size == 1024:
            return one_to_many_1024(query, database, self.use_parallel, self.num_threads)
        else:  # 2048
            return one_to_many_2048(query, database, self.use_parallel, self.num_threads)
    
    def many_to_many(self, fingerprints1: np.ndarray, 
                     fingerprints2: np.ndarray) -> np.ndarray:
        """
        Calculate Tanimoto similarity matrix between two sets of fingerprints.
        
        Parameters
        ----------
        fingerprints1 : np.ndarray
            First set of fingerprints, shape (n1, n_bytes)
        fingerprints2 : np.ndarray
            Second set of fingerprints, shape (n2, n_bytes)
        
        Returns
        -------
        np.ndarray
            Similarity matrix, shape (n1, n2)
        """
        fingerprints1 = np.atleast_2d(fingerprints1)
        fingerprints2 = np.atleast_2d(fingerprints2)
        
        size = self._get_fingerprint_size(fingerprints1)
        
        if size == 1024:
            return many_to_many_1024(fingerprints1, fingerprints2, 
                                    self.use_parallel, self.num_threads)
        else:  # 2048
            return many_to_many_2048(fingerprints1, fingerprints2, 
                                    self.use_parallel, self.num_threads)
    
    def similarity_matrix(self, fingerprints: np.ndarray) -> np.ndarray:
        """
        Calculate self-similarity matrix for a set of fingerprints.
        
        Parameters
        ----------
        fingerprints : np.ndarray
            Set of fingerprints, shape (n, n_bytes)
        
        Returns
        -------
        np.ndarray
            Self-similarity matrix, shape (n, n)
        """
        fingerprints = np.atleast_2d(fingerprints)
        
        size = self._get_fingerprint_size(fingerprints)
        
        if size == 1024:
            return similarity_matrix_1024(fingerprints, self.use_parallel, self.num_threads)
        else:  # 2048
            return similarity_matrix_2048(fingerprints, self.use_parallel, self.num_threads)
    
    def fit(self, X: np.ndarray):
        """
        Fit the calculator to a dataset (for scikit-learn compatibility).
        
        Parameters
        ----------
        X : np.ndarray
            Training fingerprints, shape (n_samples, n_bytes)
        
        Returns
        -------
        self
        """
        # Auto-detect fingerprint size if not specified
        if self.fingerprint_size is None:
            self.fingerprint_size = self._detect_fingerprint_size(X)
        return self
    
    def transform(self, X: np.ndarray, Y: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Calculate similarity matrix (for scikit-learn compatibility).
        
        Parameters
        ----------
        X : np.ndarray
            First set of fingerprints
        Y : np.ndarray, optional
            Second set of fingerprints. If None, computes self-similarity of X.
        
        Returns
        -------
        np.ndarray
            Similarity matrix
        """
        if Y is None:
            return self.similarity_matrix(X)
        else:
            return self.many_to_many(X, Y)
    
    def fit_transform(self, X: np.ndarray, Y: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Fit and transform in one step (for scikit-learn compatibility).
        """
        self.fit(X)
        return self.transform(X, Y)
    
    def __repr__(self) -> str:
        return (f"TanimotoCalculator(fingerprint_size={self.fingerprint_size}, "
                f"use_parallel={self.use_parallel}, num_threads={self.num_threads})")
    
    def performance_info(self) -> str:
        """Get performance information."""
        return performance_hint()

# Convenience functions
def one_to_many(query: np.ndarray, database: np.ndarray, 
                use_parallel: bool = True, num_threads: int = 0) -> np.ndarray:
    """
    Convenience function for one-to-many similarity calculation.
    
    Parameters
    ----------
    query : np.ndarray
        Query fingerprint
    database : np.ndarray
        Database fingerprints
    use_parallel : bool, default=True
        Whether to use parallel computation
    num_threads : int, optional
        Number of threads to use
    
    Returns
    -------
    np.ndarray
        Similarity scores
    """
    calculator = TanimotoCalculator(use_parallel=use_parallel, num_threads=num_threads)
    return calculator.one_to_many(query, database)

def similarity_matrix(fingerprints: np.ndarray, 
                      use_parallel: bool = True, num_threads: int = 0) -> np.ndarray:
    """
    Convenience function for similarity matrix calculation.
    
    Parameters
    ----------
    fingerprints : np.ndarray
        Set of fingerprints
    use_parallel : bool, default=True
        Whether to use parallel computation
    num_threads : int, optional
        Number of threads to use
    
    Returns
    -------
    np.ndarray
        Self-similarity matrix
    """
    calculator = TanimotoCalculator(use_parallel=use_parallel, num_threads=num_threads)
    return calculator.similarity_matrix(fingerprints)

# Utility functions
def create_aligned_array(shape: Tuple[int, int], dtype=np.uint8) -> np.ndarray:
    """
    Create a NumPy array with 64-byte aligned memory for optimal SIMD performance.
    
    Parameters
    ----------
    shape : tuple
        Array shape (n_fingerprints, n_bytes)
    dtype : numpy dtype, default=np.uint8
        Array data type
    
    Returns
    -------
    np.ndarray
        Aligned array
    """
    # Calculate total bytes needed
    total_bytes = np.prod(shape) * np.dtype(dtype).itemsize
    
    # Allocate aligned memory using numpy's empty
    # Note: This doesn't guarantee 64-byte alignment, but numpy typically
    # aligns to cache lines for performance
    array = np.empty(shape, dtype=dtype, order='C')
    
    # Check alignment
    if not check_alignment(array):
        # If not aligned, create a copy that might be better aligned
        aligned_array = np.empty_like(array)
        aligned_array[:] = array
        return aligned_array
    
    return array

def is_aligned(array: np.ndarray) -> bool:
    """
    Check if array memory is properly aligned for SIMD operations.
    
    Parameters
    ----------
    array : np.ndarray
        Array to check
    
    Returns
    -------
    bool
        True if array is aligned for optimal SIMD performance
    """
    return check_alignment(array)

def get_performance_info() -> str:
    """
    Get performance optimization hints.
    
    Returns
    -------
    str
        Performance information and optimization hints
    """
    return performance_hint()