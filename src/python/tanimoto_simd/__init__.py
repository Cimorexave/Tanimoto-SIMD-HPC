"""
Tanimoto-SIMD-HPC: High-performance Tanimoto similarity calculator using SIMD and OpenMP.

This package provides accelerated Tanimoto similarity calculations for molecular fingerprints
(1024-bit and 2048-bit) using SIMD instructions (AVX-512/AVX2) and OpenMP parallelization.
"""

from ._native import *
from .core import TanimotoCalculator, one_to_many, similarity_matrix
import numpy as np

__version__ = "1.0.0"
__all__ = [
    # Direct C++ bindings
    "tanimoto_1024",
    "one_to_many_1024", 
    "many_to_many_1024",
    "similarity_matrix_1024",
    "tanimoto_2048",
    "one_to_many_2048",
    "many_to_many_2048",
    "similarity_matrix_2048",
    "get_simd_level",
    "get_max_threads",
    "set_num_threads",
    "get_fingerprint_size_1024",
    "get_fingerprint_size_2048",
    "check_alignment",
    "performance_hint",
    
    # Pythonic API
    "TanimotoCalculator",
    "one_to_many",
    "similarity_matrix",
    
    # Constants
    "FINGERPRINT_1024_BITS",
    "FINGERPRINT_1024_BYTES",
    "FINGERPRINT_2048_BITS",
    "FINGERPRINT_2048_BYTES",
]

# Re-export constants
FINGERPRINT_1024_BITS = _native.FINGERPRINT_1024_BITS
FINGERPRINT_1024_BYTES = _native.FINGERPRINT_1024_BYTES
FINGERPRINT_2048_BITS = _native.FINGERPRINT_2048_BITS
FINGERPRINT_2048_BYTES = _native.FINGERPRINT_2048_BYTES

def __getattr__(name):
    """Lazy import for backward compatibility."""
    if name == "__version__":
        return __version__
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")