# Tanimoto-SIMD Examples

This directory contains example scripts demonstrating the usage of the Tanimoto-SIMD library.

## Available Examples

### 1. `basic_usage.py`
A comprehensive introduction to the library's functionality:
- Basic fingerprint comparisons (1024-bit and 2048-bit)
- One-to-many similarity calculations
- Many-to-many similarity matrices
- Performance tuning and optimization
- Error handling and edge cases

**Usage:**
```bash
cd python/examples
python basic_usage.py
```

### 2. `performance_benchmark.py`
Performance benchmarking and analysis:
- One-to-many scaling with database size
- Many-to-many matrix calculations
- Thread scaling analysis
- SIMD performance impact
- Comparison with pure Python implementation

**Usage:**
```bash
cd python/examples
python performance_benchmark.py
```

## Prerequisites

Before running the examples, ensure:
1. The Tanimoto-SIMD library is built and installed
2. Python 3.7+ is installed
3. NumPy is installed (`pip install numpy`)

## Building the Library

To build the library from source:

```bash
# From the project root directory
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON_BINDINGS=ON
cmake --build . --config Release

# Install Python bindings
cd src/python
pip install .
```

## Quick Start Example

Here's a minimal example to get started:

```python
import numpy as np
from tanimoto_simd import TanimotoCalculator

# Create a calculator for 1024-bit fingerprints
calculator = TanimotoCalculator(fingerprint_bits=1024)

# Create some test fingerprints
fp1 = np.ones(128, dtype=np.uint8) * 0xFF  # 1024-bit = 128 bytes
fp2 = np.zeros(128, dtype=np.uint8)

# Calculate similarity
similarity = calculator.tanimoto(fp1, fp2)
print(f"Similarity: {similarity:.4f}")  # Should be 0.0

# One-to-many comparison
database = np.random.randint(0, 256, (1000, 128), dtype=np.uint8)
similarities = calculator.one_to_many(fp1, database)
print(f"Computed {len(similarities)} similarities")
```

## Performance Tips

1. **Use parallel processing** for datasets larger than 1000 fingerprints
2. **Enable SIMD optimizations** by ensuring your CPU supports AVX-512 or AVX2
3. **Consider memory alignment** for optimal AVX-512 performance
4. **Batch operations** are more efficient than individual comparisons
5. **Adjust thread count** based on your system capabilities

## Expected Output

When running `basic_usage.py`, you should see output similar to:

```
Tanimoto-SIMD Library Examples
============================================================
Example 1: Basic Fingerprint Comparisons
------------------------------------------------------------
Detected SIMD level: AVX-512
Maximum OpenMP threads: 16
Fingerprint sizes: 1024-bit = 128 bytes, 2048-bit = 256 bytes

--- 1024-bit fingerprints ---
Identical fingerprints similarity: 1.0000 (expected: 1.0)
Different fingerprints similarity: 0.0000 (expected: 0.0)
Partial similarity (50% overlap): 0.5000 (expected: 0.5000)

--- 2048-bit fingerprints ---
2048-bit different fingerprints similarity: 0.0000 (expected: 0.0)
...
```

## Troubleshooting

### Import Errors
If you get import errors, ensure:
- The library is properly built and installed
- You're running Python from the correct environment
- The `tanimoto_simd` module is in your Python path

### Performance Issues
If performance is lower than expected:
- Check that SIMD instructions are enabled (run `basic_usage.py` to see detected SIMD level)
- Ensure you're using Release builds, not Debug builds
- Verify memory alignment for optimal AVX-512 performance

### Memory Issues
For very large datasets:
- Use batch processing instead of loading all data at once
- Consider using memory-mapped files for disk-based operations
- Monitor memory usage during computation

## License

These examples are part of the Tanimoto-SIMD project, developed at TU Wien, E165-03 Unit.