# Tanimoto-SIMD-HPC

High-performance Tanimoto similarity calculator using SIMD (AVX-512/AVX2) and OpenMP parallelization for cheminformatics and molecular fingerprint analysis.

## Overview

This project implements a highly optimized Tanimoto similarity calculator for binary fingerprints (1024-bit and 2048-bit) with the following features:

- **SIMD Acceleration**: AVX-512 and AVX2 vectorized popcount operations
- **OpenMP Parallelization**: Multi-threaded execution for large-scale comparisons
- **Zero-Copy NumPy Integration**: Direct memory access to NumPy arrays
- **Python Bindings**: Clean Python API with scikit-learn compatibility
- **Memory Alignment**: Optimized memory layout for SIMD operations

## Project Structure

```
Tanimoto-SIMD-HPC/
├── CMakeLists.txt              # Root CMake configuration
├── pyproject.toml              # Poetry and build configuration
├── README.md                   # This file
├── docs/                       # Documentation
├── include/tanimoto/           # C++ headers
├── src/
│   ├── cpp/                    # C++ source code
│   │   ├── core/              # Core algorithms
│   │   ├── python/            # Python bindings (pybind11)
│   │   └── tests/             # C++ unit tests
│   └── python/                 # Python package
│       ├── tanimoto_simd/     # Python module
│       ├── tests/             # Python tests
│       └── examples/          # Usage examples
├── benchmarks/                 # Performance benchmarks
└── cmake/                      # CMake modules
```

## Installation

### Using Poetry (Recommended)

```bash
# Install Poetry if not already installed
curl -sSL https://install.python-poetry.org | python3 -

# Clone the repository
git clone https://github.com/tuwien-e165-03/tanimoto-simd.git
cd tanimoto-simd

# Install dependencies and build the project
poetry install --with build

# Activate the virtual environment
poetry shell
```

### Manual Build

```bash
# Create build directory
mkdir build && cd build

# Configure with CMake
cmake .. -DCMAKE_BUILD_TYPE=Release -DTANIMOTO_SIMD_BUILD_PYTHON=ON

# Build
cmake --build . --config Release

# Install Python package
pip install .
```

## Usage

### Python API

```python
import numpy as np
from tanimoto_simd import TanimotoCalculator

# Create calculator
calc = TanimotoCalculator()

# Generate random fingerprints
fp1 = np.random.randint(0, 2, (1024,), dtype=np.uint8)
fp2 = np.random.randint(0, 2, (1024,), dtype=np.uint8)

# Calculate similarity
similarity = calc.tanimoto(fp1, fp2)
print(f"Similarity: {similarity:.4f}")

# One-to-many comparison
query = np.random.randint(0, 2, (1024,), dtype=np.uint8)
database = np.random.randint(0, 2, (1000, 1024), dtype=np.uint8)
similarities = calc.one_to_many(query, database)
print(f"Found {len(similarities)} similarities")
```

### Performance Features

```python
from tanimoto_simd import get_performance_info

# Check available optimizations
print(get_performance_info())

# Output example:
# SIMD Level: AVX-512
# Max Threads: 16
# Memory Alignment: 64-byte
```

## Performance

The library achieves significant speedups compared to naive implementations:

- **10-50x faster** than pure Python implementations
- **3-5x faster** than NumPy-based implementations
- **Linear scaling** with thread count up to available cores
- **Zero memory overhead** for large fingerprint databases

## Documentation

Detailed documentation is available in the `docs/` directory:

- [System Architecture](docs/system_architecture.md)
- [SIMD Strategy](docs/simd_strategy.md)
- [Memory Layout](docs/memory_layout.md)
- [OpenMP Parallelization](docs/openmp_strategy.md)
- [Python Bindings](docs/python_bindings.md)
- [Testing & Benchmarking](docs/testing_benchmarking.md)

## Development

### Running Tests

```bash
# Run C++ tests
cd build && ctest --output-on-failure

# Run Python tests
pytest src/python/tests/
```

### Building Documentation

```bash
# Install documentation dependencies
poetry install --with docs

# Build documentation
cd docs && make html
```

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Citation

If you use this software in your research, please cite:

```
@software{tanimoto_simd_2024,
  title = {Tanimoto-SIMD-HPC: High-performance Tanimoto similarity calculator},
  author = {TU Wien, E165-03 Unit},
  year = {2024},
  url = {https://github.com/tuwien-e165-03/tanimoto-simd}
}
```

## Contact

- Project Repository: https://github.com/tuwien-e165-03/tanimoto-simd
- Issue Tracker: https://github.com/tuwien-e165-03/tanimoto-simd/issues
- Documentation: https://tanimoto-simd.readthedocs.io/