#!/usr/bin/env python3
"""
Simple test to verify the Tanimoto-SIMD Python module structure.
This test doesn't require the C++ library to be built.
"""
import os
import sys

# Add the python directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src/python'))

print("Testing Tanimoto-SIMD Python module structure...")

# Test 1: Check if Python files exist
print("\n1. Checking Python files...")
python_files = [
    'src/python/tanimoto_simd/__init__.py',
    'src/python/tanimoto_simd/core.py',
    'src/python/examples/basic_usage.py',
    'src/python/examples/performance_benchmark.py',
    'src/python/examples/README.md',
    'src/python/tests/test_tanimoto.py'
]

all_files_exist = True
for file_path in python_files:
    if os.path.exists(file_path):
        print(f"  [OK] {file_path}")
    else:
        print(f"  [MISSING] {file_path}")
        all_files_exist = False

if not all_files_exist:
    print("\nWarning: Some Python files are missing.")
else:
    print("\n[OK] All Python files exist.")

# Test 2: Check Python module structure
print("\n2. Checking Python module structure...")
try:
    # Try to import the Python wrapper (will fail if C++ library not built)
    import tanimoto_simd
    print("  [OK] Successfully imported 'tanimoto_simd' package")
    
    # Check attributes
    expected_attrs = ['TanimotoCalculator', 'one_to_many', 'similarity_matrix']
    for attr in expected_attrs:
        if hasattr(tanimoto_simd, attr):
            print(f"  [OK] Attribute '{attr}' exists")
        else:
            print(f"  [MISSING] Attribute '{attr}'")
    
except ImportError as e:
    print(f"  [ERROR] Could not import 'tanimoto_simd': {e}")
    print("  Note: This is expected if the C++ library is not built yet.")
except Exception as e:
    print(f"  [ERROR] Error importing module: {e}")

# Test 3: Check C++ source files
print("\n3. Checking C++ source files...")
cpp_files = [
    'src/cpp/python/pybind_module.cpp',
    'include/tanimoto/tanimoto.hpp',
    'include/tanimoto/simd_kernels.hpp',
    'include/tanimoto/parallel.hpp',
    'include/tanimoto/memory.hpp',
    'src/cpp/core/tanimoto.cpp',
    'src/cpp/core/simd_dispatch.cpp',
    'src/cpp/core/memory_align.cpp',
    'src/cpp/tests/test_tanimoto.cpp',
    'src/cpp/tests/test_simd.cpp'
]

all_cpp_files_exist = True
for file_path in cpp_files:
    if os.path.exists(file_path):
        print(f"  [OK] {file_path}")
    else:
        print(f"  [MISSING] {file_path}")
        all_cpp_files_exist = False

if not all_cpp_files_exist:
    print("\nWarning: Some C++ source files are missing.")
else:
    print("\n[OK] All C++ source files exist.")

# Test 4: Check CMake configuration
print("\n4. Checking build configuration...")
build_files = [
    'CMakeLists.txt',
    'cmake/SIMDDetection.cmake',
    'src/CMakeLists.txt'
]

all_build_files_exist = True
for file_path in build_files:
    if os.path.exists(file_path):
        print(f"  [OK] {file_path}")
    else:
        print(f"  [MISSING] {file_path}")
        all_build_files_exist = False

if not all_build_files_exist:
    print("\nWarning: Some build files are missing.")
else:
    print("\n[OK] All build configuration files exist.")

# Test 5: Check documentation
print("\n5. Checking documentation...")
doc_files = [
    'docs/custom_requirements.md',
    'docs/system_architecture.md',
    'docs/simd_strategy.md',
    'docs/memory_layout.md',
    'docs/openmp_strategy.md',
    'docs/python_bindings.md',
    'docs/cmake_configuration.md',
    'docs/testing_benchmarking.md',
    'docs/implementation_roadmap.md',
    'docs/project_plan_summary.md'
]

all_doc_files_exist = True
for file_path in doc_files:
    if os.path.exists(file_path):
        print(f"  [OK] {file_path}")
    else:
        print(f"  [MISSING] {file_path}")
        all_doc_files_exist = False

if not all_doc_files_exist:
    print("\nWarning: Some documentation files are missing.")
else:
    print("\n[OK] All documentation files exist.")

print("\n" + "=" * 60)
print("Test Summary")
print("=" * 60)

if all_files_exist and all_cpp_files_exist and all_build_files_exist and all_doc_files_exist:
    print("[OK] All files are present and accounted for.")
    print("\nThe Tanimoto-SIMD project structure is complete.")
    print("\nTo build the project:")
    print("1. Create a build directory: mkdir build && cd build")
    print("2. Configure with CMake: cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON_BINDINGS=ON")
    print("3. Build: cmake --build . --config Release")
    print("4. Install Python bindings: cd src/python && pip install .")
else:
    print("[ERROR] Some files are missing. Please check the warnings above.")
    print("\nThe project structure may be incomplete.")

print("\nNext steps:")
print("- Build the C++ library with CMake")
print("- Run the Python examples to verify functionality")
print("- Run the unit tests to ensure correctness")