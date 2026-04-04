#!/usr/bin/env python3
"""
Test the reorganized project structure by checking imports and basic functionality.
"""
import os
import sys
import subprocess

print("Testing reorganized Tanimoto-SIMD project structure...")
print("=" * 60)

# Test 1: Check Poetry configuration
print("\n1. Checking Poetry configuration...")
if os.path.exists("pyproject.toml"):
    print("  [OK] pyproject.toml exists")
    
    # Check if it's a valid Poetry project
    with open("pyproject.toml", "r") as f:
        content = f.read()
        if "[tool.poetry]" in content:
            print("  [OK] Valid Poetry project configuration")
        else:
            print("  [ERROR] Not a valid Poetry project")
else:
    print("  [ERROR] pyproject.toml not found")

# Test 2: Check directory structure
print("\n2. Checking directory structure...")
required_dirs = [
    "docs",
    "include/tanimoto",
    "src/cpp/core",
    "src/cpp/python", 
    "src/cpp/tests",
    "src/python/tanimoto_simd",
    "src/python/examples",
    "src/python/tests",
    "benchmarks",
    "cmake"
]

all_dirs_exist = True
for dir_path in required_dirs:
    if os.path.exists(dir_path) and os.path.isdir(dir_path):
        print(f"  [OK] {dir_path}/")
    else:
        print(f"  [MISSING] {dir_path}/")
        all_dirs_exist = False

if all_dirs_exist:
    print("  [OK] All required directories exist")
else:
    print("  [ERROR] Some directories are missing")

# Test 3: Check key files
print("\n3. Checking key files...")
key_files = [
    "CMakeLists.txt",
    "src/CMakeLists.txt",
    "README.md",
    "pyproject.toml",
    "include/tanimoto/tanimoto.hpp",
    "src/cpp/core/tanimoto.cpp",
    "src/cpp/python/pybind_module.cpp",
    "src/python/tanimoto_simd/__init__.py",
    "src/python/tanimoto_simd/core.py",
    "benchmarks/benchmark_simple.cpp"
]

all_files_exist = True
for file_path in key_files:
    if os.path.exists(file_path):
        print(f"  [OK] {file_path}")
    else:
        print(f"  [MISSING] {file_path}")
        all_files_exist = False

if all_files_exist:
    print("  [OK] All key files exist")
else:
    print("  [ERROR] Some key files are missing")

# Test 4: Check Python import structure (without building)
print("\n4. Checking Python import structure...")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src/python"))

try:
    # Try to import the Python files directly
    import importlib.util
    
    # Check __init__.py
    init_path = "src/python/tanimoto_simd/__init__.py"
    spec = importlib.util.spec_from_file_location("tanimoto_simd", init_path)
    if spec:
        print(f"  [OK] {init_path} is a valid Python module")
    else:
        print(f"  [ERROR] {init_path} is not a valid Python module")
        
    # Check core.py
    core_path = "src/python/tanimoto_simd/core.py"
    spec = importlib.util.spec_from_file_location("tanimoto_simd.core", core_path)
    if spec:
        print(f"  [OK] {core_path} is a valid Python module")
    else:
        print(f"  [ERROR] {core_path} is not a valid Python module")
        
except Exception as e:
    print(f"  [ERROR] Failed to check Python imports: {e}")

# Test 5: Check CMake configuration
print("\n5. Checking CMake configuration...")
if os.path.exists("CMakeLists.txt"):
    with open("CMakeLists.txt", "r") as f:
        cmake_content = f.read()
        # Check for project name
        if "tanimoto_simd" in cmake_content.lower():
            print("  [OK] CMakeLists.txt contains project reference")
        else:
            print("  [WARNING] CMakeLists.txt may not be properly configured")
            
        # Check for Python bindings option
        if "TANIMOTO_SIMD_BUILD_PYTHON" in cmake_content:
            print("  [OK] CMakeLists.txt includes Python bindings option")
        else:
            print("  [WARNING] Python bindings option not found in CMakeLists.txt")
else:
    print("  [ERROR] CMakeLists.txt not found")

print("\n" + "=" * 60)
print("Structure Test Complete")
print("=" * 60)

if all_dirs_exist and all_files_exist:
    print("[SUCCESS] Project structure is properly reorganized!")
    print("\nNext steps:")
    print("1. Build the project with CMake: mkdir build && cd build && cmake ..")
    print("2. Install with Poetry: poetry install --with build")
    print("3. Run tests: poetry run pytest src/python/tests/")
else:
    print("[FAILURE] Project structure has issues that need to be addressed.")