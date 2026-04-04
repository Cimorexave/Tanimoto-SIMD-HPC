#!/usr/bin/env python3
"""
Build script for the simple Tanimoto SIMD C++ extension.
"""
import os
import sys
import subprocess
import platform
from pathlib import Path
import numpy as np

def build_simple_extension():
    """Build the simple C++ extension."""
    print("Building simple Tanimoto SIMD C++ extension...")
    
    # Get paths
    project_dir = Path(__file__).parent
    src_file = project_dir / "src" / "cpp" / "python" / "simple_simd.cpp"
    
    if not src_file.exists():
        print(f"Error: Source file not found: {src_file}")
        return False
    
    # Get pybind11 include path
    try:
        import pybind11
        pybind11_include = Path(pybind11.get_include())
    except ImportError:
        print("Error: pybind11 not installed. Run: pip install pybind11")
        return False
    
    # Get numpy include path
    numpy_include = np.get_include()
    
    # Get Python include path and library
    python_include = Path(sys.prefix) / "include"
    python_libs = Path(sys.prefix) / "libs"
    
    # Build directory
    build_dir = project_dir / "build_simple"
    build_dir.mkdir(exist_ok=True)
    
    # Output library
    if platform.system() == "Windows":
        output_lib = build_dir / "_native_simple.pyd"
    else:
        output_lib = build_dir / "_native_simple.so"
    
    # Compiler flags for Windows with MinGW
    compile_cmd = [
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        f"-I{pybind11_include}", f"-I{numpy_include}", f"-I{python_include}",
        "-DNDEBUG", "-mavx2", "-fopenmp",
        "-o", str(output_lib),
        str(src_file)
    ]
    
    # Add Python library linking for Windows
    if platform.system() == "Windows":
        # Find Python library
        python_lib = None
        for lib_file in python_libs.glob("python*.lib"):
            python_lib = lib_file
            break
        
        if python_lib:
            compile_cmd.extend([f"-L{python_libs}", f"-l:{python_lib.name}"])
        else:
            # Fallback to linking with Python DLL
            compile_cmd.extend([f"-L{python_libs}", "-lpython3"])
    
    print(f"Compiling with command: {' '.join(compile_cmd[:8])}...")
    
    # Run compilation
    try:
        result = subprocess.run(compile_cmd, cwd=project_dir, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"Compilation failed with return code {result.returncode}")
            print(f"STDOUT: {result.stdout}")
            print(f"STDERR: {result.stderr}")
            return False
        
        print(f"Compilation successful! Library created at: {output_lib}")
        
        # Copy to Python package directory
        python_pkg_dir = project_dir / "src" / "python" / "tanimoto_simd"
        dest_lib = python_pkg_dir / output_lib.name
        
        import shutil
        shutil.copy2(output_lib, dest_lib)
        print(f"Copied to Python package: {dest_lib}")
        
        return True
        
    except Exception as e:
        print(f"Error during compilation: {e}")
        return False

def test_simple_module():
    """Test if the built module can be imported."""
    print("\nTesting simple module import...")
    
    # Add build directory to Python path
    build_dir = Path(__file__).parent / "build_simple"
    sys.path.insert(0, str(build_dir))
    
    try:
        import _native_simple
        print(f"Successfully imported _native_simple module")
        print(f"Module location: {_native_simple.__file__}")
        
        # Test SIMD info
        simd_info = _native_simple.get_simd_info()
        print(f"SIMD info: {simd_info}")
        
        # Test basic functionality
        import numpy as np
        
        # Create test fingerprints
        fp1 = np.random.randint(0, 256, (128,), dtype=np.uint8)
        fp2 = np.random.randint(0, 256, (128,), dtype=np.uint8)
        
        # Test single comparison
        similarity = _native_simple.tanimoto_simple(fp1, fp2)
        print(f"Test similarity calculation: {similarity}")
        
        # Test one-to-many
        database = np.random.randint(0, 256, (10, 128), dtype=np.uint8)
        query = np.random.randint(0, 256, (128,), dtype=np.uint8)
        
        results = _native_simple.one_to_many_simple(query.reshape(1, 128), database)
        print(f"One-to-many results shape: {results.shape}")
        
        return True
    except Exception as e:
        print(f"Import test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main build function."""
    print("=" * 80)
    print("Simple Tanimoto SIMD C++ Extension Builder")
    print("=" * 80)
    
    # Build extension
    print("\n1. Building extension...")
    if not build_simple_extension():
        print("Build failed!")
        return 1
    
    # Test import
    print("\n2. Testing module...")
    if not test_simple_module():
        print("Import test failed!")
        return 1
    
    print("\n" + "=" * 80)
    print("Build completed successfully!")
    print("The simple C++ SIMD extension is ready to use.")
    print("=" * 80)
    
    return 0

if __name__ == "__main__":
    sys.exit(main())