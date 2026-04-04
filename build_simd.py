#!/usr/bin/env python3
"""
Build script for the Tanimoto SIMD C++ extension using pybind11.
This script builds the extension directly without CMake.
"""
import os
import sys
import subprocess
import platform
from pathlib import Path
import numpy as np

def check_compiler():
    """Check if a suitable C++ compiler is available."""
    if platform.system() == "Windows":
        # Check for MSVC
        try:
            result = subprocess.run(["cl", "/?"], capture_output=True, text=True)
            if result.returncode == 0:
                print("MSVC compiler found")
                return "msvc"
        except FileNotFoundError:
            pass
        
        # Check for MinGW
        try:
            result = subprocess.run(["g++", "--version"], capture_output=True, text=True)
            if result.returncode == 0:
                print("MinGW/g++ compiler found")
                return "mingw"
        except FileNotFoundError:
            pass
        
        print("No C++ compiler found. Please install Visual Studio Build Tools or MinGW.")
        return None
    else:
        # Linux/macOS - check for g++ or clang++
        for compiler in ["g++", "clang++"]:
            try:
                result = subprocess.run([compiler, "--version"], capture_output=True, text=True)
                if result.returncode == 0:
                    print(f"{compiler} compiler found")
                    return compiler
            except FileNotFoundError:
                continue
        
        print("No C++ compiler found. Please install g++ or clang++.")
        return None

def build_extension():
    """Build the C++ extension using pybind11."""
    print("Building Tanimoto SIMD C++ extension...")
    
    # Get paths
    project_dir = Path(__file__).parent
    include_dir = project_dir / "include"
    src_dir = project_dir / "src"
    
    # Source files
    sources = [
        src_dir / "cpp" / "python" / "pybind_module.cpp",
        src_dir / "cpp" / "core" / "tanimoto.cpp",
        src_dir / "cpp" / "core" / "simd_dispatch.cpp",
        src_dir / "cpp" / "core" / "memory_align.cpp",
    ]
    
    # Check all source files exist
    for src in sources:
        if not src.exists():
            print(f"Error: Source file not found: {src}")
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
    
    # Get Python include path
    import sys
    python_include = Path(sys.prefix) / "include"
    
    # Determine compiler and flags
    system = platform.system()
    compiler = check_compiler()
    
    if not compiler:
        return False
    
    # Build directory
    build_dir = project_dir / "build"
    build_dir.mkdir(exist_ok=True)
    
    # Output library
    if system == "Windows":
        output_lib = build_dir / "_native.pyd"
    else:
        output_lib = build_dir / "_native.so"
    
    # Compiler flags
    if system == "Windows":
        if compiler == "msvc":
            compile_cmd = [
                "cl", "/nologo", "/O2", "/MT", "/EHsc", "/std:c++17",
                f"/I{include_dir}", f"/I{pybind11_include}", f"/I{numpy_include}",
                "/DNDEBUG", "/D_WINDOWS", "/D_USRDLL",
                "/D_EXPORT_DLL", "/D_CRT_SECURE_NO_WARNINGS",
                "/openmp", "/arch:AVX2",
                "/LD",  # Create DLL
                f"/Fe{output_lib}",
            ] + [str(src) for src in sources]
            
            # Additional libraries
            compile_cmd.extend(["/link", "/DLL"])
        else:  # mingw
            compile_cmd = [
                "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
                f"-I{include_dir}", f"-I{pybind11_include}", f"-I{numpy_include}", f"-I{python_include}",
                "-DNDEBUG", "-mavx2", "-fopenmp",
                "-o", str(output_lib),
            ] + [str(src) for src in sources]
    else:
        # Linux/macOS
        compile_cmd = [
            compiler, "-O3", "-std=c++17", "-shared", "-fPIC",
            f"-I{include_dir}", f"-I{pybind11_include}", f"-I{numpy_include}", f"-I{python_include}",
            "-DNDEBUG", "-mavx2", "-fopenmp",
            "-o", str(output_lib),
        ] + [str(src) for src in sources]
    
    print(f"Compiling with command: {' '.join(compile_cmd[:10])}...")
    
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

def test_import():
    """Test if the built module can be imported."""
    print("\nTesting module import...")
    
    # Add build directory to Python path
    build_dir = Path(__file__).parent / "build"
    sys.path.insert(0, str(build_dir))
    
    try:
        import _native
        print(f"Successfully imported _native module")
        print(f"Module location: {_native.__file__}")
        
        # Test basic functionality
        import numpy as np
        
        # Create test fingerprints
        fp1 = np.random.randint(0, 256, (128,), dtype=np.uint8)
        fp2 = np.random.randint(0, 256, (128,), dtype=np.uint8)
        
        # Test single comparison
        similarity = _native.py_tanimoto_1024(fp1, fp2)
        print(f"Test similarity calculation: {similarity}")
        
        return True
    except Exception as e:
        print(f"Import test failed: {e}")
        return False

def main():
    """Main build function."""
    print("=" * 80)
    print("Tanimoto SIMD C++ Extension Builder")
    print("=" * 80)
    
    # Check prerequisites
    print("\n1. Checking prerequisites...")
    
    # Check Python version
    if sys.version_info < (3, 8):
        print(f"Error: Python 3.8+ required, found {sys.version}")
        return 1
    
    # Build extension
    print("\n2. Building extension...")
    if not build_extension():
        print("Build failed!")
        return 1
    
    # Test import
    print("\n3. Testing module...")
    if not test_import():
        print("Import test failed!")
        return 1
    
    print("\n" + "=" * 80)
    print("Build completed successfully!")
    print("The C++ SIMD extension is ready to use.")
    print("=" * 80)
    
    return 0

if __name__ == "__main__":
    sys.exit(main())