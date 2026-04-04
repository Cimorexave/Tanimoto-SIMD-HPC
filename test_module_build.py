#!/usr/bin/env python3
"""Test if the tanimoto_simd module is built and can be imported."""
import sys
import os

# Add the python directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src/python'))

print("Testing tanimoto_simd module import...")
print("="*60)

try:
    import tanimoto_simd
    print("[OK] Successfully imported tanimoto_simd package")
    
    # Try to get attributes
    try:
        from tanimoto_simd import TanimotoCalculator
        print("[OK] TanimotoCalculator class available")
    except ImportError as e:
        print(f"[ERROR] TanimotoCalculator not available: {e}")
    
    try:
        from tanimoto_simd import get_performance_info
        print("[OK] get_performance_info function available")
    except ImportError as e:
        print(f"[ERROR] get_performance_info not available: {e}")
    
    # Try to create an instance
    try:
        calc = TanimotoCalculator()
        print("[OK] Successfully created TanimotoCalculator instance")
    except Exception as e:
        print(f"[ERROR] Failed to create TanimotoCalculator: {e}")
    
except ImportError as e:
    print(f"[ERROR] Failed to import tanimoto_simd: {e}")
    print("\nThe tanimoto_simd module needs to be built.")
    print("\nTo build the module:")
    print("1. Create build directory: mkdir build && cd build")
    print("2. Configure CMake: cmake .. -DCMAKE_BUILD_TYPE=Release -DTANIMOTO_SIMD_BUILD_PYTHON=ON")
    print("3. Build: cmake --build . --config Release")
    print("4. Install: cd src/python && pip install -e .")
    
print("\n" + "="*60)
print("Module test complete.")