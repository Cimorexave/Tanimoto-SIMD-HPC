"""
Setup script for building the Tanimoto-SIMD Python extension.
Uses pybind11 to build the C++ SIMD implementation.
"""
import os
import sys
import subprocess
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
import numpy as np

# Check for CMake
class CMakeExtension(Extension):
    def __init__(self, name, sourcedir=''):
        Extension.__init__(self, name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir)

class CMakeBuild(build_ext):
    def run(self):
        try:
            subprocess.check_output(['cmake', '--version'])
        except OSError:
            raise RuntimeError("CMake must be installed to build the following extensions: " +
                               ", ".join(e.name for e in self.extensions))
        
        for ext in self.extensions:
            self.build_extension(ext)
    
    def build_extension(self, ext):
        extdir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))
        
        # Required for auto-detection of auxiliary "native" libs
        if not extdir.endswith(os.path.sep):
            extdir += os.path.sep
        
        cmake_args = [
            f'-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}',
            f'-DPYTHON_EXECUTABLE={sys.executable}',
            f'-DCMAKE_BUILD_TYPE=Release',
            f'-DTANIMOTO_SIMD_BUILD_PYTHON=ON',
            f'-DTANIMOTO_SIMD_BUILD_TESTS=OFF',
            f'-DTANIMOTO_SIMD_BUILD_BENCHMARKS=OFF',
        ]
        
        # Add NumPy include directory
        cmake_args.append(f'-DNUMPY_INCLUDE_DIR={np.get_include()}')
        
        build_args = []
        
        # Configure
        build_temp = os.path.join(self.build_temp, ext.name)
        if not os.path.exists(build_temp):
            os.makedirs(build_temp)
        
        subprocess.check_call(['cmake', ext.sourcedir] + cmake_args, cwd=build_temp)
        subprocess.check_call(['cmake', '--build', '.', '--config', 'Release'] + build_args, cwd=build_temp)

# Simple pybind11 extension (fallback if CMake fails)
pybind11_extension = Extension(
    'tanimoto_simd._native',
    sources=[
        'src/cpp/python/pybind_module.cpp',
        'src/cpp/core/tanimoto.cpp',
        'src/cpp/core/simd_dispatch.cpp',
        'src/cpp/core/memory_align.cpp',
    ],
    include_dirs=[
        'include',
        'extern/pybind11/include',
        np.get_include(),
    ],
    language='c++',
    extra_compile_args=['/O2', '/arch:AVX2', '/openmp'] if sys.platform == 'win32' else ['-O3', '-mavx2', '-fopenmp'],
    extra_link_args=['/openmp'] if sys.platform == 'win32' else ['-fopenmp'],
)

setup(
    name='tanimoto-simd',
    version='0.1.0',
    author='TU Wien, E165-03 Unit',
    description='High-performance Tanimoto similarity calculator using SIMD and OpenMP',
    long_description=open('README.md').read() if os.path.exists('README.md') else '',
    ext_modules=[CMakeExtension('tanimoto_simd')],
    cmdclass=dict(build_ext=CMakeBuild),
    zip_safe=False,
    python_requires='>=3.8',
    install_requires=['numpy>=1.20'],
    setup_requires=['pybind11>=2.10', 'numpy>=1.20'],
)