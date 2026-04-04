from setuptools import setup, Extension
import numpy as np
import sys

# Define the extension module
extension = Extension(
    'tanimoto_simd_simple._native',
    sources=['src/cpp/python/simple_simd.cpp'],
    include_dirs=[
        np.get_include(),
        # pybind11 will be found automatically if installed
    ],
    language='c++',
    extra_compile_args=[
        '-O3', '-std=c++17', '-mavx2', '-fopenmp',
        '-DNDEBUG', '-fPIC'
    ] if sys.platform != 'win32' else [
        '/O2', '/std:c++17', '/arch:AVX2', '/openmp',
        '/DNDEBUG'
    ],
    extra_link_args=[
        '-fopenmp'
    ] if sys.platform != 'win32' else [
        '/openmp'
    ],
)

setup(
    name='tanimoto-simd-simple',
    version='0.1.0',
    author='TU Wien, E165-03 Unit',
    description='Simple high-performance Tanimoto similarity calculator using SIMD',
    ext_modules=[extension],
    packages=['tanimoto_simd_simple'],
    package_dir={'': 'src/python'},
    install_requires=['numpy>=1.20', 'pybind11>=2.10'],
    python_requires='>=3.8',
)