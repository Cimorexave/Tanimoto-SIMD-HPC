#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>
#include <stdexcept>
#include <string>
#include "tanimoto/tanimoto.hpp"
#include "tanimoto/simd_kernels.hpp"
#include "tanimoto/parallel.hpp"

namespace py = pybind11;
using namespace tanimoto;

// Helper function to throw Python exceptions with better error messages
inline void throw_value_error(const std::string& msg) {
    throw py::value_error(msg);
}

inline void throw_runtime_error(const std::string& msg) {
    throw py::runtime_error(msg);
}

inline void throw_type_error(const std::string& msg) {
    throw py::type_error(msg);
}

// Convert NumPy array to vector of FingerprintView objects
template<size_t Bits>
std::vector<FingerprintView<Bits>> numpy_to_fingerprint_views(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> array) {
    if (array.ndim() != 2) {
        throw_value_error("Input array must be 2-dimensional (shape: [n_fingerprints, n_bytes])");
    }
    
    size_t num_fingerprints = array.shape(0);
    size_t expected_bytes = Bits / 8;
    
    if (array.shape(1) != expected_bytes) {
        throw_value_error("Input array has wrong shape for " + std::to_string(Bits) +
                         "-bit fingerprints. Expected " + std::to_string(expected_bytes) +
                         " bytes per fingerprint, got " + std::to_string(array.shape(1)));
    }
    
    // Check for empty array
    if (num_fingerprints == 0) {
        return {};  // Return empty vector
    }
    
    // Get pointer to data
    auto buf = array.request();
    uint8_t* data = static_cast<uint8_t*>(buf.ptr);
    
    // Check if data pointer is valid
    if (data == nullptr) {
        throw_runtime_error("Input array has null data pointer");
    }
    
    // Create views without copying data
    std::vector<FingerprintView<Bits>> views;
    views.reserve(num_fingerprints);
    
    for (size_t i = 0; i < num_fingerprints; ++i) {
        views.emplace_back(data + i * expected_bytes);
    }
    
    return views;
}

// Convert vector of results to NumPy array
py::array_t<float> results_to_numpy(const std::vector<float>& results) {
    // Create 1D array
    auto result = py::array_t<float>(results.size());
    auto buf = result.request();
    float* ptr = static_cast<float*>(buf.ptr);
    
    std::copy(results.begin(), results.end(), ptr);
    return result;
}

// Convert 2D results to NumPy array
py::array_t<float> results_to_numpy_2d(const std::vector<float>& results, size_t rows, size_t cols) {
    // Create 2D array
    auto result = py::array_t<float>({rows, cols});
    auto buf = result.request();
    float* ptr = static_cast<float*>(buf.ptr);
    
    std::copy(results.begin(), results.end(), ptr);
    return result;
}

// Python wrapper for single Tanimoto similarity
template<size_t Bits>
float py_tanimoto(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> fp1_array,
                  py::array_t<uint8_t, py::array::c_style | py::array::forcecast> fp2_array) {
    try {
        auto views1 = numpy_to_fingerprint_views<Bits>(fp1_array);
        auto views2 = numpy_to_fingerprint_views<Bits>(fp2_array);
        
        if (views1.size() != 1 || views2.size() != 1) {
            throw_value_error("Input arrays must contain exactly one fingerprint each. "
                             "Got shapes: [" + std::to_string(views1.size()) + "] and [" +
                             std::to_string(views2.size()) + "]");
        }
        
        return tanimoto_auto(views1[0], views2[0]);
    } catch (const std::exception& e) {
        // Convert C++ exceptions to Python exceptions
        throw_runtime_error(std::string("Tanimoto calculation failed: ") + e.what());
    } catch (...) {
        throw_runtime_error("Unknown error in Tanimoto calculation");
    }
}

// Python wrapper for one-to-many comparison
template<size_t Bits>
py::array_t<float> py_one_to_many(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> query_array,
                                  py::array_t<uint8_t, py::array::c_style | py::array::forcecast> database_array,
                                  bool use_parallel = true,
                                  int num_threads = 0) {
    try {
        auto query_views = numpy_to_fingerprint_views<Bits>(query_array);
        auto database_views = numpy_to_fingerprint_views<Bits>(database_array);
        
        if (query_views.size() != 1) {
            throw_value_error("Query array must contain exactly one fingerprint. "
                             "Got shape: [" + std::to_string(query_views.size()) + "]");
        }
        
        // Handle empty database
        if (database_views.empty()) {
            return results_to_numpy({});  // Return empty array
        }
        
        // Validate thread count
        if (num_threads < 0) {
            throw_value_error("Number of threads must be non-negative. Got: " +
                             std::to_string(num_threads));
        }
        
        std::vector<float> results(database_views.size());
        
        if (use_parallel) {
            OpenMPConfig config;
            if (num_threads > 0) {
                config.num_threads = num_threads;
            }
            
            tanimoto_one_to_many_parallel_auto(
                query_views[0],
                database_views.data(),
                database_views.size(),
                results.data(),
                config
            );
        } else {
            tanimoto_one_to_many_auto(
                query_views[0],
                database_views.data(),
                database_views.size(),
                results.data()
            );
        }
        
        return results_to_numpy(results);
    } catch (const std::exception& e) {
        // Convert C++ exceptions to Python exceptions
        throw_runtime_error(std::string("One-to-many calculation failed: ") + e.what());
    } catch (...) {
        throw_runtime_error("Unknown error in one-to-many calculation");
    }
}

// Python wrapper for many-to-many comparison
template<size_t Bits>
py::array_t<float> py_many_to_many(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> fingerprints1_array,
                                   py::array_t<uint8_t, py::array::c_style | py::array::forcecast> fingerprints2_array,
                                   bool use_parallel = true,
                                   int num_threads = 0) {
    try {
        auto views1 = numpy_to_fingerprint_views<Bits>(fingerprints1_array);
        auto views2 = numpy_to_fingerprint_views<Bits>(fingerprints2_array);
        
        // Handle empty inputs
        if (views1.empty() || views2.empty()) {
            return results_to_numpy_2d({}, views1.size(), views2.size());
        }
        
        // Validate thread count
        if (num_threads < 0) {
            throw_value_error("Number of threads must be non-negative. Got: " +
                             std::to_string(num_threads));
        }
        
        std::vector<float> results(views1.size() * views2.size());
        
        if (use_parallel) {
            OpenMPConfig config;
            if (num_threads > 0) {
                config.num_threads = num_threads;
            }
            
            tanimoto_many_to_many_parallel_auto(
                views1.data(), views1.size(),
                views2.data(), views2.size(),
                results.data(),
                config
            );
        } else {
            tanimoto_many_to_many_auto(
                views1.data(), views1.size(),
                views2.data(), views2.size(),
                results.data()
            );
        }
        
        return results_to_numpy_2d(results, views1.size(), views2.size());
    } catch (const std::exception& e) {
        // Convert C++ exceptions to Python exceptions
        throw_runtime_error(std::string("Many-to-many calculation failed: ") + e.what());
    } catch (...) {
        throw_runtime_error("Unknown error in many-to-many calculation");
    }
}

// Python wrapper for similarity matrix (self-similarity)
template<size_t Bits>
py::array_t<float> py_similarity_matrix(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> fingerprints_array,
                                        bool use_parallel = true,
                                        int num_threads = 0) {
    try {
        auto views = numpy_to_fingerprint_views<Bits>(fingerprints_array);
        size_t n = views.size();
        
        // Handle empty input
        if (n == 0) {
            return results_to_numpy_2d({}, 0, 0);
        }
        
        // Validate thread count
        if (num_threads < 0) {
            throw_value_error("Number of threads must be non-negative. Got: " +
                             std::to_string(num_threads));
        }
        
        std::vector<float> results(n * n);
        
        if (use_parallel) {
            OpenMPConfig config;
            if (num_threads > 0) {
                config.num_threads = num_threads;
            }
            
            tanimoto_many_to_many_parallel_auto(
                views.data(), n,
                views.data(), n,
                results.data(),
                config
            );
        } else {
            tanimoto_many_to_many_auto(
                views.data(), n,
                views.data(), n,
                results.data()
            );
        }
        
        return results_to_numpy_2d(results, n, n);
    } catch (const std::exception& e) {
        // Convert C++ exceptions to Python exceptions
        throw_runtime_error(std::string("Similarity matrix calculation failed: ") + e.what());
    } catch (...) {
        throw_runtime_error("Unknown error in similarity matrix calculation");
    }
}

// Get SIMD level information
std::string py_get_simd_level() {
    SIMDLevel level = get_simd_level();
    return simd_level_to_string(level);
}

// Get OpenMP thread information
int py_get_max_threads() {
    return omp_get_max_threads();
}

PYBIND11_MODULE(_native, m) {
    m.doc() = "High-performance Tanimoto similarity calculator using SIMD and OpenMP";
    
    // Module metadata
    m.attr("__version__") = "1.0.0";
    m.attr("__author__") = "TU Wien, E165-03 Unit";
    
    // SIMD information functions
    m.def("get_simd_level", &py_get_simd_level, "Get detected SIMD level (AVX-512, AVX2, or Scalar)");
    m.def("get_max_threads", &py_get_max_threads, "Get maximum number of OpenMP threads available");
    
    // 1024-bit fingerprint functions
    m.def("tanimoto_1024", &py_tanimoto<1024>,
          "Calculate Tanimoto similarity between two 1024-bit fingerprints",
          py::arg("fp1"), py::arg("fp2"),
          py::call_guard<py::gil_scoped_release>());
    
    m.def("one_to_many_1024", &py_one_to_many<1024>,
          "Calculate Tanimoto similarity between one query and many database fingerprints (1024-bit)",
          py::arg("query"), py::arg("database"),
          py::arg("use_parallel") = true,
          py::arg("num_threads") = 0,
          py::call_guard<py::gil_scoped_release>());
    
    m.def("many_to_many_1024", &py_many_to_many<1024>,
          "Calculate Tanimoto similarity matrix between two sets of fingerprints (1024-bit)",
          py::arg("fingerprints1"), py::arg("fingerprints2"),
          py::arg("use_parallel") = true,
          py::arg("num_threads") = 0,
          py::call_guard<py::gil_scoped_release>());
    
    m.def("similarity_matrix_1024", &py_similarity_matrix<1024>,
          "Calculate self-similarity matrix for a set of fingerprints (1024-bit)",
          py::arg("fingerprints"),
          py::arg("use_parallel") = true,
          py::arg("num_threads") = 0,
          py::call_guard<py::gil_scoped_release>());
    
    // 2048-bit fingerprint functions
    m.def("tanimoto_2048", &py_tanimoto<2048>,
          "Calculate Tanimoto similarity between two 2048-bit fingerprints",
          py::arg("fp1"), py::arg("fp2"),
          py::call_guard<py::gil_scoped_release>());
    
    m.def("one_to_many_2048", &py_one_to_many<2048>,
          "Calculate Tanimoto similarity between one query and many database fingerprints (2048-bit)",
          py::arg("query"), py::arg("database"),
          py::arg("use_parallel") = true,
          py::arg("num_threads") = 0,
          py::call_guard<py::gil_scoped_release>());
    
    m.def("many_to_many_2048", &py_many_to_many<2048>,
          "Calculate Tanimoto similarity matrix between two sets of fingerprints (2048-bit)",
          py::arg("fingerprints1"), py::arg("fingerprints2"),
          py::arg("use_parallel") = true,
          py::arg("num_threads") = 0,
          py::call_guard<py::gil_scoped_release>());
    
    m.def("similarity_matrix_2048", &py_similarity_matrix<2048>,
          "Calculate self-similarity matrix for a set of fingerprints (2048-bit)",
          py::arg("fingerprints"),
          py::arg("use_parallel") = true,
          py::arg("num_threads") = 0,
          py::call_guard<py::gil_scoped_release>());
    
    // Performance tuning functions
    m.def("set_num_threads", [](int num_threads) {
        if (num_threads > 0) {
            omp_set_num_threads(num_threads);
        }
    }, "Set number of OpenMP threads to use", py::arg("num_threads"));
    
    // Utility functions
    m.def("get_fingerprint_size_1024", []() { return FINGERPRINT_1024_BYTES; },
          "Get byte size of 1024-bit fingerprints");
    
    m.def("get_fingerprint_size_2048", []() { return FINGERPRINT_2048_BYTES; },
          "Get byte size of 2048-bit fingerprints");
    
    // Error handling
    m.def("check_alignment", [](py::array_t<uint8_t> array) -> bool {
        auto buf = array.request();
        void* ptr = buf.ptr;
        size_t alignment = 64; // AVX-512 alignment
        
        return (reinterpret_cast<uintptr_t>(ptr) & (alignment - 1)) == 0;
    }, "Check if array memory is properly aligned for SIMD operations", py::arg("array"));
    
    // Add some constants
    m.attr("FINGERPRINT_1024_BITS") = 1024;
    m.attr("FINGERPRINT_1024_BYTES") = FINGERPRINT_1024_BYTES;
    m.attr("FINGERPRINT_2048_BITS") = 2048;
    m.attr("FINGERPRINT_2048_BYTES") = FINGERPRINT_2048_BYTES;
    
    // Performance hints
    m.def("performance_hint", []() -> std::string {
        SIMDLevel level = get_simd_level();
        std::string hint = "Detected SIMD level: " + std::string(simd_level_to_string(level)) + "\n";
        hint += "Available threads: " + std::to_string(omp_get_max_threads()) + "\n";
        hint += "For best performance:\n";
        hint += "1. Use aligned memory (64-byte boundaries)\n";
        hint += "2. Enable parallel processing for large datasets\n";
        hint += "3. Use batch operations instead of individual comparisons\n";
        return hint;
    }, "Get performance optimization hints");
}