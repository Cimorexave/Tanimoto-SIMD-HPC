#include <gtest/gtest.h>
#include "tanimoto/tanimoto.hpp"
#include "tanimoto/simd_kernels.hpp"
#include "tanimoto/parallel.hpp"
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <random>
#include <vector>

using namespace tanimoto;

// Test fixture for SIMD tests
class SIMDTest : public ::testing::Test {
protected:
    void SetUp() override {
        rng.seed(42);
        generate_test_fingerprints();
    }
    
    void TearDown() override {
        // Clean up
        for (auto ptr : allocated_ptrs) {
            aligned_free(ptr);
        }
    }
    
    void generate_test_fingerprints() {
        // Generate random fingerprints for testing
        std::uniform_int_distribution<uint64_t> dist(0, UINT64_MAX);
        
        // Create aligned memory for test fingerprints
        for (int i = 0; i < 10; ++i) {
            uint64_t* fp1024 = static_cast<uint64_t*>(aligned_alloc(64, FINGERPRINT_1024_BYTES));
            uint64_t* fp2048 = static_cast<uint64_t*>(aligned_alloc(64, FINGERPRINT_2048_BYTES));
            
            ASSERT_NE(fp1024, nullptr);
            ASSERT_NE(fp2048, nullptr);
            
            // Fill with random data
            for (size_t j = 0; j < FINGERPRINT_1024_WORDS; ++j) {
                fp1024[j] = dist(rng);
            }
            for (size_t j = 0; j < FINGERPRINT_2048_WORDS; ++j) {
                fp2048[j] = dist(rng);
            }
            
            fingerprints_1024.push_back(FingerprintView<1024>(fp1024));
            fingerprints_2048.push_back(FingerprintView<2048>(fp2048));
            
            allocated_ptrs.push_back(fp1024);
            allocated_ptrs.push_back(fp2048);
        }
    }
    
    // Helper to compare floating point values with tolerance
    bool float_equal(float a, float b, float epsilon = 1e-6) {
        return std::abs(a - b) <= epsilon;
    }
    
    std::mt19937_64 rng;
    std::vector<FingerprintView<1024>> fingerprints_1024;
    std::vector<FingerprintView<2048>> fingerprints_2048;
    std::vector<void*> allocated_ptrs;
};

// Test that SIMD implementations match scalar reference for 1024-bit fingerprints
TEST_F(SIMDTest, AVX2MatchesScalar1024) {
    if (detect_simd_level() == SIMDLevel::SCALAR) {
        GTEST_SKIP() << "AVX2 not available on this system";
    }
    
    for (size_t i = 0; i < fingerprints_1024.size(); ++i) {
        for (size_t j = 0; j < fingerprints_1024.size(); ++j) {
            float scalar_result = tanimoto_scalar(fingerprints_1024[i], fingerprints_1024[j]);
            float avx2_result = tanimoto_avx2(fingerprints_1024[i], fingerprints_1024[j]);
            
            EXPECT_TRUE(float_equal(scalar_result, avx2_result, 1e-5))
                << "Mismatch at (" << i << ", " << j << "): "
                << "scalar=" << scalar_result << ", avx2=" << avx2_result;
        }
    }
}

// Test that SIMD implementations match scalar reference for 2048-bit fingerprints
TEST_F(SIMDTest, AVX2MatchesScalar2048) {
    if (detect_simd_level() == SIMDLevel::SCALAR) {
        GTEST_SKIP() << "AVX2 not available on this system";
    }
    
    for (size_t i = 0; i < fingerprints_2048.size(); ++i) {
        for (size_t j = 0; j < fingerprints_2048.size(); ++j) {
            float scalar_result = tanimoto_scalar(fingerprints_2048[i], fingerprints_2048[j]);
            float avx2_result = tanimoto_avx2(fingerprints_2048[i], fingerprints_2048[j]);
            
            EXPECT_TRUE(float_equal(scalar_result, avx2_result, 1e-5))
                << "Mismatch at (" << i << ", " << j << "): "
                << "scalar=" << scalar_result << ", avx2=" << avx2_result;
        }
    }
}

// Test SIMD dispatch mechanism
TEST_F(SIMDTest, SIMDDispatch) {
    SIMDLevel level = detect_simd_level();
    
    // Test that auto-dispatch works
    for (size_t i = 0; i < std::min(fingerprints_1024.size(), size_t(3)); ++i) {
        for (size_t j = 0; j < std::min(fingerprints_1024.size(), size_t(3)); ++j) {
            float scalar_result = tanimoto_scalar(fingerprints_1024[i], fingerprints_1024[j]);
            float auto_result = tanimoto_auto(fingerprints_1024[i], fingerprints_1024[j]);
            
            EXPECT_TRUE(float_equal(scalar_result, auto_result, 1e-5))
                << "Auto-dispatch mismatch at (" << i << ", " << j << "): "
                << "scalar=" << scalar_result << ", auto=" << auto_result;
        }
    }
    
    // Test explicit SIMD level selection
    float scalar_result = tanimoto_scalar(fingerprints_1024[0], fingerprints_1024[1]);
    float simd_result = tanimoto_simd(fingerprints_1024[0], fingerprints_1024[1], level);
    
    EXPECT_TRUE(float_equal(scalar_result, simd_result, 1e-5))
        << "Explicit SIMD mismatch: scalar=" << scalar_result 
        << ", simd=" << simd_result << ", level=" << static_cast<int>(level);
}

// Test batch operations with SIMD
TEST_F(SIMDTest, BatchOperations1024) {
    if (fingerprints_1024.size() < 5) {
        GTEST_SKIP() << "Not enough test fingerprints";
    }
    
    // Test one-to-many
    const size_t num_db = 5;
    std::vector<float> scalar_results(num_db);
    std::vector<float> simd_results(num_db);
    
    tanimoto_one_to_many_scalar(
        fingerprints_1024[0],
        &fingerprints_1024[1],
        num_db,
        scalar_results.data()
    );
    
    tanimoto_one_to_many_simd<1024, SIMDLevel::AVX2>(
        fingerprints_1024[0],
        &fingerprints_1024[1],
        num_db,
        simd_results.data()
    );
    
    for (size_t i = 0; i < num_db; ++i) {
        EXPECT_TRUE(float_equal(scalar_results[i], simd_results[i], 1e-5))
            << "Batch one-to-many mismatch at " << i << ": "
            << "scalar=" << scalar_results[i] << ", simd=" << simd_results[i];
    }
}

// Test edge cases with SIMD
TEST_F(SIMDTest, EdgeCases) {
    // Test with all zeros
    uint64_t zero_data_1024[FINGERPRINT_1024_WORDS] = {0};
    uint64_t ones_data_1024[FINGERPRINT_1024_WORDS];
    std::fill(ones_data_1024, ones_data_1024 + FINGERPRINT_1024_WORDS, UINT64_MAX);
    
    FingerprintView<1024> zero_fp(zero_data_1024);
    FingerprintView<1024> ones_fp(ones_data_1024);
    
    // Zero with zero should be 1.0
    float zero_scalar = tanimoto_scalar(zero_fp, zero_fp);
    float zero_simd = tanimoto_auto(zero_fp, zero_fp);
    EXPECT_NEAR(zero_scalar, 1.0f, 1e-6);
    EXPECT_NEAR(zero_simd, 1.0f, 1e-6);
    EXPECT_TRUE(float_equal(zero_scalar, zero_simd, 1e-6));
    
    // Ones with ones should be 1.0
    float ones_scalar = tanimoto_scalar(ones_fp, ones_fp);
    float ones_simd = tanimoto_auto(ones_fp, ones_fp);
    EXPECT_NEAR(ones_scalar, 1.0f, 1e-6);
    EXPECT_NEAR(ones_simd, 1.0f, 1e-6);
    EXPECT_TRUE(float_equal(ones_scalar, ones_simd, 1e-6));
    
    // Zero with ones should be 0.0 (unless both are zero, which they're not)
    float mixed_scalar = tanimoto_scalar(zero_fp, ones_fp);
    float mixed_simd = tanimoto_auto(zero_fp, ones_fp);
    EXPECT_NEAR(mixed_scalar, 0.0f, 1e-6);
    EXPECT_NEAR(mixed_simd, 0.0f, 1e-6);
    EXPECT_TRUE(float_equal(mixed_scalar, mixed_simd, 1e-6));
}

// Test SIMD level detection
TEST_F(SIMDTest, SIMDLevelDetection) {
    SIMDLevel level = detect_simd_level();
    
    // Level should be one of the valid values
    EXPECT_TRUE(level == SIMDLevel::SCALAR || 
                level == SIMDLevel::AVX2 || 
                level == SIMDLevel::AVX512);
    
    // Test string conversion
    const char* level_str = simd_level_to_string(level);
    EXPECT_NE(level_str, nullptr);
    EXPECT_STRNE(level_str, "Unknown");
}

// Test that results are in valid range [0, 1]
TEST_F(SIMDTest, ResultRange) {
    for (size_t i = 0; i < fingerprints_1024.size(); ++i) {
        for (size_t j = 0; j < fingerprints_1024.size(); ++j) {
            float result = tanimoto_auto(fingerprints_1024[i], fingerprints_1024[j]);
            
            EXPECT_GE(result, 0.0f) << "Result negative at (" << i << ", " << j << ")";
            EXPECT_LE(result, 1.0f) << "Result > 1 at (" << i << ", " << j << ")";
            
            // Additional check: result should be exactly 1.0 for identical fingerprints
            if (i == j) {
                EXPECT_NEAR(result, 1.0f, 1e-6) 
                    << "Self-similarity not 1.0 at index " << i;
            }
        }
    }
}

// Test with specific patterns that might trigger edge cases in SIMD code
TEST_F(SIMDTest, SpecificPatterns) {
    // Create fingerprints with specific patterns
    uint64_t pattern1[FINGERPRINT_1024_WORDS];
    uint64_t pattern2[FINGERPRINT_1024_WORDS];
    
    // Pattern 1: alternating bits within each 64-bit word
    for (size_t i = 0; i < FINGERPRINT_1024_WORDS; ++i) {
        pattern1[i] = 0xAAAAAAAAAAAAAAAA;  // 1010... pattern
        pattern2[i] = 0x5555555555555555;  // 0101... pattern (complement)
    }
    
    FingerprintView<1024> fp1(pattern1);
    FingerprintView<1024> fp2(pattern2);
    
    // These should have zero intersection (complementary patterns)
    float scalar_result = tanimoto_scalar(fp1, fp2);
    float simd_result = tanimoto_auto(fp1, fp2);
    
    EXPECT_NEAR(scalar_result, 0.0f, 1e-6);
    EXPECT_NEAR(simd_result, 0.0f, 1e-6);
    EXPECT_TRUE(float_equal(scalar_result, simd_result, 1e-6));
    
    // Pattern 3: all ones in first half, zeros in second
    uint64_t pattern3[FINGERPRINT_1024_WORDS];
    uint64_t pattern4[FINGERPRINT_1024_WORDS];
    
    for (size_t i = 0; i < FINGERPRINT_1024_WORDS; ++i) {
        if (i < FINGERPRINT_1024_WORDS / 2) {
            pattern3[i] = UINT64_MAX;
            pattern4[i] = UINT64_MAX;
        } else {
            pattern3[i] = 0;
            pattern4[i] = UINT64_MAX;
        }
    }
    
    FingerprintView<1024> fp3(pattern3);
    FingerprintView<1024> fp4(pattern4);
    
    scalar_result = tanimoto_scalar(fp3, fp4);
    simd_result = tanimoto_auto(fp3, fp4);
    
    // Intersection = 8 words * 64 bits = 512 bits
    // Union = 16 words * 64 bits = 1024 bits (fp4 has all bits set)
    // Similarity = 512 / 1024 = 0.5
    EXPECT_NEAR(scalar_result, 0.5f, 1e-6);
    EXPECT_NEAR(simd_result, 0.5f, 1e-6);
    EXPECT_TRUE(float_equal(scalar_result, simd_result, 1e-6));
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    
    // Print SIMD level for debugging
    SIMDLevel level = detect_simd_level();
    std::cout << "Detected SIMD level: " << simd_level_to_string(level) << std::endl;
    
    return RUN_ALL_TESTS();
}