#include <gtest/gtest.h>
#include "tanimoto/tanimoto.hpp"
#include "tanimoto/memory.hpp"
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <random>

using namespace tanimoto;

// Test fixture for Tanimoto tests
class TanimotoTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Initialize random number generator
        rng.seed(42);
        
        // Create test fingerprints
        generate_test_fingerprints();
    }
    
    void TearDown() override {
        // Clean up allocated memory
        if (fp1_1024_data) aligned_free(fp1_1024_data);
        if (fp2_1024_data) aligned_free(fp2_1024_data);
        if (fp1_2048_data) aligned_free(fp1_2048_data);
        if (fp2_2048_data) aligned_free(fp2_2048_data);
    }
    
    void generate_test_fingerprints() {
        // Allocate aligned memory for test fingerprints
        fp1_1024_data = static_cast<uint64_t*>(aligned_alloc(64, FINGERPRINT_1024_BYTES));
        fp2_1024_data = static_cast<uint64_t*>(aligned_alloc(64, FINGERPRINT_1024_BYTES));
        fp1_2048_data = static_cast<uint64_t*>(aligned_alloc(64, FINGERPRINT_2048_BYTES));
        fp2_2048_data = static_cast<uint64_t*>(aligned_alloc(64, FINGERPRINT_2048_BYTES));
        
        ASSERT_NE(fp1_1024_data, nullptr);
        ASSERT_NE(fp2_1024_data, nullptr);
        ASSERT_NE(fp1_2048_data, nullptr);
        ASSERT_NE(fp2_2048_data, nullptr);
        
        // Generate random fingerprints
        std::uniform_int_distribution<uint64_t> dist(0, UINT64_MAX);
        
        for (size_t i = 0; i < FINGERPRINT_1024_WORDS; ++i) {
            fp1_1024_data[i] = dist(rng);
            fp2_1024_data[i] = dist(rng);
        }
        
        for (size_t i = 0; i < FINGERPRINT_2048_WORDS; ++i) {
            fp1_2048_data[i] = dist(rng);
            fp2_2048_data[i] = dist(rng);
        }
        
        // Create fingerprint views
        fp1_1024 = FingerprintView<1024>(fp1_1024_data);
        fp2_1024 = FingerprintView<1024>(fp2_1024_data);
        fp1_2048 = FingerprintView<2048>(fp1_2048_data);
        fp2_2048 = FingerprintView<2048>(fp2_2048_data);
    }
    
    // Helper function to calculate Tanimoto similarity manually
    float calculate_manual_tanimoto(const uint64_t* fp1, const uint64_t* fp2, size_t num_words) {
        uint64_t intersection = 0;
        uint64_t union_cnt = 0;
        
        for (size_t i = 0; i < num_words; ++i) {
            uint64_t a = fp1[i];
            uint64_t b = fp2[i];
            uint64_t and_val = a & b;
            uint64_t or_val = a | b;
            
            intersection += popcnt_u64(and_val);
            union_cnt += popcnt_u64(or_val);
        }
        
        if (union_cnt == 0) {
            return 1.0f;
        }
        
        return static_cast<float>(intersection) / static_cast<float>(union_cnt);
    }
    
    std::mt19937_64 rng;
    uint64_t* fp1_1024_data = nullptr;
    uint64_t* fp2_1024_data = nullptr;
    uint64_t* fp1_2048_data = nullptr;
    uint64_t* fp2_2048_data = nullptr;
    
    FingerprintView<1024> fp1_1024{nullptr};
    FingerprintView<1024> fp2_1024{nullptr};
    FingerprintView<2048> fp1_2048{nullptr};
    FingerprintView<2048> fp2_2048{nullptr};
};

// Test basic fingerprint view functionality
TEST_F(TanimotoTest, FingerprintViewBasic) {
    EXPECT_EQ(fp1_1024.num_bits, 1024);
    EXPECT_EQ(fp1_1024.num_bytes, 128);
    EXPECT_EQ(fp1_1024.num_words, 16);
    
    EXPECT_EQ(fp1_2048.num_bits, 2048);
    EXPECT_EQ(fp1_2048.num_bytes, 256);
    EXPECT_EQ(fp1_2048.num_words, 32);
    
    // Test data access
    for (size_t i = 0; i < 16; ++i) {
        EXPECT_EQ(fp1_1024[i], fp1_1024_data[i]);
    }
}

// Test popcount functionality
TEST_F(TanimotoTest, Popcount) {
    // Test popcnt_u64 with known values
    EXPECT_EQ(popcnt_u64(0x0), 0);
    EXPECT_EQ(popcnt_u64(0x1), 1);
    EXPECT_EQ(popcnt_u64(0x3), 2);
    EXPECT_EQ(popcnt_u64(0xF), 4);
    EXPECT_EQ(popcnt_u64(0xFF), 8);
    EXPECT_EQ(popcnt_u64(0xFFFFFFFFFFFFFFFF), 64);
    
    // Test fingerprint popcount
    uint64_t fp1_popcount = fp1_1024.popcount();
    uint64_t manual_popcount = 0;
    for (size_t i = 0; i < 16; ++i) {
        manual_popcount += popcnt_u64(fp1_1024_data[i]);
    }
    EXPECT_EQ(fp1_popcount, manual_popcount);
}

// Test intersection and union counts
TEST_F(TanimotoTest, IntersectionUnionCounts) {
    uint64_t intersection = fp1_1024.intersection_count(fp2_1024);
    uint64_t union_cnt = fp1_1024.union_count(fp2_1024);
    
    // Calculate manually
    uint64_t manual_intersection = 0;
    uint64_t manual_union = 0;
    for (size_t i = 0; i < 16; ++i) {
        uint64_t a = fp1_1024_data[i];
        uint64_t b = fp2_1024_data[i];
        manual_intersection += popcnt_u64(a & b);
        manual_union += popcnt_u64(a | b);
    }
    
    EXPECT_EQ(intersection, manual_intersection);
    EXPECT_EQ(union_cnt, manual_union);
    
    // Verify that intersection <= union
    EXPECT_LE(intersection, union_cnt);
    
    // Verify that intersection <= min(popcount1, popcount2)
    uint64_t popcount1 = fp1_1024.popcount();
    uint64_t popcount2 = fp2_1024.popcount();
    EXPECT_LE(intersection, std::min(popcount1, popcount2));
}

// Test scalar Tanimoto similarity for 1024-bit fingerprints
TEST_F(TanimotoTest, ScalarTanimoto1024) {
    float similarity = tanimoto_scalar(fp1_1024, fp2_1024);
    float manual_similarity = calculate_manual_tanimoto(fp1_1024_data, fp2_1024_data, 16);
    
    EXPECT_NEAR(similarity, manual_similarity, 1e-6);
    
    // Test properties
    EXPECT_GE(similarity, 0.0f);
    EXPECT_LE(similarity, 1.0f);
    
    // Test with identical fingerprints
    float self_similarity = tanimoto_scalar(fp1_1024, fp1_1024);
    EXPECT_NEAR(self_similarity, 1.0f, 1e-6);
    
    // Test with all-zero fingerprints
    uint64_t zero_data[16] = {0};
    FingerprintView<1024> zero_fp(zero_data);
    float zero_similarity = tanimoto_scalar(zero_fp, zero_fp);
    EXPECT_NEAR(zero_similarity, 1.0f, 1e-6);
}

// Test scalar Tanimoto similarity for 2048-bit fingerprints
TEST_F(TanimotoTest, ScalarTanimoto2048) {
    float similarity = tanimoto_scalar(fp1_2048, fp2_2048);
    float manual_similarity = calculate_manual_tanimoto(fp1_2048_data, fp2_2048_data, 32);
    
    EXPECT_NEAR(similarity, manual_similarity, 1e-6);
    
    // Test properties
    EXPECT_GE(similarity, 0.0f);
    EXPECT_LE(similarity, 1.0f);
    
    // Test with identical fingerprints
    float self_similarity = tanimoto_scalar(fp1_2048, fp1_2048);
    EXPECT_NEAR(self_similarity, 1.0f, 1e-6);
}

// Test one-to-many scalar calculation
TEST_F(TanimotoTest, OneToManyScalar1024) {
    const size_t num_fingerprints = 10;
    
    // Create database of fingerprints
    std::vector<uint64_t*> db_data(num_fingerprints);
    std::vector<FingerprintView<1024>> db_fps;
    
    for (size_t i = 0; i < num_fingerprints; ++i) {
        db_data[i] = static_cast<uint64_t*>(aligned_alloc(64, FINGERPRINT_1024_BYTES));
        ASSERT_NE(db_data[i], nullptr);
        
        // Fill with random data
        std::uniform_int_distribution<uint64_t> dist(0, UINT64_MAX);
        for (size_t j = 0; j < 16; ++j) {
            db_data[i][j] = dist(rng);
        }
        
        db_fps.emplace_back(db_data[i]);
    }
    
    // Calculate similarities
    std::vector<float> results(num_fingerprints);
    tanimoto_one_to_many_scalar(fp1_1024, db_fps.data(), num_fingerprints, results.data());
    
    // Verify each result
    for (size_t i = 0; i < num_fingerprints; ++i) {
        float expected = tanimoto_scalar(fp1_1024, db_fps[i]);
        EXPECT_NEAR(results[i], expected, 1e-6);
    }
    
    // Clean up
    for (size_t i = 0; i < num_fingerprints; ++i) {
        aligned_free(db_data[i]);
    }
}

// Test many-to-many scalar calculation
TEST_F(TanimotoTest, ManyToManyScalar1024) {
    const size_t num_fp1 = 3;
    const size_t num_fp2 = 4;
    
    // Create first set of fingerprints
    std::vector<uint64_t*> fp1_data(num_fp1);
    std::vector<FingerprintView<1024>> fp1_fps;
    
    for (size_t i = 0; i < num_fp1; ++i) {
        fp1_data[i] = static_cast<uint64_t*>(aligned_alloc(64, FINGERPRINT_1024_BYTES));
        ASSERT_NE(fp1_data[i], nullptr);
        
        std::uniform_int_distribution<uint64_t> dist(0, UINT64_MAX);
        for (size_t j = 0; j < 16; ++j) {
            fp1_data[i][j] = dist(rng);
        }
        
        fp1_fps.emplace_back(fp1_data[i]);
    }
    
    // Create second set of fingerprints
    std::vector<uint64_t*> fp2_data(num_fp2);
    std::vector<FingerprintView<1024>> fp2_fps;
    
    for (size_t i = 0; i < num_fp2; ++i) {
        fp2_data[i] = static_cast<uint64_t*>(aligned_alloc(64, FINGERPRINT_1024_BYTES));
        ASSERT_NE(fp2_data[i], nullptr);
        
        std::uniform_int_distribution<uint64_t> dist(0, UINT64_MAX);
        for (size_t j = 0; j < 16; ++j) {
            fp2_data[i][j] = dist(rng);
        }
        
        fp2_fps.emplace_back(fp2_data[i]);
    }
    
    // Calculate similarity matrix
    std::vector<float> results(num_fp1 * num_fp2);
    tanimoto_many_to_many_scalar(
        fp1_fps.data(), num_fp1,
        fp2_fps.data(), num_fp2,
        results.data()
    );
    
    // Verify each result
    for (size_t i = 0; i < num_fp1; ++i) {
        for (size_t j = 0; j < num_fp2; ++j) {
            float expected = tanimoto_scalar(fp1_fps[i], fp2_fps[j]);
            EXPECT_NEAR(results[i * num_fp2 + j], expected, 1e-6);
        }
    }
    
    // Clean up
    for (size_t i = 0; i < num_fp1; ++i) {
        aligned_free(fp1_data[i]);
    }
    for (size_t i = 0; i < num_fp2; ++i) {
        aligned_free(fp2_data[i]);
    }
}

// Test memory alignment utilities
TEST_F(TanimotoTest, MemoryAlignment) {
    // Test aligned allocation
    void* ptr = aligned_alloc(64, 1024);
    ASSERT_NE(ptr, nullptr);
    
    // Check alignment
    EXPECT_TRUE(is_aligned(ptr, 64));
    
    // Test with different alignments
    void* ptr32 = aligned_alloc(32, 512);
    ASSERT_NE(ptr32, nullptr);
    EXPECT_TRUE(is_aligned(ptr32, 32));
    
    // Free memory
    aligned_free(ptr);
    aligned_free(ptr32);
}

// Test edge cases
TEST_F(TanimotoTest, EdgeCases) {
    // Test with all ones
    uint64_t ones_data[16];
    std::fill(ones_data, ones_data + 16, UINT64_MAX);
    FingerprintView<1024> ones_fp(ones_data);
    
    float similarity = tanimoto_scalar(ones_fp, ones_fp);
    EXPECT_NEAR(similarity, 1.0f, 1e-6);
    
    // Test with complementary fingerprints (no intersection)
    uint64_t alt_data[16];
    for (size_t i = 0; i < 16; ++i) {
        alt_data[i] = i % 2 == 0 ? UINT64_MAX : 0;
    }
    FingerprintView<1024> alt_fp(alt_data);
    
    // Create complementary fingerprint
    uint64_t comp_data[16];
    for (size_t i = 0; i < 16; ++i) {
        comp_data[i] = i % 2 == 0 ? 0 : UINT64_MAX;
    }
    FingerprintView<1024> comp_fp(comp_data);
    
    similarity = tanimoto_scalar(alt_fp, comp_fp);
    EXPECT_NEAR(similarity, 0.0f, 1e-6);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}