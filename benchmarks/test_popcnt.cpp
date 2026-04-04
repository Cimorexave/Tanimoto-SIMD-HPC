#include <iostream>
#include <cstdint>
#include "include/tanimoto/tanimoto.hpp"

using namespace tanimoto;

int main() {
    std::cout << "Testing POPCNT implementation\n";
    
    // Test known values
    struct TestCase {
        uint64_t input;
        int expected;
    };
    
    TestCase test_cases[] = {
        {0x0, 0},
        {0x1, 1},
        {0x3, 2},
        {0x7, 3},
        {0xF, 4},
        {0xFF, 8},
        {0xFFF, 12},
        {0xFFFF, 16},
        {0xFFFFFFFF, 32},
        {0xFFFFFFFFFFFFFFFF, 64},
        {0xAAAAAAAAAAAAAAAA, 32}, // alternating bits
        {0x5555555555555555, 32}, // alternating bits
    };
    
    bool all_passed = true;
    for (const auto& tc : test_cases) {
        uint64_t result = popcnt_u64(tc.input);
        if (result != static_cast<uint64_t>(tc.expected)) {
            std::cout << "FAIL: popcnt_u64(0x" << std::hex << tc.input 
                      << ") = " << std::dec << result 
                      << ", expected " << tc.expected << "\n";
            all_passed = false;
        } else {
            std::cout << "OK: popcnt_u64(0x" << std::hex << tc.input 
                      << ") = " << std::dec << result << "\n";
        }
    }
    
    // Test popcnt_array
    uint64_t test_array[] = {0xFF, 0xFF00, 0xFF0000, 0xFF000000};
    uint64_t array_result = popcnt_array(test_array, 4);
    uint64_t expected_array = 8 + 8 + 8 + 8; // 32
    if (array_result != expected_array) {
        std::cout << "FAIL: popcnt_array = " << array_result 
                  << ", expected " << expected_array << "\n";
        all_passed = false;
    } else {
        std::cout << "OK: popcnt_array = " << array_result << "\n";
    }
    
    if (all_passed) {
        std::cout << "\nAll tests passed!\n";
        return 0;
    } else {
        std::cout << "\nSome tests failed!\n";
        return 1;
    }
}