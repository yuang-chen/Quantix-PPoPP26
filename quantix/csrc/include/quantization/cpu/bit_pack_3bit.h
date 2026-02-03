#include <cassert>
#include <cstddef>
#include <cstdio>
#include <vector>

// Input:  31 30 29 28, 27 26 25 24, 23 22 21 20, 19 18 17 16, 15 14 13 12, 11 10 09 08, 07 06 05 04, 03 02 01 00
// Output: 29 28 21 20, 13 12 5 4, 25 24 17 16, 9 8 1 0, 31 30 23 22, 15 14 7 6, 27 26 19 18, 11 10 3 2
// Input:  31 30 29 28, 27 26 25 24, 23 22 21 20, 19 18 17 16, 15 14 13 12, 11 10 09 08, 07 06 05 04, 03 02 01 00
// Output: 30 26 22 18, 14 10 06 02, 28 24 20 16, 12 08 04 00, 31 27 23 19, 15 11 07 03, 29 25 21 17, 13 09 05 01
void BitInterleaving_1_bit(unsigned char* PTR_4Bytes)
{
    unsigned int* PTR_UINT = reinterpret_cast<unsigned int*>(PTR_4Bytes);
    unsigned int  input    = *PTR_UINT;
    unsigned int  output   = 0;

    // Maps input bits to output according to pattern in comments
    // Create lookup tables for output bit positions
    static const int byte3_map[] = {30, 26, 22, 18, 14, 10, 6, 2};  // Output bits 31-24
    static const int byte2_map[] = {28, 24, 20, 16, 12, 8, 4, 0};   // Output bits 23-16
    static const int byte1_map[] = {31, 27, 23, 19, 15, 11, 7, 3};  // Output bits 15-8
    static const int byte0_map[] = {29, 25, 21, 17, 13, 9, 5, 1};   // Output bits 7-0

    // Process each byte of output
    for (int i = 0; i < 8; i++) {
        output |= ((input >> byte3_map[i]) & 1) << (31 - i);  // Byte 3 (bits 31-24)
        output |= ((input >> byte2_map[i]) & 1) << (23 - i);  // Byte 2 (bits 23-16)
        output |= ((input >> byte1_map[i]) & 1) << (15 - i);  // Byte 1 (bits 15-8)
        output |= ((input >> byte0_map[i]) & 1) << (7 - i);   // Byte 0 (bits 7-0)
    }

    *PTR_UINT = output;
}
// Implementation of 2-bit interleaving function
void BitInterleaving_2_bit(unsigned char* PTR_4Bytes)
{
    unsigned int* PTR_UINT = reinterpret_cast<unsigned int*>(PTR_4Bytes);
    unsigned int  input    = *PTR_UINT;
    unsigned int  output   = 0;

    // Maps input bits to output according to pattern in comments
    // Create lookup tables for output bit positions
    // Based on the pattern:
    static const int byte3_map[] = {29, 28, 21, 20, 13, 12, 5, 4};  // Output bits 31-24
    static const int byte2_map[] = {25, 24, 17, 16, 9, 8, 1, 0};    // Output bits 23-16
    static const int byte1_map[] = {31, 30, 23, 22, 15, 14, 7, 6};  // Output bits 15-8
    static const int byte0_map[] = {27, 26, 19, 18, 11, 10, 3, 2};  // Output bits 7-0

    // Process each byte of output
    for (int i = 0; i < 8; i++) {
        output |= ((input >> byte3_map[i]) & 1) << (31 - i);  // Byte 3 (bits 31-24)
        output |= ((input >> byte2_map[i]) & 1) << (23 - i);  // Byte 2 (bits 23-16)
        output |= ((input >> byte1_map[i]) & 1) << (15 - i);  // Byte 1 (bits 15-8)
        output |= ((input >> byte0_map[i]) & 1) << (7 - i);   // Byte 0 (bits 7-0)
    }

    *PTR_UINT = output;
}

// Implementation of 2-bit interleaving function
void BitInterleaving_2_bit_compact(unsigned char* PTR_4Bytes)
{
    unsigned int* PTR_UINT = reinterpret_cast<unsigned int*>(PTR_4Bytes);
    unsigned int  input    = *PTR_UINT;
    unsigned int  output   = 0;

    // Maps input bits to output according to pattern in comments
    // Create lookup tables for output bit positions
    // Based on the pattern:
    // Maps input bits to output according to the new pattern
    // Based on the pattern:
    // bitwidth = 1
    // static const int row1 byte3_map1[] = {30, 26, 22, 18, 14, 10, 6, 2};  // Output bits 31-24
    // static const int row0 byte2_map1[] = {28, 24, 20, 16, 12, 8, 4, 0};   // Output bits 23-16
    // static const int row4 byte1_map1[] = {31, 27, 23, 19, 15, 11, 7, 3};  // Output bits 15-8
    // static const int row3 byte0_map1[] = {29, 25, 21, 17, 13, 9, 5, 1};   // Output bits 7-0
    // bitwidth = 2
    // static const int byte3_map[] = {29, 28, 21, 20, 13, 12, 5, 4};  // Output bits 31-24
    // static const int byte2_map[] = {25, 24, 17, 16, 9, 8, 1, 0};    // Output bits 23-16
    // static const int byte1_map[] = {31, 30, 23, 22, 15, 14, 7, 6};  // Output bits 15-8
    // static const int byte0_map[] = {27, 26, 19, 18, 11, 10, 3, 2};  // Output bits 7-0

    // Compact 1-bit maps
    // Maps input bits to output according to the new pattern
    //  static const int byte3_map[] = {31, 29, 23, 21, 15, 13, 7, 5};
    //  static const int byte2_map[] = {30, 28, 22, 20, 14, 12, 6, 4};
    //  static const int byte1_map[] = {27, 25, 19, 17, 11, 9, 3, 1};
    //  static const int byte0_map[] = {26, 24, 18, 16, 10, 8, 2, 0};

    // Compact 2-bit Maps
    static const int byte3_map[] = {31, 30, 27, 26, 15, 14, 11, 10};
    static const int byte2_map[] = {29, 28, 25, 24, 13, 12, 9, 8};
    static const int byte1_map[] = {23, 22, 19, 18, 7, 6, 3, 2};
    static const int byte0_map[] = {21, 20, 17, 16, 5, 4, 1, 0};

    // Process each byte of output
    for (int i = 0; i < 8; i++) {
        output |= ((input >> byte3_map[i]) & 1) << (31 - i);  // Byte 3 (bits 31-24)
        output |= ((input >> byte2_map[i]) & 1) << (23 - i);  // Byte 2 (bits 23-16)
        output |= ((input >> byte1_map[i]) & 1) << (15 - i);  // Byte 1 (bits 15-8)
        output |= ((input >> byte0_map[i]) & 1) << (7 - i);   // Byte 0 (bits 7-0)
    }

    *PTR_UINT = output;
}

void BitInterleaving_1_bit_compact(unsigned char* PTR_4Bytes)
{
    unsigned int* PTR_UINT = reinterpret_cast<unsigned int*>(PTR_4Bytes);
    unsigned int  input    = *PTR_UINT;
    unsigned int  output   = 0;

    // Maps input bits to output according to the new pattern
    static const int byte3_map[] = {31, 29, 23, 21, 15, 13, 7, 5};
    static const int byte2_map[] = {30, 28, 22, 20, 14, 12, 6, 4};
    static const int byte1_map[] = {27, 25, 19, 17, 11, 9, 3, 1};
    static const int byte0_map[] = {26, 24, 18, 16, 10, 8, 2, 0};

    // Process each byte of output
    for (int i = 0; i < 8; i++) {
        output |= ((input >> byte3_map[i]) & 1) << (31 - i);  // Byte 3 (bits 31-24)
        output |= ((input >> byte2_map[i]) & 1) << (23 - i);  // Byte 2 (bits 23-16)
        output |= ((input >> byte1_map[i]) & 1) << (15 - i);  // Byte 1 (bits 15-8)
        output |= ((input >> byte0_map[i]) & 1) << (7 - i);   // Byte 0 (bits 7-0)
    }
}

void printBits(unsigned int num)
{
    for (int i = 31; i >= 0; i--) {
        printf("%d", (num >> i) & 1);
        if (i % 8 == 0)
            printf(" ");
    }
    printf("\n");
}

// bool testBitInterleaving1bit(unsigned int test_val)
// {
//     unsigned char buffer1[4] = {0}, buffer2[4] = {0}, buffer3[4] = {0};

//     *reinterpret_cast<unsigned int*>(buffer1) = test_val;
//     *reinterpret_cast<unsigned int*>(buffer2) = test_val;
//     *reinterpret_cast<unsigned int*>(buffer3) = test_val;

//     BitInterleaving_1_bit(buffer1);
//     BitInterleaving_x_bit<1>(buffer3);

//     unsigned int result1 = *reinterpret_cast<unsigned int*>(buffer1);
//     unsigned int result3 = *reinterpret_cast<unsigned int*>(buffer3);

//     printf("Input: 0x%08X\n", test_val);
//     printf("1-bit: 0x%08X,  X-bit<1>: 0x%08X\n", result1, result3);

//     return (result1 == result3);
// }

// bool testBitInterleaving2bit(unsigned int test_val)
// {
//     unsigned char buffer1[4] = {0}, buffer2[4] = {0};

//     *reinterpret_cast<unsigned int*>(buffer1) = test_val;
//     *reinterpret_cast<unsigned int*>(buffer2) = test_val;

//     BitInterleaving_2_bit(buffer1);
//     BitInterleaving_x_bit<2>(buffer2);

//     unsigned int result1 = *reinterpret_cast<unsigned int*>(buffer1);
//     unsigned int result2 = *reinterpret_cast<unsigned int*>(buffer2);

//     printf("Input: 0x%08X\n", test_val);
//     printf("2-bit: 0x%08X,  X-bit<2>: 0x%08X\n", result1, result2);

//     printf("Input binary: ");
//     printBits(test_val);
//     // Print binary representation for detailed comparison
//     printf("2-bit binary: ");
//     printBits(result1);
//     printf("X-bit binary: ");
//     printBits(result2);

//     return (result1 == result2);
// }
// int main()
// {
//     std::vector<unsigned int> test_cases = {0x00000001,
//                                             0x00000003,
//                                             0x0000000c,
//                                             0x00000030,
//                                             0x000000c0,
//                                             0x00000300,
//                                             0x00000c00,
//                                             0x00003000,
//                                             0x0000c000,
//                                             0x00030000,
//                                             0x000c0000,
//                                             0x00300000,
//                                             0x00c00000,
//                                             0x03000000,
//                                             0x0c000000,
//                                             0x30000000,
//                                             0xc0000000};

//     int failures = 0;
//     for (auto test_val : test_cases) {
//         if (!testBitInterleaving2bit(test_val)) {
//             failures++;
//             printf("FAILED: Mismatch for input 0x%08X\n\n", test_val);
//         }
//         else {
//             printf("PASSED\n\n");
//         }
//     }

//     printf("Summary: %d tests, %d failures\n", (int)test_cases.size(), failures);
//     return failures > 0 ? 1 : 0;
// }
