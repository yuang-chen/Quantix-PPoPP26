#include <cassert>
#include <cstddef>
#include <cstdio>
#include <vector>

// the 4-byte input is reversed previously byte-wisely
template<int BIT_WIDTH>
void BitInterleaving_x_bit(unsigned char* PTR_4Bytes)
{
    unsigned int* PTR_UINT = reinterpret_cast<unsigned int*>(PTR_4Bytes);
    unsigned int  input    = *PTR_UINT;
    //
    int* order = NULL;
    // clang-format off
    // For 1-bit width: Reorders 32 individual bits with pre-defined order
    // Input:  [31][30][29][28][27]...[3][2][1][0], MSB -> LSB

     
     int order_1bit[32] = {2,6,10,14,18,22,26,30,
                          4,8,12,16,20,24,28,32,
                          1,5,9, 13,17,21,25,29,
                          3,7,11,15,19,23,27,31};  // pre-defined order for bit-interleaving in FP6-LLM

     // For 2-bit width: Reorders 16 2-bit segments with pre-defined order
    // Input:  [32][31][30][29][28][27]...[3][2][1], MSB -> LSB
    // Output: 
    //[29, 28, 21, 20, 13, 12, 5, 4] byte 3
    //[25, 24, 17, 16, 9, 8, 1, 0]   byte 2
    //[31, 30, 23, 22, 15, 14, 7, 6]      byte 1
    //[27, 26, 19, 18, 11, 10, 3, 2]      byte 0


     int order_2bit[16] = {2,6,10,14,4,8,12,16,1,5,9,13,3,7,11,15};  // pre-defined order for bit-interleaving in FP6-LLM
  
    // For 4-bit width: Reorders 8 4-bit segments with pre-defined order

    // Original positions (4-bit segments):
    // [Byte 3]    [Byte 2]    [Byte 1]    [Byte 0]
    // 1  2        3  4        5  6        7  8

    // After shifts and reordering:
    // [New Byte 3] [New Byte 2] [New Byte 1] [New Byte 0]
    // 2  6         4  8         1  5         3  7
    // Byte 3: 2,6  (even positions from first half)
    // Byte 2: 4,8  (even positions from second half)
    // Byte 1: 1,5  (odd positions from first half)
    // Byte 0: 3,7  (odd positions from second half)
    
     int order_4bit[8] = {2,6,4,8,1,5,3,7};  // pre-defined order for bit-interleaving in FP6-LLM

    // clang-format on
    // Select appropriate ordering based on bit width
    if (BIT_WIDTH == 1)
        order = order_1bit;
    if (BIT_WIDTH == 2)
        order = order_2bit;
    if (BIT_WIDTH == 4)
        order = order_4bit;
    assert(order);  // Ensure valid bit width was provided

    // Create bit mask for extracting segments
    // Start with 0x80000000 (1 followed by 31 zeros)
    int mask = 0x80000000;
    assert(BIT_WIDTH >= 1);
    mask = mask >> (BIT_WIDTH - 1);
    // Right shift by (BIT_WIDTH-1) to create appropriate width mask
    // For BIT_WIDTH = 1: mask = 0x80000000 (10000000 00000000 00000000 00000000)
    // For BIT_WIDTH = 2: mask = 0xC0000000 (11000000 00000000 00000000 00000000)
    // For BIT_WIDTH = 4: mask = 0xF0000000 (11110000 00000000 00000000 00000000)

    // Perform bit interleaving
    // example with BIT_WIDTH=4:
    // i=0: order[0]=2  → LEFT_SHIFT = 4 * (2-1) = 4  * 1 = 4
    // i=1: order[1]=6  → LEFT_SHIFT = 4 * (6-1) = 4  * 5 = 20
    // i=2: order[2]=4  → LEFT_SHIFT = 4 * (4-1) = 4  * 3 = 12
    // i=3: order[3]=8  → LEFT_SHIFT = 4 * (8-1) = 4  * 7 = 28
    // i=4: order[4]=1  → LEFT_SHIFT = 4 * (1-1) = 4  * 0 = 0
    // i=5: order[5]=5  → LEFT_SHIFT = 4 * (5-1) = 4  * 4 = 16
    // i=6: order[6]=3  → LEFT_SHIFT = 4 * (3-1) = 4  * 2 = 8
    // i=7: order[7]=7  → LEFT_SHIFT = 4 * (7-1) = 4  * 6 = 24
    unsigned int output = 0x00000000;
    for (int i = 0; i < 32 / BIT_WIDTH; i++) {
        // The highest x bits are used to store the extracted fragments.
        unsigned int Frag_xbit = (input << BIT_WIDTH * (order[i] - 1)) & mask;
        output |= Frag_xbit >> (i * BIT_WIDTH);
    }
    //
    *PTR_UINT = output;
}

// Input:  31 30 29 28, 27 26 25 24, 23 22 21 20, 19 18 17 16, 15 14 13 12, 11 10 09 08, 07 06 05 04, 03 02 01 00
// Output: 29 28 21 20, 13 12 5 4, 25 24 17 16, 9 8 1 0, 31 30 23 22, 15 14 7 6, 27 26 19 18, 11 10 3 2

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
    // static const int byte3_map[] = {29, 28, 21, 20, 13, 12, 5, 4};  // Output bits 31-24
    // static const int byte2_map[] = {25, 24, 17, 16, 9, 8, 1, 0};    // Output bits 23-16
    // static const int byte1_map[] = {31, 30, 23, 22, 15, 14, 7, 6};  // Output bits 15-8
    // static const int byte0_map[] = {27, 26, 19, 18, 11, 10, 3, 2};  // Output bits 7-0

    // static const int byte3_map1[] = {30, 26, 22, 18, 14, 10, 6, 2};  // Output bits 31-24
    // static const int byte2_map1[] = {28, 24, 20, 16, 12, 8, 4, 0};   // Output bits 23-16
    // static const int byte1_map1[] = {31, 27, 23, 19, 15, 11, 7, 3};  // Output bits 15-8
    // static const int byte0_map1[] = {29, 25, 21, 17, 13, 9, 5, 1};   // Output bits 7-0

    //  static const int byte3_map[] = {31, 23, 15, 7, 29, 21, 13, 5};  // Output bits 31-24
    //  static const int byte2_map[] = {30, 22, 14, 6, 28, 20, 12, 4};  // Output bits 23-16
    //  static const int byte1_map[] = {27, 19, 11, 3, 25, 17, 9, 1};   // Output bits 15-8
    //  static const int byte0_map[] = {26, 18, 10, 2, 24, 16, 8, 0};   // Output bits 7-0
 
    // Compact 2-bit Maps
    static const int byte3_map[] = {31, 30, 23, 22, 15, 14, 7, 6};  // Output bits 31-24
    static const int byte2_map[] = {29, 28, 21, 20, 13, 12, 5, 4};  // Output bits 23-16
    static const int byte1_map[] = {27, 26, 19, 18, 11, 10, 3, 2};  // Output bits 15-8
    static const int byte0_map[] = {25, 24, 17, 16, 9, 8, 1, 0};    // Output bits 7-0
    // Process each byte of output
    for (int i = 0; i < 8; i++) {
        output |= ((input >> byte3_map[i]) & 1) << (31 - i);  // Byte 3 (bits 31-24)
        output |= ((input >> byte2_map[i]) & 1) << (23 - i);  // Byte 2 (bits 23-16)
        output |= ((input >> byte1_map[i]) & 1) << (15 - i);  // Byte 1 (bits 15-8)
        output |= ((input >> byte0_map[i]) & 1) << (7 - i);   // Byte 0 (bits 7-0)
    }

    *PTR_UINT = output;
}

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

void BitInterleaving_1_bit_compact(unsigned char* PTR_4Bytes)
{
    unsigned int* PTR_UINT = reinterpret_cast<unsigned int*>(PTR_4Bytes);
    unsigned int  input    = *PTR_UINT;
    unsigned int  output   = 0;

    // Maps input bits to output according to the new pattern
    static const int byte3_map[] = {31, 23, 15, 7, 29, 21, 13, 5};  // Output bits 31-24
    static const int byte2_map[] = {30, 22, 14, 6, 28, 20, 12, 4};  // Output bits 23-16
    static const int byte1_map[] = {27, 19, 11, 3, 25, 17, 9, 1};   // Output bits 15-8
    static const int byte0_map[] = {26, 18, 10, 2, 24, 16, 8, 0};   // Output bits 7-0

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

bool testBitInterleaving1bit(unsigned int test_val)
{
    unsigned char buffer1[4] = {0}, buffer2[4] = {0}, buffer3[4] = {0};

    *reinterpret_cast<unsigned int*>(buffer1) = test_val;
    *reinterpret_cast<unsigned int*>(buffer2) = test_val;
    *reinterpret_cast<unsigned int*>(buffer3) = test_val;

    BitInterleaving_1_bit(buffer1);
    BitInterleaving_x_bit<1>(buffer3);

    unsigned int result1 = *reinterpret_cast<unsigned int*>(buffer1);
    unsigned int result3 = *reinterpret_cast<unsigned int*>(buffer3);

    printf("Input: 0x%08X\n", test_val);
    printf("1-bit: 0x%08X,  X-bit<1>: 0x%08X\n", result1, result3);

    return (result1 == result3);
}

bool testBitInterleaving2bit(unsigned int test_val)
{
    unsigned char buffer1[4] = {0}, buffer2[4] = {0};

    *reinterpret_cast<unsigned int*>(buffer1) = test_val;
    *reinterpret_cast<unsigned int*>(buffer2) = test_val;

    BitInterleaving_2_bit(buffer1);
    BitInterleaving_x_bit<2>(buffer2);

    unsigned int result1 = *reinterpret_cast<unsigned int*>(buffer1);
    unsigned int result2 = *reinterpret_cast<unsigned int*>(buffer2);

    printf("Input: 0x%08X\n", test_val);
    printf("2-bit: 0x%08X,  X-bit<2>: 0x%08X\n", result1, result2);

    printf("Input binary: ");
    printBits(test_val);
    // Print binary representation for detailed comparison
    printf("2-bit binary: ");
    printBits(result1);
    printf("X-bit binary: ");
    printBits(result2);

    return (result1 == result2);
}
int main()
{
    std::vector<unsigned int> test_cases = {0x00000001,
                                            0x00000003,
                                            0x0000000c,
                                            0x00000030,
                                            0x000000c0,
                                            0x00000300,
                                            0x00000c00,
                                            0x00003000,
                                            0x0000c000,
                                            0x00030000,
                                            0x000c0000,
                                            0x00300000,
                                            0x00c00000,
                                            0x03000000,
                                            0x0c000000,
                                            0x30000000,
                                            0xc0000000};

    int failures = 0;
    for (auto test_val : test_cases) {
        if (!testBitInterleaving2bit(test_val)) {
            failures++;
            printf("FAILED: Mismatch for input 0x%08X\n\n", test_val);
        }
        else {
            printf("PASSED\n\n");
        }
    }

    printf("Summary: %d tests, %d failures\n", (int)test_cases.size(), failures);
    return failures > 0 ? 1 : 0;
}
