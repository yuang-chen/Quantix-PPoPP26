#pragma once
#include "bit_pack_3bit.h"
#include "bit_unpack.h"
#include "common/config.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
/*
 * Inputs:
 * (1) unsigned char Weight_6bit [M*K*6/8]
 * Outputs:
 * (1) unsigned char Weight_2bit [M*K*2/8]
 * (2) unsigned char Weight_4bit [M*K*4/8]
 *
 * Assumption: Weight_6bit, Weight_2bit, Weight_4bit all stored continuously in row-major.
 * 8 FP6 = 6 Bytes
 * 8 FP4 = 4 Bytes
 * 8 FP2 = 2 Bytes
 */

using namespace std;

/*
 * Extracts bit segments from 8 padded floating point values and packs them into a byte array.
 *
 * Example for bit_width=2, bit_offset=(6&1)=0:
 * Input Padded_8_FPx (8 bytes, each with 2-bit value at MSB):
 * [10000000]  # Value 1: 10 at bits 7-6
 * [01000000]  # Value 2: 01 at bits 7-6
 * [11000000]  # Value 3: 11 at bits 7-6
 * [00000000]  # Value 4: 00 at bits 7-6
 * [10000000]  # Value 5: 10 at bits 7-6
 * [01000000]  # Value 6: 01 at bits 7-6
 * [11000000]  # Value 7: 11 at bits 7-6
 * [00000000]  # Value 8: 00 at bits 7-6
 *
 * Since bit_offset=0, no shifting needed. Values are already aligned.
 *
 * Output Seg_xbit (2 bytes since 8 * 2 bits = 16 bits):
 * [10011100]  # Values 1-4 packed together
 * [10011100]  # Values 5-8 packed together
 *
 * Process:
 * 1. Value 1 (10): placed at bits 7-6 of byte 0
 * 2. Value 2 (01): placed at bits 5-4 of byte 0
 * 3. Value 3 (11): placed at bits 3-2 of byte 0
 * 4. Value 4 (00): placed at bits 1-0 of byte 0
 * 5. Value 5 (10): placed at bits 7-6 of byte 1
 * And so on...
 *
 * @param Seg_xbit - Output array to store packed segments
 * @param Padded_8_FPx - Input array of 8 padded floating point values
 * @param bit_width - Width of segments to extract (2 in this example)
 * @param bit_offset - Offset from left where segment starts (0 in this example since 6&1=0)
 */
void Extract_segments_from_8_padded_fpx(unsigned char Seg_xbit[],
                                        unsigned char Padded_8_FPx[],
                                        int           bit_width,
                                        int           bit_offset)
{
    // Initialize output array to zeros
    // For bit_width=2, we need 2 bytes to store 8 2-bit values
    for (int i = 0; i < bit_width; i++) {
        Seg_xbit[i] = 0;
    }

    // Process each of the 8 input values
    for (int i = 0; i < PACK_SIZE; i++) {
        // Just mask to ensure we only have the byte we want
        unsigned int seg = (Padded_8_FPx[i] << bit_offset) & 0x000000ff;

        // Create mask to extract only the desired bits
        int mask = 0xffffff00;
        seg &= mask >> bit_width;

        // Calculate destination position
        // For bit_width=2:
        // i=0: Seg_idx=0, Seg_off=0 (first byte, MSB position)
        // i=1: Seg_idx=0, Seg_off=2 (first byte, bits 5-6)
        // i=4: Seg_idx=1, Seg_off=0 (second byte, MSB position)
        int Seg_idx = (i * bit_width) / PACK_SIZE;  // Which byte to write to
        int Seg_off = (i * bit_width) % PACK_SIZE;  // Bit position within that byte

        // OR the segment into the correct position
        Seg_xbit[Seg_idx] |= seg >> Seg_off;
    }
}

// dealing with 4 1*8 blocks of FPx
template<int Exponent, int Mantissa>
void Assign_32_FPx_To_4_Thread(vector<unsigned char> Vec_Seg_1bit[],  // pointers to vec_seg[l*4]
                               vector<unsigned char> Vec_Seg_2bit[],
                               vector<unsigned char> Vec_Seg_4bit[],
                               unsigned char*        PTR[])  // 4 pointers to the four corners of the 16x16 block
{
    // Calculate total bit width for the floating point format (sign + exponent + mantissa)
    constexpr int BIT_WIDTH = 1 + Exponent + Mantissa;
    assert(BIT_WIDTH < 8);  // Ensure total bits is less than a byte

    // Determine which segment sizes are needed based on bit width
    // Example: For 6-bit format (FP6):
    // - USE_SEG_1BIT = 0 (6 & 1 = 0) - no 1-bit segments needed
    // - USE_SEG_2BIT = 2 (6 & 2 = 2) - need 2-bit segments
    // - USE_SEG_4BIT = 4 (6 & 4 = 4) - need 4-bit segments
    constexpr int USE_SEG_1BIT = BIT_WIDTH & 1;  // 1 if odd bit width
    constexpr int USE_SEG_2BIT = BIT_WIDTH & 2;  // 2 if bit width includes 2-bit segment
    constexpr int USE_SEG_4BIT = BIT_WIDTH & 4;  // 4 if bit width includes 4-bit segment

    // Process 32 values split across 4 threads, 8 values per thread
    constexpr int nTHREADS       = 4;
    constexpr int FPx_PER_THREAD = 8;
    unsigned char Padded_8_FPx[nTHREADS][FPx_PER_THREAD];

    // Extract values from input PTR array into padded byte format
    // Thread 0 (i=0):
    //   PTR[0,0,1,1,2,2,3,3] → ByteOffset[0] → BitOffset[0,6,0,6,0,6,0,6]

    // Thread 1 (i=1):
    //   PTR[0,0,1,1,2,2,3,3] → ByteOffset[1,2,1,2,1,2,1,2] → BitOffset[4,2,4,2,4,2,4,2]

    // Thread 2 (i=2):
    //   PTR[0,0,1,1,2,2,3,3] → ByteOffset[3] → BitOffset[0,6,0,6,0,6,0,6]

    // Thread 3 (i=3):
    //   PTR[0,0,1,1,2,2,3,3] → ByteOffset[4,5,4,5,4,5,4,5] → BitOffset[4,2,4,2,4,2,4,2]

    for (int i = 0; i < nTHREADS; i++) {                       // 4 threads
        for (int j = 0; j < FPx_PER_THREAD; j++) {             // 8 FPx per thread
            int offset         = (i * 2 + j % 2) * BIT_WIDTH;  // Calculate bit offset for this value
            int ByteOffset     = offset / 8;                   // Which byte to read from
            int BitOffset      = offset % 8;                   // Bit position within that byte
            Padded_8_FPx[i][j] = Extract_X_Bits_To_A_Byte<Exponent, Mantissa>(PTR[j / 2], ByteOffset, BitOffset);
        }
    }
#ifdef DEBUG_MODE
    static int extract_counter = 0;
    if (extract_counter < 8) {
        printf("Padded_8_FPx with thread 0:");
        for (int k = 0; k < 8; k++) {
            for (int bit = 7; bit >= 0; bit--) {
                printf("%d", (Padded_8_FPx[0][k] >> bit) & 1);
            }
            printf(" ");
            extract_counter++;
        }
        printf("\n");
    }
#endif
    // Arrays to hold extracted segments for each thread
    unsigned char Seg_1bit[nTHREADS][1];  // 1-bit segments (if needed); 1 byte = 1 bit * 8
    unsigned char Seg_2bit[nTHREADS][2];  // 2-bit segments (if needed); 2 bytes = 2 bits * 8
    unsigned char Seg_4bit[nTHREADS][4];  // 4-bit segments (if needed); 4 bytes = 4 bits * 8

    // Extract segments of different sizes from padded values
    for (int t = 0; t < nTHREADS; t++) {
        Extract_segments_from_8_padded_fpx(Seg_1bit[t], Padded_8_FPx[t], 1, int(BIT_WIDTH & 0));  // 5&0=0,      , 3&0=0
        Extract_segments_from_8_padded_fpx(Seg_2bit[t], Padded_8_FPx[t], 2, int(BIT_WIDTH & 1));  //        6&1=0, 3&1=1
        Extract_segments_from_8_padded_fpx(Seg_4bit[t], Padded_8_FPx[t], 4, int(BIT_WIDTH & 3));  // 5&3=1, 6&3=2
    }
#ifdef DEBUG_MODE
    static int seg_counter = 0;
    if (seg_counter < 4) {
        for (int t = 0; t < nTHREADS && seg_counter < 4; t++) {
            printf("Seg_1bit[%d]: ", t);
            for (int i = 0; i < 1; i++) {
                for (int bit = 7; bit >= 0; bit--) {
                    printf("%d", (Seg_1bit[t][i] >> bit) & 1);
                }
                printf(" ");
            }
            printf("\n");
            printf("Seg_2bit[%d]: ", t);
            for (int i = 0; i < 2; i++) {
                for (int bit = 7; bit >= 0; bit--) {
                    printf("%d", (Seg_2bit[t][i] >> bit) & 1);
                }
                printf(" ");
            }
            printf("\n");
            seg_counter++;
        }
    }
#endif
    // Store extracted segments into output vectors for each thread
    // Example: For FP6 (6-bit format):
    // - Skip 1-bit segments (not used)
    // - Store 2 bytes of 2-bit segments in Vec_Seg_2bit
    // - Store 4 bytes of 4-bit segments in Vec_Seg_4bit
    for (int t = 0; t < 4; t++) {
        if (USE_SEG_1BIT) {
            Vec_Seg_1bit[t].push_back(Seg_1bit[t][0]);
        }
        if (USE_SEG_2BIT) {
            Vec_Seg_2bit[t].push_back(Seg_2bit[t][0]);
            Vec_Seg_2bit[t].push_back(Seg_2bit[t][1]);
        }
        if (USE_SEG_4BIT) {
            Vec_Seg_4bit[t].push_back(Seg_4bit[t][0]);
            Vec_Seg_4bit[t].push_back(Seg_4bit[t][1]);
            Vec_Seg_4bit[t].push_back(Seg_4bit[t][2]);
            Vec_Seg_4bit[t].push_back(Seg_4bit[t][3]);
        }
    }
}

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

template<int NUM_BITS>
void pack_int_to_3bits(uint8_t* packed_bit3, const int* input, size_t M, size_t K)
{
    assert(NUM_BITS == 3);
    if (K * NUM_BITS % PACK_SIZE != 0) {
        throw std::invalid_argument("(K * 3 % 8) should be 0");
    }

    size_t K_fp3_packed = K * NUM_BITS / PACK_SIZE;

// Process each row of the matrix
#pragma omp parallel for
    for (size_t m = 0; m < M; m++) {
        uint8_t*   ptr_packed = packed_bit3 + m * K_fp3_packed;
        const int* input_ptr  = input + m * K;

        // Process 8 elements at a time (pack into 3 bytes)
        for (size_t k = 0; k < K; k += 8) {
            // Initialize packed bytes to 0
            ptr_packed[0] = 0;
            ptr_packed[1] = 0;
            ptr_packed[2] = 0;

            // Pack 8 values into 3 bytes using bit operations
            ptr_packed[0] |= (input_ptr[0] & 0x7) << 5;
            ptr_packed[0] |= (input_ptr[1] & 0x7) << 2;
            ptr_packed[0] |= (input_ptr[2] & 0x7) >> 1;

            ptr_packed[1] |= (input_ptr[2] & 0x1) << 7;
            ptr_packed[1] |= (input_ptr[3] & 0x7) << 4;
            ptr_packed[1] |= (input_ptr[4] & 0x7) << 1;
            ptr_packed[1] |= (input_ptr[5] & 0x7) >> 2;

            ptr_packed[2] |= (input_ptr[5] & 0x3) << 6;
            ptr_packed[2] |= (input_ptr[6] & 0x7) << 3;
            ptr_packed[2] |= (input_ptr[7] & 0x7);

            // Advance pointers
            ptr_packed += 3;
            input_ptr += 8;
        }
    }
}

template<int Exponent, int Mantissa>
void weight_matrix_prepacking_x_bit(int* packed_weights, int* FPxWeights, size_t M, size_t K)
{
    // Ensure matrix dimensions are multiples of 64 for alignment
    assert(M % 64 == 0);
    assert(K % 64 == 0);

    // Calculate total bits needed per value: 1 sign bit + exponent bits + mantissa bits
    constexpr int BIT_WIDTH = 1 + Exponent + Mantissa;
    assert(BIT_WIDTH < BYTE_BITS);

    // Determine which segment sizes are needed based on bit width
    // e.g. for 6 bits we need 2-bit and 4-bit segments (6 = 2 + 4)
    constexpr int USE_SEG_1BIT = BIT_WIDTH & 1;  // Use 1-bit segments if odd
    constexpr int USE_SEG_2BIT = BIT_WIDTH & 2;  // Use 2-bit segments if width has a 2-bit component
    constexpr int USE_SEG_4BIT = BIT_WIDTH & 4;  // Use 4-bit segments if width has a 4-bit component

    // printf("USE_SEG_1BIT: %d, USE_SEG_2BIT: %d, USE_SEG_4BIT: %d\n", USE_SEG_1BIT, USE_SEG_2BIT, USE_SEG_4BIT);
    // Cast input/output pointers to byte level for bit manipulation
    unsigned char* Weight_xbit = reinterpret_cast<unsigned char*>(FPxWeights);
    unsigned char* Weight_1bit = reinterpret_cast<unsigned char*>(packed_weights);

#ifdef DEBUG_MODE
    // Print first element of FPxWeights in binary format
    printf("First element of FPxWeights in binary: ");
    int first_val = FPxWeights[0];
    for (int i = 7; i >= 0; i--) {
        printf("%d", (first_val >> i) & 1);
    }
    printf("\n");
#endif
    // Calculate offsets for different segment sizes in output
    // Each segment type is stored contiguously
    unsigned char* Weight_2bit = Weight_1bit + (USE_SEG_1BIT ? M * K * 1 / BYTE_BITS : 0);
    unsigned char* Weight_4bit = Weight_2bit + (USE_SEG_2BIT ? M * K * 2 / BYTE_BITS : 0);

    // Temporary storage for segments assigned to 32 threads
    vector<unsigned char> A_Segment_1bit[WARP_SIZE];
    vector<unsigned char> A_Segment_2bit[WARP_SIZE];
    vector<unsigned char> A_Segment_4bit[WARP_SIZE];

    // Number of bytes per matrix row
    size_t BytesPerRow = K * BIT_WIDTH / PACK_SIZE;

    // Pass 1: Split input into 1,2,4 bit segments and distribute to 32 virtual threads
    // Process matrix in 64x16 blocks for better memory access patterns
    // first level division: 64 x 16. Second level division: 16 x 16
    for (size_t i = 0; i < M / 64; i++) {
        // Process each 16x16 block,
        // distribute the elements according to fragment distribution
        for (size_t j = 0; j < K / 16; j++) {
            for (size_t m = 0; m < 64 / 16; m++) {
                size_t row = i * 64 + m * 16;
                size_t col = j * 16;

                // Calculate pointers to 4 8x8 sub-blocks of 16x16 block
                unsigned char* StartPTR_1 = Weight_xbit + row * BytesPerRow + col * (BIT_WIDTH) / BYTE_BITS;
                unsigned char* StartPTR_2 = StartPTR_1 + 8 * BytesPerRow;              // Down 8 rows
                unsigned char* StartPTR_3 = StartPTR_1 + 8 * (BIT_WIDTH) / BYTE_BITS;  // Right 8 cols
                unsigned char* StartPTR_4 = StartPTR_2 + 8 * (BIT_WIDTH) / BYTE_BITS;  // Down & Right 8 cols

#ifdef DEBUG_MODE
                // First element of StartPTR_1 in binary: 111 110   7 6
                // First element of StartPTR_2 in binary: 101 010   5 2
                // First element of StartPTR_3 in binary: 001 101   1 5
                // First element of StartPTR_4 in binary: 101 110   5 6

                // Print first element of StartPTR_1 in binary format
                if (i == 0 && j == 0 && m == 0) {
                    printf("\nbefore Assign_32_FPx_To_4_Thread\n");
                    printf("First element of StartPTR_1 in binary: ");
                    unsigned char first_byte = *StartPTR_1;
                    for (int i = 7; i >= 0; i--) {
                        printf("%d", (first_byte >> i) & 1);
                    }
                    printf("\nFirst element of StartPTR_2 in binary: ");
                    first_byte = *StartPTR_2;
                    for (int i = 7; i >= 0; i--) {
                        printf("%d", (first_byte >> i) & 1);
                    }
                    printf("\nFirst element of StartPTR_3 in binary: ");
                    first_byte = *StartPTR_3;
                    for (int i = 7; i >= 0; i--) {
                        printf("%d", (first_byte >> i) & 1);
                    }
                    printf("\nFirst element of StartPTR_4 in binary: ");
                    first_byte = *StartPTR_4;
                    for (int i = 7; i >= 0; i--) {
                        printf("%d", (first_byte >> i) & 1);
                    }
                    printf("\n\n");
                }
#endif
                // process 2 rows with 4 threads at each iteration
                for (int l = 0; l < 8; l++) {
                    unsigned char* PTR[4] = {StartPTR_1 + l * BytesPerRow,
                                             StartPTR_2 + l * BytesPerRow,
                                             StartPTR_3 + l * BytesPerRow,
                                             StartPTR_4 + l * BytesPerRow};
                    // Split values into bit segments and assign to thread vectors
                    // thread 0~3 process row 0 and row 8 of 16x16 block, totally 32 elements
                    Assign_32_FPx_To_4_Thread<Exponent, Mantissa>(
                        &A_Segment_1bit[l * 4], &A_Segment_2bit[l * 4], &A_Segment_4bit[l * 4], PTR);
                }
                // 111 110 101 010 -> 1110, 1110 0110
                //  Debug: Print the first element of A_Segment_1bit and A_Segment_2bit in binary form
                //  Only print for the first block (i=0, j=0, m=0, l=0)
#ifdef DEBUG_MODE
                if (i == 0 && j == 0 && m == 0) {
                    printf("\nafter Assign_32_FPx_To_4_Thread\n");
                    // Print A_Segment_1bit first element (if it exists)
                    if (USE_SEG_1BIT && !A_Segment_1bit[0].empty()) {
                        printf("First element of A_Segment_1bit[0] in binary: ");
                        unsigned char first_byte = A_Segment_1bit[0][0];
                        for (int bit = 7; bit >= 0; bit--) {
                            printf("%d", (first_byte >> bit) & 1);
                        }
                        printf("\n");
                    }

                    // Print A_Segment_2bit first element (if it exists)
                    if (USE_SEG_2BIT && !A_Segment_2bit[0].empty()) {
                        printf("First element of A_Segment_2bit[0] in binary: ");
                        unsigned char first_byte = A_Segment_2bit[0][0];
                        for (int bit = 7; bit >= 0; bit--) {
                            printf("%d", (first_byte >> bit) & 1);
                        }
                        printf("\n");
                    }
                }
#endif
            }
        }
    }

    // Verify each thread got the expected amount of data
    size_t BytesPerThread_1bit = M * K * 1 / BYTE_BITS / WARP_SIZE;
    size_t BytesPerThread_2bit = M * K * 2 / BYTE_BITS / WARP_SIZE;
    size_t BytesPerThread_4bit = M * K * 4 / BYTE_BITS / WARP_SIZE;
#ifdef DEBUG_MODE
    printf("BytesPerThread_1bit: %zu, BytesPerThread_2bit: %zu, BytesPerThread_4bit: %zu\n",
           BytesPerThread_1bit,
           BytesPerThread_2bit,
           BytesPerThread_4bit);
#endif

    for (int i = 0; i < WARP_SIZE; i++) {
        if (USE_SEG_1BIT)
            assert(A_Segment_1bit[i].size() == BytesPerThread_1bit);
        else
            assert(A_Segment_1bit[i].size() == 0);
        if (USE_SEG_2BIT)
            assert(A_Segment_2bit[i].size() == BytesPerThread_2bit);
        else
            assert(A_Segment_2bit[i].size() == 0);
        if (USE_SEG_4BIT)
            assert(A_Segment_4bit[i].size() == BytesPerThread_4bit);
        else
            assert(A_Segment_4bit[i].size() == 0);
    }

// Pass 2: The bytes are reversed within each 4-byte chunk
// 4-byte size allows for aligned memory access
// Block size: [32 threads × 4 bytes = 128 bytes], matches common cache line sizes (128 bytes)
// Prepares data for efficient bit-level operations in the next phase (BitInterleaving_x_bit)

// Example:
// A_Segment_2bit layout (all 32 threads):
// Thread  0: [T0B0 T0B1 T0B2 T0B3][T0B4 T0B5 T0B6 T0B7]...
// Thread  1: [T1B0 T1B1 T1B2 T1B3][T1B4 T1B5 T1B6 T1B7]...
// Thread  2: [T2B0 T2B1 T2B2 T2B3][T2B4 T2B5 T2B6 T2B7]...
// Thread  3: [T3B0 T3B1 T3B2 T3B3][T3B4 T3B5 T3B6 T3B7]...
// ...
// Thread 30: [T30B0 T30B1 T30B2 T30B3][T30B4 T30B5 T30B6 T30B7]...
// Thread 31: [T31B0 T31B1 T31B2 T31B3][T31B4 T31B5 T31B6 T31B7]...

// Weight_2bit layout (128 bytes per block):
// Block 0:
// [T0:  T0B3  T0B2  T0B1  T0B0 ]  // Bytes 0-3
// [T1:  T1B3  T1B2  T1B1  T1B0 ]  // Bytes 4-7
// [T2:  T2B3  T2B2  T2B1  T2B0 ]  // Bytes 8-11
// [T3:  T3B3  T3B2  T3B1  T3B0 ]  // Bytes 12-15
// ...
// [T30: T30B3 T30B2 T30B1 T30B0]  // Bytes 120-123
// [T31: T31B3 T31B2 T31B1 T31B0]  // Bytes 124-127

// Block 1:
// [T0:  T0B7  T0B6  T0B5  T0B4 ]  // Bytes 128-131
// [T1:  T1B7  T1B6  T1B5  T1B4 ]  // Bytes 132-135
// [T2:  T2B7  T2B6  T2B5  T2B4 ]  // Bytes 136-139
// [T3:  T3B7  T3B6  T3B5  T3B4 ]  // Bytes 140-143
// ...
// [T30: T30B7 T30B6 T30B5 T30B4]  // Bytes 248-251
// [T31: T31B7 T31B6 T31B5 T31B4]  // Bytes 252-255

// And so on...
#ifdef DEBUG_MODE
    printf("\nFirst 4 elements of Weight_1bit before Reversing:\n");
    if (USE_SEG_1BIT && Weight_1bit != nullptr) {
        for (int i = 0; i < 4; i++) {
            printf("A_Segment_1bit[0][%d]: ", i);
            for (int bit = 7; bit >= 0; bit--) {
                printf("%d", (A_Segment_1bit[0][i] >> bit) & 1);
            }
            printf("\n");
        }
    }

    printf("\nFirst 4 elements of Weight_2bit before Reversing:\n");
    if (USE_SEG_2BIT && Weight_2bit != nullptr) {
        for (int i = 0; i < 4; i++) {
            printf("A_Segment_2bit[0][%d]: ", i);
            for (int bit = 7; bit >= 0; bit--) {
                printf("%d", (A_Segment_2bit[0][i] >> bit) & 1);
            }
            printf("\n");
        }
    }

    printf("\nFirst 4 elements of Weight_4bit before Reversing:\n");
    if (USE_SEG_4BIT && Weight_4bit != nullptr) {
        for (int i = 0; i < 4; i++) {
            printf("A_Segment_4bit[0][%d]: ", i);
            for (int bit = 7; bit >= 0; bit--) {
                printf("%d", (A_Segment_4bit[0][i] >> bit) & 1);
            }
            printf("\n");
        }
    }
#endif

    //   128-byte block layout (i=0):
    // Offset:  0   1   2   3   4   5   6   7  ...  124 125 126 127
    //         [T0][T0][T0][T0][T1][T1][T1][T1]... [T31][T31][T31][T31]

    // Thread mapping for i=0:
    // t=0:   A_Segment_1bit[0][0,1,2,3]   → Weight_1bit[3,2,1,0]
    // t=1:   A_Segment_1bit[1][0,1,2,3]   → Weight_1bit[7,6,5,4]
    // t=2:   A_Segment_1bit[2][0,1,2,3]   → Weight_1bit[11,10,9,8]
    // t=3:   A_Segment_1bit[3][0,1,2,3]   → Weight_1bit[15,14,13,12]
    // ...
    // t=30:  A_Segment_1bit[30][0,1,2,3]  → Weight_1bit[123,122,121,120]
    // t=31:  A_Segment_1bit[31][0,1,2,3]  → Weight_1bit[127,126,125,124]

    if (USE_SEG_1BIT)
        for (size_t i = 0; i < BytesPerThread_1bit / 4; i++)
            for (int t = 0; t < WARP_SIZE; t++)
                for (int b = 0; b < 4; b++)
                    Weight_1bit[i * 128 + t * 4 + (3 - b)] = A_Segment_1bit[t][i * 4 + b];
    if (USE_SEG_2BIT)
        for (size_t i = 0; i < BytesPerThread_2bit / 4; i++)  // Iterate over 4-byte chunks
            for (int t = 0; t < WARP_SIZE; t++)               // Iterate over threads
                for (int b = 0; b < 4; b++)                   // Iterate over bytes within chunk
                    Weight_2bit[i * 128 + t * 4 + (3 - b)] = A_Segment_2bit[t][i * 4 + b];
    if (USE_SEG_4BIT)
        for (size_t i = 0; i < BytesPerThread_4bit / 4; i++)
            for (int t = 0; t < WARP_SIZE; t++)
                for (int b = 0; b < 4; b++)
                    Weight_4bit[i * 128 + t * 4 + (3 - b)] = A_Segment_4bit[t][i * 4 + b];

                    // if (USE_SEG_1BIT)
                    //     for (size_t i = 0; i < BytesPerThread_1bit / 4; i++)
                    //         for (int t = 0; t < WARP_SIZE; t++)
                    //             for (int b = 0; b < 4; b++)
                    //                 Weight_1bit[i * 128 + t * 4 + b] = A_Segment_1bit[t][i * 4 + b];
                    // if (USE_SEG_2BIT)
                    //     for (size_t i = 0; i < BytesPerThread_2bit / 4; i++)  // Iterate over 4-byte chunks
                    //         for (int t = 0; t < WARP_SIZE; t++)               // Iterate over threads
                    //             for (int b = 0; b < 4; b++)                   // Iterate over bytes within chunk
                    //                 Weight_2bit[i * 128 + t * 4 + b] = A_Segment_2bit[t][i * 4 + b];
                    // if (USE_SEG_4BIT)
                    //     for (size_t i = 0; i < BytesPerThread_4bit / 4; i++)
                    //         for (int t = 0; t < WARP_SIZE; t++)
                    //             for (int b = 0; b < 4; b++)
                    //                 Weight_4bit[i * 128 + t * 4 + b] = A_Segment_4bit[t][i * 4 + b];

#ifdef DEBUG_MODE
    printf("\nFirst 8 elements of Weight_1bit after Reversing:\n");
    if (USE_SEG_1BIT && Weight_1bit != nullptr) {
        for (int i = 0; i < 8; i++) {
            printf("Weight_1bit[%d]: ", i);
            for (int bit = 7; bit >= 0; bit--) {
                printf("%d", (Weight_1bit[i] >> bit) & 1);
            }
            printf("\n");
        }
    }

    printf("\nFirst 8 elements of Weight_2bit after Reversing:\n");
    if (USE_SEG_2BIT && Weight_2bit != nullptr) {
        for (int i = 0; i < 8; i++) {
            printf("Weight_2bit[%d]: ", i);
            for (int bit = 7; bit >= 0; bit--) {
                printf("%d", (Weight_2bit[i] >> bit) & 1);
            }
            printf("\n");
        }
    }

    printf("\nFirst 8 elements of Weight_4bit after Reversing:\n");
    if (USE_SEG_4BIT && Weight_4bit != nullptr) {
        for (int i = 0; i < 8; i++) {
            printf("Weight_4bit[%d]: ", i);
            for (int bit = 7; bit >= 0; bit--) {
                printf("%d", (Weight_4bit[i] >> bit) & 1);
            }
            printf("\n");
        }
    }

#endif

    // Pass 3: Bit-level interleaving within 4-byte chunks
    // Reorder bits to optimize memory access patterns
    if (USE_SEG_1BIT)
        for (size_t i = 0; i < BytesPerThread_1bit * 32 / 4; i++)
            BitInterleaving_1_bit(Weight_1bit + 4 * i);
    if (USE_SEG_2BIT)
        for (size_t i = 0; i < BytesPerThread_2bit * 32 / 4; i++)
            BitInterleaving_2_bit(Weight_2bit + 4 * i);
    if (USE_SEG_4BIT)
        for (size_t i = 0; i < BytesPerThread_4bit * 32 / 4; i++)
            BitInterleaving_x_bit<4>(Weight_4bit + 4 * i);

#ifdef DEBUG_MODE
    printf("\nFirst 8 elements of Weight_1bit after Interleaving:\n");
    if (USE_SEG_1BIT && Weight_1bit != nullptr) {
        for (int i = 0; i < 4; i++) {
            printf("Weight_1bit[%d]: ", i);
            for (int bit = 7; bit >= 0; bit--) {
                printf("%d", (Weight_1bit[i] >> bit) & 1);
            }
            printf("\n");
        }
    }
#endif
}

// Legacy FP6 weight_matrix_prepacking removed - use quantix_pack_weights instead

//
void quantix_pack_weights(
    const int Exponent, const int Mantissa, int* packed_weights, int* FPxWeights, size_t M, size_t K)
{
    // FP2: E1M0 (2-bit)
    if (Exponent == 1 && Mantissa == 0)
        return weight_matrix_prepacking_x_bit<1, 0>(packed_weights, FPxWeights, M, K);
    // FP3: E2M0 (3-bit)
    if (Exponent == 2 && Mantissa == 0)
        return weight_matrix_prepacking_x_bit<2, 0>(packed_weights, FPxWeights, M, K);
    // FP4: E3M0 (4-bit)
    if (Exponent == 3 && Mantissa == 0)
        return weight_matrix_prepacking_x_bit<3, 0>(packed_weights, FPxWeights, M, K);

    printf(
        "quantix_pack_weights Error: Unsupported Exponent=%d, Mantissa=%d! Only FP2 (E1M0), FP3 (E2M0), and FP4 (E3M0) are supported.\n",
        Exponent,
        Mantissa);
    exit(-1);
}
