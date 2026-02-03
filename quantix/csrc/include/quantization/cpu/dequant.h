#include <assert.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#include "bit_unpack.h"
#include "common/config.h"
// Example usage of DeQuantMatrix_FPx_To_FP16:
// For FP6 format with Exponent=3, Mantissa=2
// Input bytes: [0b10110011, 0b01010101, 0b11001100] (3 bytes containing 4 FP6 values)
//
// Visualization of first FP6 value extraction:
// Input bytes:    [10110011] [01010101] [11001100]
//                  ↓↓↓↓↓↓
// After Extract:  [10110000] (6 bits aligned to MSB)
//
// FP6 value breakdown:
// Sign bit:     1      (negative)
// Exponent:     011    (3 bits)
// Mantissa:     00     (2 bits)
//
// Converting to FP16:
// 1. Sign bit stays the same
// 2. Exponent gets bias adjusted and shifted
// 3. Mantissa gets extended
//
// Scale application:
// Final FP16 = Reconstructed FP16 * Scale[row]
//
// The function processes 8 FP6 values at a time, converting them to FP16
// and applying the appropriate scaling factor based on matrix row position.

template<int Exponent, int Mantissa>
void DeQuantMatrix_FPx_To_FP16(half* A_16bit_h, unsigned char* A_x_bit_h, size_t M, size_t K, half* scale)
{
    // This function dequantizes a matrix from custom floating point format (with configurable exponent and mantissa
    // bits) to FP16 format. The process involves:
    // 1. Extracting bits from packed bytes
    // 2. Reconstructing the floating point number
    // 3. Applying scaling factors

    // Input validation - dimensions must be multiples of 64
    assert(M % 64 == 0);  // Currently, M must be a multiple of 64.
    assert(K % 64 == 0);  // Currently, K must be a multiple of 64.

    // Calculate total bit width and validate
    constexpr int BIT_WIDTH = 1 + Exponent + Mantissa;  // 1 sign bit + exponent bits + mantissa bits
    assert(BIT_WIDTH <= BYTE_BITS);                     // Total bits must fit in a byte
    size_t TotalSizeInByte = M * K * BIT_WIDTH / BYTE_BITS;

    half* OutPTR = A_16bit_h;
    // Process BIT_WIDTH bytes at a time, generating 8 FP16 values per iteration
    for (size_t i = 0; i < TotalSizeInByte / BIT_WIDTH; i++) {
        // Read BIT_WIDTH bytes from input
        unsigned char Bytes[BIT_WIDTH];
        for (int x = 0; x < BIT_WIDTH; x++) {
            Bytes[x] = A_x_bit_h[i * BIT_WIDTH + x];
        }

        // Extract 8 quantized values from the packed bytes
        // 6 bits * 8 quantized values = 48 bits, packed into 6 bytes
        // IN: 01100111 11000110 01100111 10100111 01110011 01010001 11111111
        // OUT: 01100100 11110000 01100100 10100100 01110000 11010100 00011100 11111100
        // | x | ByteOffset | BitOffset |
        // |---|------------|-----------|
        // 0: ByteOffset: 0, BitOffset: 0
        // 1: ByteOffset: 0, BitOffset: 6
        // 2: ByteOffset: 1, BitOffset: 4
        // 3: ByteOffset: 2, BitOffset: 2
        // 4: ByteOffset: 3, BitOffset: 0
        // 5: ByteOffset: 3, BitOffset: 6
        // 6: ByteOffset: 4, BitOffset: 4
        // 7: ByteOffset: 5, BitOffset: 2
        unsigned char OUT[PACK_SIZE];
#ifdef DEBUG_MODE
        if (i == 0) {
            PrintBytes(Bytes, PACK_SIZE, "IN");
        }
#endif
        for (int x = 0; x < PACK_SIZE; x++) {
            int ByteOffset = BIT_WIDTH * x / BYTE_BITS;  // Which byte contains the start of this value
            int BitOffset  = BIT_WIDTH * x % BYTE_BITS;  // Bit position within that byte
            OUT[x]         = Extract_X_Bits_To_A_Byte<Exponent, Mantissa>(Bytes, ByteOffset, BitOffset);
        }
#ifdef DEBUG_MODE
        if (i == 0) {
            PrintBytes(OUT, PACK_SIZE, "OUT");
        }
#endif
        // Constants for FP16 reconstruction
        constexpr uint32_t SIGN_MASK = 0x80000000;  // Mask for sign bit
        // LEFT_FILL: 0xFC000000, Right shift by (E+M) fills with 1s from the left
        // constexpr int LEFT_FILL  = SIGN_MASK >> (Exponent + Mantissa);
        constexpr uint32_t LEFT_FILL  = (~0U) << (32 - (Exponent + Mantissa + 1));
        constexpr uint32_t VALUE_MASK = LEFT_FILL & 0x7fffffff;  // 0x7C000000, Mask for extracting values
        // RIGHT_SHIFT: Used to align exponent bits from custom format to FP16 format
        constexpr uint32_t RIGHT_SHIFT = 5 - Exponent;  // 5 is FP16's exponent bits
        // BIAS_OFFSET: Calculates difference between FP16 bias and custom format bias
        // FP16 bias: 2^(5-1) - 1 = 15
        // Custom bias: 2^(Exponent-1) - 1
        constexpr uint32_t BIAS_OFFSET = (int(1) << (5 - 1)) - (int(1) << (Exponent - 1));  // 16 - 4 = 12, Exponent = 3
        constexpr uint32_t BIAS        = int(1) << BIAS_OFFSET;                             // 1<<12 = 4096

#ifdef DEBUG_MODE
        if (i == 0) {
            PrintWord(BIT_WIDTH, "BIT_WIDTH");
            printf("BIT_WIDTH: %d (int)\n", BIT_WIDTH);
            PrintWord(Exponent, "Exponent");
            printf("Exponent: %d (int)\n", Exponent);
            PrintWord(Mantissa, "Mantissa");
            printf("Mantissa: %d (int)\n", Mantissa);
            PrintWord(SIGN_MASK, "SIGN_MASK");
            printf("SIGN_MASK: %d (int)\n", SIGN_MASK);
            PrintWord(LEFT_FILL, "LEFT_FILL");
            printf("LEFT_FILL: %d (int)\n", LEFT_FILL);
            PrintWord(VALUE_MASK, "VALUE_MASK");
            printf("VALUE_MASK: %d (int)\n", VALUE_MASK);
            PrintWord(RIGHT_SHIFT, "RIGHT_SHIFT");
            printf("RIGHT_SHIFT: %d (int)\n", RIGHT_SHIFT);
            PrintWord(BIAS_OFFSET, "BIAS_OFFSET");
            printf("BIAS_OFFSET: %d (int)\n", BIAS_OFFSET);
            PrintWord(BIAS, "BIAS");
            printf("BIAS: %f (float)\n", BIAS * 1.0f);
        }
#endif
        // Convert each extracted value to FP16
        for (int x = 0; x < PACK_SIZE; x++) {
            unsigned int OUT_fp16;  // Storing fp16 in the high 16 bits
                                    // Reconstruct FP16:
                                    // 1. Move value to high bits.
                                    // In int(OUT[x]), only the low 6 bits are valid, so move them to the high 6 bits.
#ifdef DEBUG_MODE
            if (i == 0 && x == 0) {
                PrintByte(OUT[0], "OUT[0]");
                PrintWord(int(OUT[x]), "int(OUT[x])");
            }

#endif
            OUT_fp16 = int(OUT[x]) << 24;
#ifdef DEBUG_MODE
            if (i == 0 && x == 0) {
                PrintWord(OUT_fp16, "OUT_fp16");
            }
#endif
            // 2. Keep sign bit and adjust exponent/mantissa position
            OUT_fp16 = (OUT_fp16 & SIGN_MASK) | ((OUT_fp16 & VALUE_MASK) >> RIGHT_SHIFT);
#ifdef DEBUG_MODE
            if (i == 0 && x == 0) {
                PrintWord(OUT_fp16, "OUT_fp16 after shift");
            }
#endif
            // 3. Move to final FP16 position
            OUT_fp16 = OUT_fp16 >> 16;
#ifdef DEBUG_MODE
            if (i == 0 && x == 0) {
                PrintWord(OUT_fp16, "OUT_fp16 after right shift");
            }
#endif
            // Convert to FP16 and apply scaling:
            // 1. Convert binary pattern to FP16
            // 2. Apply bias correction
            // 3. Apply per-row scaling factor
            half* OUT_FP16_PTR = reinterpret_cast<half*>(&OUT_fp16);
            OutPTR[x] =
                __float2half_rn(__half2float(*OUT_FP16_PTR) * (1.0f * BIAS) * __half2float(scale[(PACK_SIZE * i) / K]));
        }

        OutPTR += PACK_SIZE;
    }
}

// Example usage of DeQuantMatrix_FPx_To_FP16:

// BIT_WIDTH: 00000000 00000000 00000000 00000110
// BIT_WIDTH: 6 (int)
// Exponent: 00000000 00000000 00000000 00000011
// Exponent: 3 (int)
// Mantissa: 00000000 00000000 00000000 00000010
// Mantissa: 2 (int)
// SIGN_MASK: 10000000 00000000 00000000 00000000
// SIGN_MASK: -2147483648 (int)
// LEFT_FILL: 11111100 00000000 00000000 00000000
// LEFT_FILL: -67108864 (int)
// VALUE_MASK: 01111100 00000000 00000000 00000000
// VALUE_MASK: 2080374784 (int)
// RIGHT_SHIFT: 00000000 00000000 00000000 00000010
// RIGHT_SHIFT: 2 (int)
// BIAS_OFFSET: 00000000 00000000 00000000 00001100
// BIAS_OFFSET: 12 (int)
// BIAS: 00000000 00000000 00010000 00000000
// BIAS: 4096.000000 (float)
// OUT[0]: 01100100
// int(OUT[x]): 00000000 00000000 00000000 01100100
// OUT_fp16: 01100100 00000000 00000000 00000000
// OUT_fp16 after shift: 00011001 00000000 00000000 00000000
// OUT_fp16 after right shift: 00000000 00000000 00011001 00000000

// Specialized template declaration for FP3 (2 exponent bits, 0 mantissa bits)
template<>
void DeQuantMatrix_FPx_To_FP16<2, 0>(half* output_fp16, unsigned char* packed_fp3, size_t M, size_t K, half* centers)
{
    printf("DeQuantMatrix_FPx_To_FP16<2, 0> is called\n");
    constexpr int num_centers = 1 << 3;
    //  const int     PACK_SIZE   = 8;  // Number of 3-bit values packed into a byte
    if (K * 3 % PACK_SIZE != 0) {
        throw std::invalid_argument("(K * 3 % 8) should be 0");
    }

    size_t K_fp3_packed = K * 3 / PACK_SIZE;

// Process each row of the matrix
#pragma omp parallel for
    for (size_t m = 0; m < M; m++) {
        const uint8_t* ptr_packed  = packed_fp3 + m * K_fp3_packed;
        half*          ptr_fp16    = output_fp16 + m * K;
        const half*    row_centers = centers + m * num_centers;

        // Process 8 elements at a time (3 bytes of packed data)
        for (size_t k = 0; k < K; k += 8) {
            // Unpack 3 bytes into 8 FP3 indices
            uint8_t indices[8];

            // Extract indices using bit operations
            indices[0] = (ptr_packed[0] >> 5) & 0x7;
            indices[1] = (ptr_packed[0] >> 2) & 0x7;
            indices[2] = ((ptr_packed[0] & 0x3) << 1) | ((ptr_packed[1] >> 7) & 0x1);
            indices[3] = (ptr_packed[1] >> 4) & 0x7;
            indices[4] = (ptr_packed[1] >> 1) & 0x7;
            indices[5] = ((ptr_packed[1] & 0x1) << 2) | ((ptr_packed[2] >> 6) & 0x3);
            indices[6] = (ptr_packed[2] >> 3) & 0x7;
            indices[7] = ptr_packed[2] & 0x7;

            // if (m < 3 && k == 0) {
            //     printf("row %d indices: %d %d %d %d %d %d %d %d\n",
            //            int(m),
            //            indices[0],
            //            indices[1],
            //            indices[2],
            //            indices[3],
            //            indices[4],
            //            indices[5],
            //            indices[6],
            //            indices[7]);
            // }
            // Look up each index in the centers table
            for (int i = 0; i < 8; i++) {
                ptr_fp16[i] = row_centers[indices[i]];
            }

            // Advance pointers
            ptr_packed += 3;
            ptr_fp16 += 8;
        }
    }
}

// Legacy FP6 DeQuantMatrix removed - use quantix_dequant_to_fp16 instead
void quantix_dequant_to_fp16(
    const int Exponent, const int Mantissa, half* A_16bit_h, unsigned char* A_6bit_h, size_t M, size_t K, half* scale)
{
    // FP2: E1M0 (2-bit)
    if (Exponent == 1 && Mantissa == 0)
        return DeQuantMatrix_FPx_To_FP16<1, 0>(A_16bit_h, A_6bit_h, M, K, scale);
    // FP3: E2M0 (3-bit)
    if (Exponent == 2 && Mantissa == 0)
        return DeQuantMatrix_FPx_To_FP16<2, 0>(A_16bit_h, A_6bit_h, M, K, scale);
    // FP4: E3M0 (4-bit)
    if (Exponent == 3 && Mantissa == 0)
        return DeQuantMatrix_FPx_To_FP16<3, 0>(A_16bit_h, A_6bit_h, M, K, scale);

    printf(
        "DeQuantMatrix Error: Unsupported Exponent=%d, Mantissa=%d! Only FP2 (E1M0), FP3 (E2M0), and FP4 (E3M0) are supported.\n",
        Exponent,
        Mantissa);
    exit(-1);
}

// template<int EXPONENT, int MANTISSA>
// void DeQuantMatrix_FP6_To_FP16(half* A_16bit_h, unsigned char* A_x_bit_h, size_t M, size_t K, half* scale)
// {
//     //
//     assert(M % 64 == 0);  // Currently, M must be a multiple of 64.
//     assert(K % 64 == 0);  // Currently, K must be a multiple of 64.
//     constexpr int BIT_WIDTH = 1 + EXPONENT + MANTISSA;
//     assert(BIT_WIDTH <= 8);
//     size_t TotalSizeInByte = M * K * BIT_WIDTH / 8;
//     //
//     half* OutPTR = A_16bit_h;
//     for (size_t i = 0; i < TotalSizeInByte / BIT_WIDTH;
//          i++) {  // Processing BIT_WIDTH Bytes for each Loop, generating 8 FP16.
//         unsigned char Bytes[BIT_WIDTH];
//         for (int x = 0; x < BIT_WIDTH; x++)
//             Bytes[x] = A_x_bit_h[i * BIT_WIDTH + x];
//         unsigned char OUT[8];
//         for (int x = 0; x < 8; x++) {  // Prepare Initial memory layout for Dequant
//             int ByteOffset = BIT_WIDTH * x / 8;
//             int BitOffset  = BIT_WIDTH * x % 8;
//             OUT[x]         = Extract_X_Bits_To_A_Byte<EXPONENT, MANTISSA>(Bytes, ByteOffset, BitOffset);
//         }
//         // Dequant
//         constexpr int MASK1       = 0x80000000;
//         constexpr int MASK2       = MASK1 >> EXPONENT + MANTISSA;
//         constexpr int MASK        = MASK2 & 0x7fffffff;
//         constexpr int RIGHT_SHIFT = 5 - EXPONENT;
//         constexpr int BIAS_OFFSET = (int(1) << (5 - 1)) - (int(1) << (EXPONENT - 1));
//         constexpr int BIAS        = int(1) << BIAS_OFFSET;
//         for (int x = 0; x < 8; x++) {
//             unsigned int OUT_fp16;  // Storing fp16 in the high 16 bits.
//             OUT_fp16 = int(OUT[x]) << 24;
//             OUT_fp16 = (OUT_fp16 & 0x80000000) | ((OUT_fp16 & MASK) >> RIGHT_SHIFT);
//             OUT_fp16 = OUT_fp16 >> 16;
//             //
//             half* OUT_FP16_PTR = reinterpret_cast<half*>(&OUT_fp16);
//             OutPTR[x] = __float2half_rn(__half2float(*OUT_FP16_PTR) * (1.0f * BIAS) * __half2float(scale[(8 * i) /
//             K]));
//         }
//         //
//         OutPTR += 8;
//     }
// }
