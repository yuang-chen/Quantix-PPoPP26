#pragma once

#include "common/config.h"
#include "dequant_parallel.cuh"
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdio.h>

// the 4 fp16 weights are in the two rows.
template<int NumCenters, typename packed_type>
__device__ __forceinline__ void
FPx_FP16_LookUpTable_even(uint4* weight_fp16x8_ptr, uint32_t packed_indices_x8, const packed_type* packed_centers_ptr)
{
    constexpr uint32_t FP3x4_MASK = 0xe0e0e0e0;
    // 1110[1-1] 1110[2-1] 1110[1-3] 1110[2-3] 1110[1-0] 1110[2-0] 1110[1-2] 1110[2-2]
    //
    // 6 5 2 6 7 1 5 5
    // Load centers directly as half pointers to avoid extra conversions
    const half* curr_center_fp16 = reinterpret_cast<const half*>(packed_centers_ptr);
    half*       weight_fp16      = reinterpret_cast<half*>(weight_fp16x8_ptr);

    // Extract the 3-bit indices from each byte (bits 5-7)
    // The mask 0xE0 (11100000) extracts the top 3 bits,
    // then we shift right by 5 to get values 0-7
    uint8_t indices[8];
    // Extract 8 individual 3-bit indices (stored in bits 5-7 of each byte)
    indices[0] = (packed_indices_x8 >> 12) & 0xf;  // 1-0: 0
    indices[1] = (packed_indices_x8 >> 28) & 0xf;  // 1-1: 1
    indices[2] = (packed_indices_x8 >> 8) & 0xf;   // 2-0: 4
    indices[3] = (packed_indices_x8 >> 24) & 0xf;  // 2-1: 5

    indices[4] = (packed_indices_x8 >> 4) & 0xf;   // 1-2: 2
    indices[5] = (packed_indices_x8 >> 20) & 0xf;  // 1-3: 3
    indices[6] = (packed_indices_x8 >> 0) & 0xf;   // 2-2: 6
    indices[7] = (packed_indices_x8 >> 16) & 0xf;  // 2-3: 7

    // indices_x4 in binary: 1100, 0000 (6)[1] 01000000 (2)[3] 11100000 (7)[0] 10100000 (5)[2]
    weight_fp16[0] = curr_center_fp16[indices[0]];
    weight_fp16[1] = curr_center_fp16[indices[1]];
    weight_fp16[4] = curr_center_fp16[indices[2]];
    weight_fp16[5] = curr_center_fp16[indices[3]];

    curr_center_fp16 += NumCenters;  // Move to the next set of centers
    weight_fp16[2] = curr_center_fp16[indices[4]];
    weight_fp16[3] = curr_center_fp16[indices[5]];
    weight_fp16[6] = curr_center_fp16[indices[6]];
    weight_fp16[7] = curr_center_fp16[indices[7]];

    // // Debug print for first thread of first block
    // if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
    //     printf("Thread 0, Block 0 - Indices: [%d, %d, %d, %d, %d, %d, %d, %d]\n",
    //            indices[0],
    //            indices[1],
    //            indices[2],
    //            indices[3],
    //            indices[4],
    //            indices[5],
    //            indices[6],
    //            indices[7]);
    // }
}

// template<typename BlockConfig, int BitWidth, int NumCenters = 1 << BitWidth>
// __device__ __forceinline__ void dequant_weights_fp3_to_fp16_3bit(
//     // Output: dequantized weights in FP16
//     uint32_t __restrict__ weight_fp16_out[][THREAD_FRAGS / FP32_FP16S],
//     // Input: 1/2/4 bit segments of quantized weights
//     const uint32_t __restrict__* weight_1bit_reg,
//     const uint32_t __restrict__* weight_2bit_reg,
//     // Input: quantization centers
//     const uint32_t __restrict__ center_regs[][NumCenters / FP32_FP16S])
// {
//     using Bits = BitSegments<BitWidth>;
//     // if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 1) {
//     //     printf("USE_SEG_1BIT: %d, USE_SEG_2BIT: %d, USE_SEG_4BIT: %d\n", USE_SEG_1BIT, USE_SEG_2BIT,
//     USE_SEG_4BIT);
//     // }
//     // Setup pointers for input and output
//     uint4*       weight_fp16x8_ptr = reinterpret_cast<uint4*>(weight_fp16_out);
//     const uint4* center_fp16x8_ptr = reinterpret_cast<const uint4*>(center_regs);

//     const uint32_t* curr_bits_ptr = weight_1bit_reg;
//     const uint32_t* curr_2bit_ptr = weight_2bit_reg;
//     // uint32_t* center_fp16x8_ptr= reinterpret_cast<uint32_t*>(center_reg);

//     // recover FPx from 1/2/4 bit segments
// #pragma unroll(4)
//     for (int i = 0; i < 4; i++) {
//         uint32_t packed_indices_x8 = 0;  // Holds 4 x FP6 (24 bits) in a 32-bit word:
//         // valid bits distributed as: 1111 1100 1111 1100 1111 1100 1111 1100 = 0xfcfcfcfc

//         // Thread-local storage for packed bits
//         uint32_t local_bits_packed;
//         uint32_t local_2bit_packed;
//         // Process 1-bit segment if used
//         if (i % 4 == 0) {
//             local_bits_packed = *curr_bits_ptr;
//         }
//         packed_indices_x8 |= (local_bits_packed & 0x80808080);         // 1000 0000, 1000 0000 ,1000 0000, 1000 0000
//         packed_indices_x8 |= ((local_bits_packed & 0x40404040) >> 3);  // 1000 1000, 1000 1000 ,1000 1000, 1000 1000
//         // Advance pointer every 8 iterations or shift left for next use
//         if (i % 4 == 3)
//             curr_bits_ptr++;
//         else
//             local_bits_packed = local_bits_packed << 2;

//         // Process 2-bit segment if used
//         if (i % 2 == 0) {
//             local_2bit_packed = *curr_2bit_ptr;
//         }
//         packed_indices_x8 |= ((local_2bit_packed & 0xc0c0c0c0) >> 1);  // 1110 1000, 1110 1000 ,1110 1000, 1110 1000
//         packed_indices_x8 |= ((local_2bit_packed & 0x30303030) >> 3);  // 1110 1110, 1110 1110 ,1110 1110, 1110 1110
//         if (i % 2 == 1)
//             curr_2bit_ptr++;
//         else
//             local_2bit_packed = local_2bit_packed << 4;

//         FPx_FP16_LookUpTable_even<BitWidth>(weight_fp16x8_ptr, packed_indices_x8, center_fp16x8_ptr);

//         // udpate weight pointer every iteration
//         weight_fp16x8_ptr += 1;

//         center_fp16x8_ptr += 2;
//     }
// }

template<typename BlockConfig, typename BitSegments>
__device__ __forceinline__ void dequant_weights_even_to_fp16(
    // Output: dequantized weights in FP16
    uint32_t __restrict__ weight_fp16_out[][THREAD_FRAGS / FP32_FP16S],
    // Input: 1/2/4 bit segments of quantized weights
    const uint32_t __restrict__* weight_bits_reg,
    // Input: quantization centers
    const uint32_t __restrict__ center_regs[][BitSegments::NUM_CENTERS / FP32_FP16S])
{
    constexpr int BitWidth   = BitSegments::BIT_WIDTH;
    constexpr int NumCenters = BitSegments::NUM_CENTERS;
    // if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 1) {
    //     printf("USE_SEG_1BIT: %d, USE_SEG_2BIT: %d, USE_SEG_4BIT: %d\n", USE_SEG_1BIT, USE_SEG_2BIT, USE_SEG_4BIT);
    // }
    // Setup pointers for input and output
    using packed_type = packed_type_t<NumCenters>;

    auto weight_fp16x8_ptr  = reinterpret_cast<uint4*>(weight_fp16_out);
    auto packed_centers_ptr = reinterpret_cast<const packed_type*>(center_regs);
    auto curr_bits_ptr      = weight_bits_reg;

    // recover FPx from 1/2/4 bit segments
#pragma unroll(4)
    for (int i = 0; i < 4; i++) {
        uint32_t packed_indices_x8 = 0;  // Holds 4 x FP6 (24 bits) in a 32-bit word:
        // valid bits distributed as: 1111 1100 1111 1100 1111 1100 1111 1100 = 0xfcfcfcfc

        // Thread-local storage for packed bits
        uint32_t local_bits_packed;
        // uint32_t local_2bit_packed;
        // // Process 1-bit segment if used
        // if (i % 4 == 0) {
        //     local_bits_packed = *curr_bits_ptr;
        // }
        // packed_indices_x8 |= (local_bits_packed & 0x80808080);         // 1000 0000, 1000 0000 ,1000 0000, 1000 0000
        // packed_indices_x8 |= ((local_bits_packed & 0x40404040) >> 3);  // 1000 1000, 1000 1000 ,1000 1000, 1000 1000
        // // Advance pointer every 8 iterations or shift left for next use
        // if (i % 4 == 3)
        //     curr_bits_ptr++;
        // else
        //     local_bits_packed = local_bits_packed << 2;

        if constexpr (BitWidth == 2) {
            // Process 2-bit segment if used
            if (i % 2 == 0) {
                local_bits_packed = *curr_bits_ptr;
            }
            packed_indices_x8 |= ((local_bits_packed & 0xc0c0c0c0) >> 2);  // 1100 0000, 1100 0000 ,1100 0000, 1100 0000
            packed_indices_x8 |= ((local_bits_packed & 0x30303030) >> 4);  // 1100 1100, 1100 1100 ,1100 1100, 1100 1100
            if (i % 2 == 1)
                curr_bits_ptr++;
            else
                local_bits_packed = local_bits_packed << 4;
        }
        if constexpr (BitWidth == 4) {
            // Process 2-bit segment if used
            packed_indices_x8 = *curr_bits_ptr;

            curr_bits_ptr++;
        }
        FPx_FP16_LookUpTable_even<NumCenters>(weight_fp16x8_ptr, packed_indices_x8, packed_centers_ptr);

        // udpate weight pointer every iteration
        weight_fp16x8_ptr += 1;
        packed_centers_ptr += 2;
    }
}

template<typename BlockConfig, typename BitSegments>
__device__ __forceinline__ void
copy_weights_S2R_dequant_even(uint32_t weights_reg[][THREAD_FRAG_FP32],
                              uint32_t* __restrict__ qweight_smem,
                              const u_int32_t __restrict__ centers_reg[][BitSegments::NUM_CENTERS / FP32_FP16S])
{
    uint32_t gweight_reg[BitSegments::BIT_WIDTH];  // NO double buffer
    load_weight_slice_S2R<BitSegments::BIT_WIDTH>(gweight_reg, qweight_smem, 0);
    dequant_weights_even_to_fp16<BlockConfig, BitSegments>(weights_reg, gweight_reg, centers_reg);
}

// template<int Exponent, int Mantissa>
// __device__ __forceinline__ void dequant_weights_fp6_to_fp16(
//     // Output: dequantized weights in FP16
//     uint32_t __restrict__ weight_fp16_out[][4],
//     // Input: 1/2/4 bit segments of quantized weights
//     uint32_t __restrict__* weight_1bit_reg,
//     uint32_t __restrict__* weight_2bit_reg,
//     uint32_t __restrict__* weight_4bit_reg,
//     // Input: quantization scales
//     uint32_t* scale_reg)
// {
//     // Calculate bit widths and determine which segments are used
//     constexpr int BitWidth     = 1 + Exponent + Mantissa;  // Total bits per FP6 value
//     constexpr int USE_SEG_1BIT = BitWidth & 1;             // Use 1-bit segment if total bits is odd
//     constexpr int USE_SEG_2BIT = BitWidth & 2;             // Use 2-bit segment if total bits includes 2's place
//     constexpr int USE_SEG_4BIT = BitWidth & 4;             // Use 4-bit segment if total bits includes 4's place

//     // Setup pointers for input and output
//     uint32_t* packed_scaled_FP16_ptr = reinterpret_cast<uint32_t*>(weight_fp16_out);
//     uint32_t* curr_bits_ptr          = weight_1bit_reg;
//     uint32_t* curr_2bit_ptr          = weight_2bit_reg;
//     uint32_t* curr_4bit_ptr          = weight_4bit_reg;
//     half*     scale_ptr              = reinterpret_cast<half*>(scale_reg);

//     // recover FPx from 1/2/4 bit segments
// #pragma unroll(8)
//     for (int i = 0; i < 8; i++) {
//         uint32_t PackedFP16x4 = 0;  // Holds 4 x FP6 (24 bits) in a 32-bit word:
//         // valid bits distributed as: 1111 1100 1111 1100 1111 1100 1111 1100 = 0xfcfcfcfc

//         uint32_t tmp = 0;  // Temporary storage for segment processing

//         // Process 1-bit segment if used
//         if (USE_SEG_1BIT) {
//             tmp = (*curr_bits_ptr) & 0x80808080;    // Extract top bits from 4 bytes, 1000 0000 1000 0000 ...
//             PackedFP16x4 |= tmp >> (BitWidth & 0);  // tmp >> 0, for BitWidth = 6
//             // Advance pointer every 8 iterations or shift left for next use
//             if (i % 8 == 7)
//                 curr_bits_ptr++;
//             else
//                 (*curr_bits_ptr) = (*curr_bits_ptr) << 1;
//         }

//         // Process 2-bit segment if used
//         if (USE_SEG_2BIT) {
//             tmp = (*curr_2bit_ptr) & 0xc0c0c0c0;    // Extract top 2 bits from 4 bytes, 1100 0000 1100 0000 ...
//             PackedFP16x4 |= tmp >> (BitWidth & 1);  // tmp >> 0, for BitWidth = 6
//             // Advance pointer every 4 iterations or shift left for next use
//             if (i % 4 == 3)
//                 curr_2bit_ptr++;
//             else
//                 (*curr_2bit_ptr) = (*curr_2bit_ptr) << 2;
//         }
//         // Process 4-bit segment if used
//         if (USE_SEG_4BIT) {
//             tmp = (*curr_4bit_ptr) & 0xf0f0f0f0;    // Extract top 4 bits from 4 bytes, 1111 0000, 1111 0000 ...
//             PackedFP16x4 |= tmp >> (BitWidth & 3);  // tmp >> 2, for BitWidth = 6
//             // Advance pointer every 2 iterations or shift left for next use
//             if (i % 2 == 1)
//                 curr_4bit_ptr++;
//             else
//                 (*curr_4bit_ptr) = (*curr_4bit_ptr) << 4;
//         }

// The complete dequantization process is:
//  FPx_FP16_Cast_4Way: FP6 → FP16 (format conversion)
//  MultScale: Apply scale (restore magnitude)
// #ifdef DEBUG_MODE
//         static int counter = 0;
//         if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && counter <= 2) {
//             printf("iteration %d, Thread %d, PackedFP16x4: %u\n", i, threadIdx.x, PackedFP16x4);
//             printf("PackedFP16x4 in binary: ");
//             for (int j = 31; j >= 0; j--) {
//                 printf("%d", (PackedFP16x4 >> j) & 1);
//             }
//             printf("\n");
//             counter++;
//         }
// #endif
//         //  convert 4 packed FP6 values to 4 FP16, with 2 FP16 values in each 32-bit word
//         uint32_t PackedFP16Pair_1, PackedFP16Pair_2;
//         FPx_FP16_Cast_4Way<Exponent, Mantissa>(&PackedFP16x4, &PackedFP16Pair_1, &PackedFP16Pair_2);

//         // Apply quantization scales and store results
//         *packed_scaled_FP16_ptr = MultScale<Exponent, Mantissa>(PackedFP16Pair_1, scale_ptr[0]);
//         packed_scaled_FP16_ptr += 1;
//         *packed_scaled_FP16_ptr = MultScale<Exponent, Mantissa>(PackedFP16Pair_2, scale_ptr[1]);
//         packed_scaled_FP16_ptr += 1;

//         // Update scale pointer every 2 iterations
//         if (i % 2 == 1)
//             scale_ptr += 2;
//     }
// }