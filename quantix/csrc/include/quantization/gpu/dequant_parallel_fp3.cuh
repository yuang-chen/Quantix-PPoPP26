#pragma once

#include "common/config.h"
#include "dequant_parallel.cuh"
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdio.h>

template<int BitWidth>
__device__ __forceinline__ void FPx_FP16_LookUpTable_3bit(uint2* __restrict__ weight_fp16x4_ptr,
                                                          uint32_t packed_indices_x4,
                                                          const uint4* __restrict__ center_fp16x8_ptr)
{
    const half* base_center = reinterpret_cast<const half*>(center_fp16x8_ptr);
    half*       weight_ptr  = reinterpret_cast<half*>(weight_fp16x4_ptr);

    // Process two 4-element chunks using vectorized loads
    // 1110 -> e0
    uint32_t indices_lo = packed_indices_x4 & 0xF000F000;
    uint32_t indices_hi = (packed_indices_x4 << 8) & 0xF000F000;

    // Direct index calculation using bitfield extraction
    const uint16_t idx0 = (indices_lo >> 13) & 0x1F;
    const uint16_t idx1 = (indices_lo >> 29) & 0x1F;
    const uint16_t idx2 = (indices_hi >> 13) & 0x1F;
    const uint16_t idx3 = (indices_hi >> 29) & 0x1F;

    // Coalesced memory access pattern
    weight_ptr[0] = base_center[idx0];
    weight_ptr[1] = base_center[idx1];
    weight_ptr[2] = base_center[idx2 + 8];  // Offset to next center group
    weight_ptr[3] = base_center[idx3 + 8];
}

// the 4 fp16 weights are in the two rows.
template<int BitWidth>
__device__ __forceinline__ void
FPx_FP16_LookUpTable_compact(uint4* weight_fp16x8_ptr, uint32_t packed_indices_x8, const uint4* center_fp16x8_ptr)
{
    constexpr uint32_t FP3x4_MASK = 0xe0e0e0e0;
    // 1110[1-1] 1110[2-1] 1110[1-3] 1110[2-3] 1110[1-0] 1110[2-0] 1110[1-2] 1110[2-2]
    //
    // 6 5 2 6 7 1 5 5
    // Load centers directly as half pointers to avoid extra conversions
    const half* curr_center_fp16 = reinterpret_cast<const half*>(center_fp16x8_ptr);
    half*       weight_fp16      = reinterpret_cast<half*>(weight_fp16x8_ptr);

    // Extract the 3-bit indices from each byte (bits 5-7)
    // The mask 0xE0 (11100000) extracts the top 3 bits,
    // then we shift right by 5 to get values 0-7
    uint8_t indices[8];
    // Extract 8 individual 3-bit indices (stored in bits 5-7 of each byte)
    indices[0] = (packed_indices_x8 >> 13) & 0x7;  // 1-0: 0
    indices[1] = (packed_indices_x8 >> 29) & 0x7;  // 1-1: 1
    indices[2] = (packed_indices_x8 >> 9) & 0x7;   // 2-0: 4
    indices[3] = (packed_indices_x8 >> 25) & 0x7;  // 2-1: 5

    indices[4] = (packed_indices_x8 >> 5) & 0x7;   // 1-2: 2
    indices[5] = (packed_indices_x8 >> 21) & 0x7;  // 1-3: 3
    indices[6] = (packed_indices_x8 >> 1) & 0x7;   // 2-2: 6
    indices[7] = (packed_indices_x8 >> 17) & 0x7;  // 2-3: 7

    // indices_x4 in binary: 1100, 0000 (6)[1] 01000000 (2)[3] 11100000 (7)[0] 10100000 (5)[2]
    weight_fp16[0] = curr_center_fp16[indices[0]];
    weight_fp16[1] = curr_center_fp16[indices[1]];
    weight_fp16[4] = curr_center_fp16[indices[2]];
    weight_fp16[5] = curr_center_fp16[indices[3]];

    curr_center_fp16 += 8;  // Move to the next set of centers
    weight_fp16[2] = curr_center_fp16[indices[4]];
    weight_fp16[3] = curr_center_fp16[indices[5]];
    weight_fp16[6] = curr_center_fp16[indices[6]];
    weight_fp16[7] = curr_center_fp16[indices[7]];
}

// the 4 fp16 weights are in the two rows.
template<int BitWidth>
__device__ __forceinline__ void
FPx_FP16_LookUpTable_compact_wrong(uint4* weight_fp16x8_ptr, uint32_t packed_indices_x8, const uint4* center_fp16x8_ptr)
{
    constexpr uint32_t FP3x4_MASK = 0xe0e0e0e0;
    // 1110[1-1] 1110[2-1] 1110[1-3] 1110[2-3] 1110[1-0] 1110[2-0] 1110[1-2] 1110[2-2]
    //
    // 6 5 2 6 7 1 5 5
    // Load centers directly as half pointers to avoid extra conversions
    const half* curr_center_fp16 = reinterpret_cast<const half*>(center_fp16x8_ptr);
    half*       weight_fp16      = reinterpret_cast<half*>(weight_fp16x8_ptr);

    // Extract the 3-bit indices from each byte (bits 5-7)
    // The mask 0xE0 (11100000) extracts the top 3 bits,
    // then we shift right by 5 to get values 0-7
    uint8_t indices[8];
    // Extract 8 individual 3-bit indices (stored in bits 5-7 of each byte)
    indices[0] = (packed_indices_x8 >> 1) & 0x7;   // 1-0: 0
    indices[1] = (packed_indices_x8 >> 5) & 0x7;   // 1-1: 1
    indices[2] = (packed_indices_x8 >> 9) & 0x7;   // 2-0: 4
    indices[3] = (packed_indices_x8 >> 13) & 0x7;  // 2-1: 5

    indices[4] = (packed_indices_x8 >> 17) & 0x7;  // 1-2: 2
    indices[5] = (packed_indices_x8 >> 21) & 0x7;  // 1-3: 3
    indices[6] = (packed_indices_x8 >> 25) & 0x7;  // 2-2: 6
    indices[7] = (packed_indices_x8 >> 29) & 0x7;  // 2-3: 7

    // 1110[7] 1110[6] 1110[3] 1110[2] 1110[5] 1110[4] 1110[1] 1110[0]

    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        printf("packed_indices_x8: 0x%08x, binary: ", packed_indices_x8);
        for (int bit = 31; bit >= 0; bit--) {
            printf("%d", (packed_indices_x8 >> bit) & 1);
            if (bit % 4 == 0 && bit > 0)
                printf(" ");
        }
        printf("\n");
        printf("Indices: %d %d %d %d %d %d %d %d\n",
               indices[0],
               indices[1],
               indices[2],
               indices[3],
               indices[4],
               indices[5],
               indices[6],
               indices[7]);
    }
    // indices_x4 in binary: 1100, 0000 (6)[1] 01000000 (2)[3] 11100000 (7)[0] 10100000 (5)[2]
    weight_fp16[0] = curr_center_fp16[indices[0]];
    weight_fp16[1] = curr_center_fp16[indices[1]];
    weight_fp16[4] = curr_center_fp16[indices[2]];
    weight_fp16[5] = curr_center_fp16[indices[3]];

    curr_center_fp16 += 8;  // Move to the next set of centers
    weight_fp16[2] = curr_center_fp16[indices[4]];
    weight_fp16[3] = curr_center_fp16[indices[5]];
    weight_fp16[6] = curr_center_fp16[indices[6]];
    weight_fp16[7] = curr_center_fp16[indices[7]];
}

template<typename BlockConfig, int BitWidth, int NumCentersRow = 1 << BitWidth>
__device__ __forceinline__ void dequant_weights_fp3_to_fp16_3bit(
    // Output: dequantized weights in FP16
    uint32_t __restrict__ weight_fp16_out[][THREAD_FRAGS / FP32_FP16S],
    // Input: 1/2/4 bit segments of quantized weights
    const uint32_t __restrict__* weight_1bit_reg,
    const uint32_t __restrict__* weight_2bit_reg,
    // Input: quantization centers
    const uint32_t __restrict__ center_regs[][NumCentersRow / FP32_FP16S])
{
    using Bits = BitSegments<BitWidth>;
    // if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 1) {
    //     printf("USE_SEG_1BIT: %d, USE_SEG_2BIT: %d, USE_SEG_4BIT: %d\n", USE_SEG_1BIT, USE_SEG_2BIT, USE_SEG_4BIT);
    // }
    // Setup pointers for input and output
    uint4*       weight_fp16x8_ptr = reinterpret_cast<uint4*>(weight_fp16_out);
    const uint4* center_fp16x8_ptr = reinterpret_cast<const uint4*>(center_regs);

    const uint32_t* curr_1bit_ptr = weight_1bit_reg;
    const uint32_t* curr_2bit_ptr = weight_2bit_reg;
    // uint32_t* center_fp16x8_ptr= reinterpret_cast<uint32_t*>(center_reg);

    // recover FPx from 1/2/4 bit segments
#pragma unroll(4)
    for (int i = 0; i < 4; i++) {
        uint32_t packed_indices_x8 = 0;  // Holds 4 x FP6 (24 bits) in a 32-bit word:
        // valid bits distributed as: 1111 1100 1111 1100 1111 1100 1111 1100 = 0xfcfcfcfc

        // Thread-local storage for packed bits
        uint32_t local_1bit_packed;
        uint32_t local_2bit_packed;
        // Process 1-bit segment if used
        if (i % 4 == 0) {
            local_1bit_packed = *curr_1bit_ptr;
        }
        packed_indices_x8 |= (local_1bit_packed & 0x80808080);         // 1000 0000, 1000 0000 ,1000 0000, 1000 0000
        packed_indices_x8 |= ((local_1bit_packed & 0x40404040) >> 3);  // 1000 1000, 1000 1000 ,1000 1000, 1000 1000
        // Advance pointer every 8 iterations or shift left for next use
        if (i % 4 == 3)
            curr_1bit_ptr++;
        else
            local_1bit_packed = local_1bit_packed << 2;

        // Process 2-bit segment if used
        if (i % 2 == 0) {
            local_2bit_packed = *curr_2bit_ptr;
        }
        packed_indices_x8 |= ((local_2bit_packed & 0xc0c0c0c0) >> 1);  // 1110 1000, 1110 1000 ,1110 1000, 1110 1000
        packed_indices_x8 |= ((local_2bit_packed & 0x30303030) >> 3);  // 1110 1110, 1110 1110 ,1110 1110, 1110 1110
        if (i % 2 == 1)
            curr_2bit_ptr++;
        else
            local_2bit_packed = local_2bit_packed << 4;

        FPx_FP16_LookUpTable_compact<BitWidth>(weight_fp16x8_ptr, packed_indices_x8, center_fp16x8_ptr);

        // udpate weight pointer every iteration
        weight_fp16x8_ptr += 1;

        center_fp16x8_ptr += 2;
    }
}

template<typename BlockConfig, int BitWidth, int NumCentersRow = 1 << BitWidth>
__device__ __forceinline__ void dequant_weights_fp3_to_fp16_3bit_correct(
    // Output: dequantized weights in FP16
    uint32_t __restrict__ weight_fp16_out[][THREAD_FRAGS / FP32_FP16S],
    // Input: 1/2/4 bit segments of quantized weights
    const uint32_t __restrict__* weight_1bit_reg,
    const uint32_t __restrict__* weight_2bit_reg,
    // Input: quantization centers
    const uint32_t __restrict__ center_regs[][NumCentersRow / FP32_FP16S])
{
    using Bits = BitSegments<BitWidth>;
    // if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 1) {
    //     printf("USE_SEG_1BIT: %d, USE_SEG_2BIT: %d, USE_SEG_4BIT: %d\n", USE_SEG_1BIT, USE_SEG_2BIT, USE_SEG_4BIT);
    // }
    // Setup pointers for input and output
    uint2*       weight_fp16x4_ptr = reinterpret_cast<uint2*>(weight_fp16_out);
    const uint4* center_fp16x8_ptr = reinterpret_cast<const uint4*>(center_regs);

    const uint32_t* curr_1bit_ptr = weight_1bit_reg;
    const uint32_t* curr_2bit_ptr = weight_2bit_reg;
    // uint32_t* center_fp16x8_ptr= reinterpret_cast<uint32_t*>(center_reg);

    // recover FPx from 1/2/4 bit segments
#pragma unroll(8)
    for (int i = 0; i < 8; i++) {
        uint32_t packed_indices_x4 = 0;  // Holds 4 x FP6 (24 bits) in a 32-bit word:
        // valid bits distributed as: 1111 1100 1111 1100 1111 1100 1111 1100 = 0xfcfcfcfc

        uint32_t tmp = 0;  // Temporary storage for segment processing
        // Thread-local storage for packed bits
        uint32_t local_1bit_packed;
        uint32_t local_2bit_packed;
        // Process 1-bit segment if used
        if (i % 8 == 0) {
            local_1bit_packed = *curr_1bit_ptr;
        }
        tmp = local_1bit_packed & 0x80808080;        // 1000 0000, 1000 0000 ,1000 0000, 1000 0000
        packed_indices_x4 |= tmp >> (BitWidth & 0);  // tmp >> 0, for BitWidth = 6
        // Advance pointer every 8 iterations or shift left for next use
        if (i % 8 == 7)
            curr_1bit_ptr++;
        else
            local_1bit_packed = local_1bit_packed << 1;

        // Process 2-bit segment if used
        if (i % 4 == 0) {
            local_2bit_packed = *curr_2bit_ptr;
        }
        tmp = local_2bit_packed & 0xc0c0c0c0;        // Extract top 2 bits from 4 bytes
        packed_indices_x4 |= tmp >> (BitWidth & 1);  // tmp >> 1, for BitWidth = 6
        // Advance pointer every 4 iterations or shift left for next use
        if (i % 4 == 3)
            curr_2bit_ptr++;
        else
            local_2bit_packed = local_2bit_packed << 2;

        FPx_FP16_LookUpTable_3bit<BitWidth>(weight_fp16x4_ptr, packed_indices_x4, center_fp16x8_ptr);

        // udpate weight pointer every iteration
        weight_fp16x4_ptr += 1;

        //  Update center pointer every 2 iterations
        if (i % 2 == 1) {
            center_fp16x8_ptr += 2;
        }
    }
}

template<typename BlockConfig, int BitWidth, int NumCentersRow = 1 << BitWidth>
__device__ __forceinline__ void dequant_weights_fp3_to_fp16_fast(
    // Output: dequantized weights in FP16
    uint32_t __restrict__ weight_fp16_out[][THREAD_FRAGS / FP32_FP16S],
    // Input: 1/2/4 bit segments of quantized weights
    const uint32_t __restrict__* weight_1bit_reg,
    const uint32_t __restrict__* weight_2bit_reg,
    // Input: quantization centers
    const uint32_t __restrict__ center_regs[][NumCentersRow / FP32_FP16S])
{
    using Bits = BitSegments<BitWidth>;
    // if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 1) {
    //     printf("USE_SEG_1BIT: %d, USE_SEG_2BIT: %d, USE_SEG_4BIT: %d\n", USE_SEG_1BIT, USE_SEG_2BIT, USE_SEG_4BIT);
    // }
    // Setup pointers for input and output
    uint4*       weight_fp16x8_ptr = reinterpret_cast<uint4*>(weight_fp16_out);
    const uint4* center_fp16x8_ptr = reinterpret_cast<const uint4*>(center_regs);

    const uint32_t* curr_1bit_ptr = weight_1bit_reg;
    const uint32_t* curr_2bit_ptr = weight_2bit_reg;

    // recover FPx from 1/2/4 bit segments
#pragma unroll(4)
    for (int i = 0; i < 4; i++) {
        uint32_t packed_indices_x8 = 0;  // Holds 8 x FP3 (24 bits) in a 32-bit word:
        // valid bits distributed as: 1110 1110 1110 1110 1110 1110 1110 1110 = 0xeeeeeeee

        uint32_t tmp = 0;  // Temporary storage for segment processing
        // Thread-local storage for packed bits
        uint32_t local_1bit_packed;
        uint32_t local_2bit_packed;

        // Process 1-bit segment if used
        if (i % 4 == 0) {
            local_1bit_packed = *curr_1bit_ptr;
        }
        packed_indices_x8 = local_1bit_packed & 0x80808080;  // 1100 0000, 1100 0000 ,1100 0000, 1100 0000
        packed_indices_x8 |= ((local_1bit_packed & 0x40404040) >> 3);
        //  packed_indices_x8 |= tmp >> (BitWidth & 0);  // tmp >> 0, for BitWidth = 6
        // Advance pointer every 4 iterations or shift left for next use
        if (i % 4 == 3) {
            curr_1bit_ptr++;
        }
        else {
            local_1bit_packed = local_1bit_packed << 2;
        }

        // Process 2-bit segment if used
        if (i % 2 == 0) {
            local_2bit_packed = *curr_2bit_ptr;
        }
        tmp = local_2bit_packed & 0xc0c0c0c0;  // 1111 0000, 1111 0000 ,1111 0000, 1111 0000
        packed_indices_x8 |= (tmp >> 1);
        packed_indices_x8 |= ((local_2bit_packed & 0x30303030) >> 3);
        // Advance pointer every 2 iterations or shift left for next use
        if (i % 2 == 1) {
            curr_2bit_ptr++;
        }
        else {
            local_2bit_packed = local_2bit_packed << 4;
        }
        FPx_FP16_LookUpTable_compact<BitWidth>(weight_fp16x8_ptr, packed_indices_x8, center_fp16x8_ptr);

        // udpate weight pointer every iteration
        weight_fp16x8_ptr += 1;

        center_fp16x8_ptr += 2;
    }
}