#pragma once

#include <common/config.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdio.h>

/*
 * Converts 4 FPx values packed in a 32-bit word to 2 32-bit words, each containing 2 FP16 values.
 *
 * Template Parameters:
 *   Exponent - Number of exponent bits in FPx format
 *   Mantissa - Number of mantissa bits in FPx format
 *
 * Parameters:
 *   In   - Input pointer to 32-bit word containing 4 packed FPx values
 *   Out1 - Output pointer for first FP16 pair
 *   Out2 - Output pointer for second FP16 pair
 *
 * The function:
 * 1. Extracts sign bits and value bits from input word
 * 2. Shifts value bits to align with FP16 format
 * 3. Combines sign and value bits to form FP16 pairs
 * 4. Processes first 2 values into Out1 and last 2 values into Out2
 */
//
template<int Exponent, int Mantissa>
__device__ __forceinline__ void FPx_FP16_Cast_4Way(uint32_t* In, uint32_t* Out1, uint32_t* Out2)
{
    constexpr int      BitWidth        = 1 + Exponent + Mantissa;  // 4
    constexpr uint32_t RIGHT_SHIFT     = 5 - Exponent;
    constexpr uint32_t SIGN_MASK       = 0x80008000;                     // 1000 0000 0000 0000 1000 0000 0000 0000
    constexpr uint32_t LEFT_FILL       = (~0U) << (32 - BitWidth);       // 1111 0000 0000 0000 0000 0000 0000 0000
    constexpr uint32_t VALUE_MASK      = LEFT_FILL & 0x7fffffff;         // 0111 0000 0000 0000 0000 0000 0000 0000
    constexpr uint32_t TWO_VALUES_MASK = VALUE_MASK | VALUE_MASK >> 16;  // 0111 0000 0000 0000 0111 0000 0000 0000
    // values mask: 0111 0000 0000 0000 0111 0000 0000 0000
    // In: 4 bytes, the 1st and 3rd bytes are for out1, the 2nd and 4th bytes are for out2
    // two elements for out1 is in the 1st, 3rd bytes
    // two elements for out2 is in the 2nd, 4th bytes
    // Extract sign bit for first FP16 value
    *Out1 = *In & SIGN_MASK;
    // Extract mantissa and exponent bits, shift right to align with FP16 format, and combine with sign
    *Out1 |= ((*In) & TWO_VALUES_MASK) >> RIGHT_SHIFT;

    // Shift input left by 8 bits to process next pair of values
    *In = (*In) << 8;
    // Extract sign bit for second FP16 value
    *Out2 = *In & SIGN_MASK;
    // Extract mantissa and exponent bits, shift right to align with FP16 format, and combine with sign
    *Out2 |= ((*In) & TWO_VALUES_MASK) >> RIGHT_SHIFT;
}

/*
 * Multiplies a pair of FP16 values by a scale factor, applying bias correction.
 *
 * Template Parameters:
 *   Exponent - Number of exponent bits in original FPx format
 *   Mantissa - Number of mantissa bits in original FPx format
 *
 * Parameters:
 *   PackedFP16Pair - Two FP16 values packed into a 32-bit word
 *   Scale - Scale factor to multiply the values by
 *
 * Returns:
 *   32-bit word containing two scaled FP16 values
 *
 * Implementation Details:
 * 1. Calculates bias correction factor:
 *    - BIAS_OFFSET = FP16_bias - FPx_bias
 *    - FP16_bias = 2^(5-1)-1 = 15
 *    - FPx_bias = 2^(Exponent-1)-1
 * 2. Reinterprets input as two FP16 values
 * 3. For each value:
 *    - Multiplies by bias correction
 *    - Multiplies by provided scale factor
 * 4. Packs scaled values back into 32-bit word
 */
template<int Exponent, int Mantissa>
__device__ __forceinline__ uint32_t MultScale(uint32_t PackedFP16Pair, half Scale)
{
    // Calculate bias correction based on difference between FP16 and FPx exponent bits
    constexpr int BIAS_OFFSET = (int(1) << (5 - 1)) - (int(1) << (Exponent - 1));  // 16 - 4 = 12, Exponent = 3
    constexpr int BIAS        = int(1) << BIAS_OFFSET;                             // 1<<12 = 4096

    // Reinterpret packed FP16 pair as individual half values
    half* FP16_1 = reinterpret_cast<half*>(&PackedFP16Pair);
    half* FP16_2 = FP16_1 + 1;

    // Setup output buffer
    uint32_t output;
    half*    output_half_ptr = reinterpret_cast<half*>(&output);
#ifdef DEBUG_MODE
    static int scale_counter = 0;
    // Print FP16_1 and Scale values for first thread of first block
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && scale_counter <= 2) {
        printf("FP16_1: %f, FP16_2: %f, Scale: %f\n",
               __half2float(__hmul(*FP16_1, __float2half(1.0f * BIAS))),
               __half2float(__hmul(*FP16_2, __float2half(1.0f * BIAS))),
               __half2float(Scale));
        scale_counter++;
    }
#endif
    // Scale each value and apply bias correction
    output_half_ptr[0] = __hmul(__hmul(*FP16_1, __float2half(1.0f * BIAS)), Scale);
    output_half_ptr[1] = __hmul(__hmul(*FP16_2, __float2half(1.0f * BIAS)), Scale);

    return output;
}

// Option 2: Using union
union UChar4 {
    uint32_t raw;
    uint8_t  vec[4];
};

// the 4 fp16 weights are in the two rows.
template<int BitWidth>
__device__ __forceinline__ void
FPx_FP16_LookUpTable_original(uint2* weight_fp16x4_ptr, uint32_t packed_indices_x4, const uint4* center_fp16x8_ptr)
{
    constexpr uint32_t FPx_MASK     = (~0U) << (32 - BitWidth);
    constexpr uint32_t TWO_FPx_MASK = FPx_MASK | (FPx_MASK >> 16);
    // constexpr uint32_t FOUR_FPx_MASK = TWO_FPx_MASK | (TWO_FPx_MASK >> 16);

    // Load centers directly as half pointers to avoid extra conversions
    const half* curr_center_fp16 = reinterpret_cast<const half*>(center_fp16x8_ptr);
    half*       weight_fp16      = reinterpret_cast<half*>(weight_fp16x4_ptr);

    // 7, 6, 5, 2
    // indices_x4 in binary: 11000000 (6)[1] 01000000 (2)[3] 11100000 (7)[0] 10100000 (5)[2]

// Process all elements in one go using vectorized operations
#pragma unroll
    for (int i = 0; i < 2; i++) {
        uint32_t two_indices = (packed_indices_x4 << (i * 8)) & TWO_FPx_MASK;

        // the 1st and 3rd bytes are the indices are mapped to
        // the 1st and 2nd output elements
        two_indices >>= 13;
        uint16_t* idx_ptr = reinterpret_cast<uint16_t*>(&two_indices);
        curr_center_fp16 += i * 8;
        uint16_t idx1 = *idx_ptr;
        uint16_t idx2 = *(idx_ptr + 1);

        weight_fp16[2 * i]     = curr_center_fp16[idx1];
        weight_fp16[2 * i + 1] = curr_center_fp16[idx2];
    }
}

// Each thread handles 8 FP16 weight elements per MMA, with 4 MMA_ROW per thread,
// so total 32 FP16 elements per thread

/*
 * Dequantizes 32 FP6 values in parallel, processing 4 values at a time.
 *
 * Template Parameters:
 *   Exponent - Number of exponent bits in FP6 format
 *   Mantissa - Number of mantissa bits in FP6 format
 *
 * Parameters:
 *   Reg - Output array of registers to store dequantized FP16 values
 *   weight_1bit_smem - Input pointer to 1-bit segment of quantized weights
 *   weight_2bit_smem - Input pointer to 2-bit segment of quantized weights
 *   weight_4bit_smem - Input pointer to 4-bit segment of quantized weights
 *   Scales - Input pointer to quantization scales
 *
 * Implementation Details:
 * - Processes 32 FP6 values in 8 iterations of 4 values
 * - 4 MMA rows, 8 values per MMA row
 * - Each FP6 value is split across 1-bit, 2-bit and 4-bit segments
 * - Segments are combined and converted to FP16 format
 * - Results are scaled using quantization factors
 */

template<int Exponent, int Mantissa>
__device__ __forceinline__ void dequant_weights_fp6_to_fp16(
    // Output: dequantized weights in FP16
    uint32_t __restrict__ weight_fp16_out[][4],
    // Input: 1/2/4 bit segments of quantized weights
    uint32_t __restrict__* weight_1bit_reg,
    uint32_t __restrict__* weight_2bit_reg,
    uint32_t __restrict__* weight_4bit_reg,
    // Input: quantization scales
    uint32_t* scale_reg)
{
    // Calculate bit widths and determine which segments are used
    constexpr int BitWidth     = 1 + Exponent + Mantissa;  // Total bits per FP6 value
    constexpr int USE_SEG_1BIT = BitWidth & 1;             // Use 1-bit segment if total bits is odd
    constexpr int USE_SEG_2BIT = BitWidth & 2;             // Use 2-bit segment if total bits includes 2's place
    constexpr int USE_SEG_4BIT = BitWidth & 4;             // Use 4-bit segment if total bits includes 4's place

    // Setup pointers for input and output
    uint32_t* packed_scaled_FP16_ptr = reinterpret_cast<uint32_t*>(weight_fp16_out);
    uint32_t* curr_1bit_ptr          = weight_1bit_reg;
    uint32_t* curr_2bit_ptr          = weight_2bit_reg;
    uint32_t* curr_4bit_ptr          = weight_4bit_reg;
    half*     scale_ptr              = reinterpret_cast<half*>(scale_reg);

    // recover FPx from 1/2/4 bit segments
#pragma unroll(8)
    for (int i = 0; i < 8; i++) {
        uint32_t PackedFP16x4 = 0;  // Holds 4 x FP6 (24 bits) in a 32-bit word:
        // valid bits distributed as: 1111 1100 1111 1100 1111 1100 1111 1100 = 0xfcfcfcfc

        uint32_t tmp = 0;  // Temporary storage for segment processing

        // Process 1-bit segment if used
        if (USE_SEG_1BIT) {
            tmp = (*curr_1bit_ptr) & 0x80808080;    // Extract top bits from 4 bytes, 1000 0000 1000 0000 ...
            PackedFP16x4 |= tmp >> (BitWidth & 0);  // tmp >> 0, for BitWidth = 6
            // Advance pointer every 8 iterations or shift left for next use
            if (i % 8 == 7)
                curr_1bit_ptr++;
            else
                (*curr_1bit_ptr) = (*curr_1bit_ptr) << 1;
        }

        // Process 2-bit segment if used
        if (USE_SEG_2BIT) {
            tmp = (*curr_2bit_ptr) & 0xc0c0c0c0;    // Extract top 2 bits from 4 bytes, 1100 0000 1100 0000 ...
            PackedFP16x4 |= tmp >> (BitWidth & 1);  // tmp >> 0, for BitWidth = 6
            // Advance pointer every 4 iterations or shift left for next use
            if (i % 4 == 3)
                curr_2bit_ptr++;
            else
                (*curr_2bit_ptr) = (*curr_2bit_ptr) << 2;
        }
        // Process 4-bit segment if used
        if (USE_SEG_4BIT) {
            tmp = (*curr_4bit_ptr) & 0xf0f0f0f0;    // Extract top 4 bits from 4 bytes, 1111 0000, 1111 0000 ...
            PackedFP16x4 |= tmp >> (BitWidth & 3);  // tmp >> 2, for BitWidth = 6
            // Advance pointer every 2 iterations or shift left for next use
            if (i % 2 == 1)
                curr_4bit_ptr++;
            else
                (*curr_4bit_ptr) = (*curr_4bit_ptr) << 4;
        }

// The complete dequantization process is:
//  FPx_FP16_Cast_4Way: FP6 → FP16 (format conversion)
//  MultScale: Apply scale (restore magnitude)
#ifdef DEBUG_MODE
        static int counter = 0;
        if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && counter <= 2) {
            printf("iteration %d, Thread %d, PackedFP16x4: %u\n", i, threadIdx.x, PackedFP16x4);
            printf("PackedFP16x4 in binary: ");
            for (int j = 31; j >= 0; j--) {
                printf("%d", (PackedFP16x4 >> j) & 1);
            }
            printf("\n");
            counter++;
        }
#endif
        //  convert 4 packed FP6 values to 4 FP16, with 2 FP16 values in each 32-bit word
        uint32_t PackedFP16Pair_1, PackedFP16Pair_2;
        FPx_FP16_Cast_4Way<Exponent, Mantissa>(&PackedFP16x4, &PackedFP16Pair_1, &PackedFP16Pair_2);

        // Apply quantization scales and store results
        *packed_scaled_FP16_ptr = MultScale<Exponent, Mantissa>(PackedFP16Pair_1, scale_ptr[0]);
        packed_scaled_FP16_ptr += 1;
        *packed_scaled_FP16_ptr = MultScale<Exponent, Mantissa>(PackedFP16Pair_2, scale_ptr[1]);
        packed_scaled_FP16_ptr += 1;

        // Update scale pointer every 2 iterations
        if (i % 2 == 1)
            scale_ptr += 2;
    }
}

template<typename BlockConfig, int BitWidth, int NumCentersRow = 1 << BitWidth>
__device__ __forceinline__ void
dequant_weights_fp3_to_fp16_opt(uint32_t __restrict__ weight_fp16_out[][THREAD_FRAGS / FP32_FP16S],
                                const uint32_t __restrict__* weight_1bit_reg,
                                const uint32_t __restrict__* weight_2bit_reg,
                                const uint32_t __restrict__ center_regs[][NumCentersRow / FP32_FP16S])
{
    constexpr uint32_t MASK_1BIT  = 0x80808080;
    constexpr uint32_t MASK_2BIT  = 0xC0C0C0C0;
    constexpr uint32_t SHIFT_2BIT = BitWidth & 1;

    uint2*       weight_ptr = reinterpret_cast<uint2*>(weight_fp16_out);
    const uint4* centers    = reinterpret_cast<const uint4*>(center_regs);

    // Preload all segment data into registers
    uint32_t seg1 = *weight_1bit_reg;
    uint32_t seg2 = *weight_2bit_reg;

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        // Bit extraction without branching
        uint32_t indices = (seg1 & MASK_1BIT) | ((seg2 & MASK_2BIT) >> SHIFT_2BIT);

        // Shift segments for next iteration
        seg1 = __funnelshift_l(seg1, seg1, 1);
        seg2 = __funnelshift_l(seg2, seg2, 2);

        // Process 4 elements per call
        FPx_FP16_LookUpTable<BitWidth>(weight_ptr++, indices, centers);

        // Update center pointer every 2 iterations using ternary
        centers += (i & 1) ? 2 : 0;
    }
}

template<typename BlockConfig, int BitWidth, int NUM_CENTERS = 1 << BitWidth>
__device__ __forceinline__ void dequant_weights_fp3_to_fp16(
    // Output: dequantized weights in FP16
    uint32_t __restrict__ weight_fp16_out[][THREAD_FRAGS / FP32_FP16S],
    // Input: 1/2/4 bit segments of quantized weights
    const uint32_t __restrict__* weight_1bit_reg,
    const uint32_t __restrict__* weight_2bit_reg,
    const uint32_t __restrict__* weight_4bit_reg,
    // Input: quantization centers
    const uint32_t __restrict__ center_regs[][NUM_CENTERS / FP32_FP16S])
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
    const uint32_t* curr_4bit_ptr = weight_4bit_reg;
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
        uint32_t local_4bit_packed;
        // Process 1-bit segment if used
        if constexpr (Bits::USE_1BIT) {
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
        }

        // Process 2-bit segment if used
        if constexpr (Bits::USE_2BIT) {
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
        }

        // Process 4-bit segment if used
        if constexpr (Bits::USE_4BIT) {
            if (i % 2 == 0) {
                local_4bit_packed = *curr_4bit_ptr;
            }
            tmp = local_4bit_packed & 0xf0f0f0f0;        // Extract top 4 bits from 4 bytes
            packed_indices_x4 |= tmp >> (BitWidth & 3);  // tmp >> 2, for BitWidth = 6
            // Advance pointer every 2 iterations or shift left for next use
            if (i % 2 == 1)
                curr_4bit_ptr++;
            else
                local_4bit_packed = local_4bit_packed << 4;
        }
#ifdef DEBUG_MODE
        static int counter = 0;
        if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && counter <= 2) {
            printf("iteration %d, Thread %d, packed_indices_x4: %u\n", i, threadIdx.x, packed_indices_x4);
            printf("packed_indices_x4 in binary: ");
            for (int j = 31; j >= 0; j--) {
                printf("%d", (packed_indices_x4 >> j) & 1);
            }
            printf("\n");
            counter++;
        }
#endif
        FPx_FP16_LookUpTable_original<BitWidth>(weight_fp16x4_ptr, packed_indices_x4, center_fp16x8_ptr);

        // udpate weight pointer every iteration
        weight_fp16x4_ptr += 1;

        //  Update center pointer every 2 iterations
        if (i % 2 == 1) {
            center_fp16x8_ptr += 2;
        }
    }
}

union Short2 {
    uint32_t u32;
    short    s16[2];
};

// the 4 fp16 weights are in the two rows.
template<int BitWidth, int NumCentersRow = 1 << BitWidth>
__device__ __forceinline__ void
FPx_FP16_LookUpTable_smem(uint2* weight_fp16x4_ptr, uint32_t packed_indices_x4, const uint4* center_fp16x8_ptr)
{
    constexpr uint32_t FPx_MASK     = (~0U) << (32 - BitWidth);
    constexpr uint32_t TWO_FPx_MASK = FPx_MASK | (FPx_MASK >> 16);
    // constexpr uint32_t FOUR_FPx_MASK = TWO_FPx_MASK | (TWO_FPx_MASK >> 16);

    // Load centers directly as half pointers to avoid extra conversions
    const half* center_fp16 = reinterpret_cast<const half*>(center_fp16x8_ptr);
    half*       weight_fp16 = reinterpret_cast<half*>(weight_fp16x4_ptr);

    // 7, 6, 5, 2
    // indices_x4 in binary: 11000000 (6)[1] 01000000 (2)[3] 11100000 (7)[0] 10100000 (5)[2]

// Process all elements in one go using vectorized operations
#pragma unroll
    for (int i = 0; i < 2; i++) {
        uint32_t two_indices = (packed_indices_x4 << (i * 8)) & TWO_FPx_MASK;
#ifdef DEBUG_MODE
        static int dequant_counter = 0;
        if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 4 && dequant_counter <= 2) {
            printf("TWO_FPx_MASK in binary: ");
            for (int i = 31; i >= 0; i--) {
                printf("%d", (TWO_FPx_MASK >> i) & 1);
            }
            printf("\n");
            printf("indices_x4 in binary: ");
            for (int i = 31; i >= 0; i--) {
                printf("%d", (two_indices >> i) & 1);
            }
            printf("\n");
            printf("Packed Indices x4: %u\n", two_indices);
            dequant_counter++;
        }
#endif

        // the bytes[0] and bytes[2] from the indices_x4 are mapped to
        // the 1st and 2nd output elements

        // uint16_t* idx_ptr = reinterpret_cast<uint16_t*>(&two_indices);
        // uint16_t  idx1    = *idx_ptr;
        // uint16_t  idx2    = *(idx_ptr + 1);
        Short2 idx = {two_indices >>= 13};
        center_fp16 += i * 8;  // move to next 64 centers

        // Short2 idx             = {two_indices >>= 13};
        weight_fp16[2 * i]     = center_fp16[idx.s16[0]];
        weight_fp16[2 * i + 1] = center_fp16[idx.s16[1]];

#ifdef DEBUG_MODE
        dequant_counter = 0;
        if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 4 && dequant_counter <= 2) {
            printf("First 8 elements of center_fp16: ");
            for (int j = 0; j < 8; j++) {
                printf("%.4f ", __half2float(center_fp16[j]));
            }
            printf("\n");

            printf("idx1: %d, idx2: %d\n", int(idx.s16[0]), int(idx.s16[1]));

            printf("1st Index: %d (Binary: ", idx.s16[0]);
            for (int j = 15; j >= 0; j--) {
                printf("%d", (idx.s16[0] >> j) & 1);
            }
            printf("), Center Value: %.4f\n", __half2float(center_fp16[idx.s16[0]]));

            printf("2nd Index: %d (Binary: ", idx.s16[1]);
            for (int j = 15; j >= 0; j--) {
                printf("%d", (idx.s16[1] >> j) & 1);
            }
            printf("), Center Value: %.4f\n\n", __half2float(center_fp16[idx.s16[1]]));
            dequant_counter++;
        }
#endif
    }
}

template<typename BlockConfig, int BitWidth, int NumCentersRow = 1 << BitWidth>
__device__ __forceinline__ void dequant_weights_fp3_to_fp16_smem(
    // Output: dequantized weights in FP16
    uint32_t __restrict__ weight_fp16_reg[][THREAD_FRAGS / FP32_FP16S],
    // Input: 1/2/4 bit segments of quantized weights
    const uint32_t __restrict__* weight_1bit_reg,
    const uint32_t __restrict__* weight_2bit_reg,
    const uint32_t __restrict__* weight_4bit_reg,
    // Input: quantization centers
    const half __restrict__* center_smem)
{
    using Bits = BitSegments<BitWidth>;

    const int lane_id = threadIdx.x % WARP_SIZE;
    // in thread-frag distribution, there are 8 subgroups, each subgroup has 4 threads
    // each subgroup has two batches of centers, which are 8x2=16 centers = 2 unint4
    const int subgroup_idx = lane_id / 4;
    // const int center_offset = subgroup_idx * 8;
    // const uint4* center_fp16x8_ptr = reinterpret_cast<const uint4*>(center_smem)  center_offset;

    const half* center_ptr = center_smem + subgroup_idx * 8 * NumCentersRow;  // 2 uint4 = 8 halfs
    // if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 4) {
    //     printf("USE_SEG_1BIT: %d, USE_SEG_2BIT: %d, USE_SEG_4BIT: %d\n", USE_SEG_1BIT, USE_SEG_2BIT, USE_SEG_4BIT);
    // }
    // Setup pointers for input and output
    const uint4* center_fp16x8_ptr = reinterpret_cast<const uint4*>(center_ptr);
    uint2*       weight_fp16x4_ptr = reinterpret_cast<uint2*>(weight_fp16_reg);

    const uint32_t* curr_1bit_ptr = weight_1bit_reg;
    const uint32_t* curr_2bit_ptr = weight_2bit_reg;
    const uint32_t* curr_4bit_ptr = weight_4bit_reg;
    // uint32_t* center_fp16x8_ptr= reinterpret_cast<uint32_t*>(center_reg);

    // recover FPx from 1/2/4 bit segments
    // 8 rows per thread
#pragma unroll(BlockConfig::ROW_MMAS * 2)
    for (int i = 0; i < BlockConfig::ROW_MMAS * 2; i++) {
        uint32_t packed_indices_x4 = 0;  // Holds 4 x FP6 (24 bits) in a 32-bit word:
        // valid bits distributed as: 1111 1100 1111 1100 1111 1100 1111 1100 = 0xfcfcfcfc

        uint32_t tmp = 0;  // Temporary storage for segment processing
        // Thread-local storage for packed bits
        uint32_t local_1bit_packed;
        uint32_t local_2bit_packed;
        uint32_t local_4bit_packed;
        // Process 1-bit segment if used
        if constexpr (Bits::USE_1BIT) {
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
        }

        // Process 2-bit segment if used
        if constexpr (Bits::USE_2BIT) {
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
        }

        // Process 4-bit segment if used
        if constexpr (Bits::USE_4BIT) {
            if (i % 2 == 0) {
                local_4bit_packed = *curr_4bit_ptr;
            }
            tmp = local_4bit_packed & 0xf0f0f0f0;        // Extract top 4 bits from 4 bytes
            packed_indices_x4 |= tmp >> (BitWidth & 3);  // tmp >> 2, for BitWidth = 6
            // Advance pointer every 2 iterations or shift left for next use
            if (i % 2 == 1)
                curr_4bit_ptr++;
            else
                local_4bit_packed = local_4bit_packed << 4;
        }

        FPx_FP16_LookUpTable_smem<BitWidth>(weight_fp16x4_ptr, packed_indices_x4, center_fp16x8_ptr);

        // udpate weight pointer every iteration
        weight_fp16x4_ptr += 1;
        if (i % 2 == 1) {
            center_fp16x8_ptr += 2;
        }
    }
}