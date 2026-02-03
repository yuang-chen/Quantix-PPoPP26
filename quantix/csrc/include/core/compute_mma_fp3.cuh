#pragma once

#include <assert.h>

#include "common/config.h"
#include "core/mma_ptx.cuh"
#include "memory/shared_fp3.cuh"
#include "quantization/gpu/dequant_parallel_fp3.cuh"

template<typename BlockConfig, int BitWidth, int NumCentersRow = 1 << BitWidth>
__device__ __forceinline__ void
compute_matrix_slice_3bit(float accums_reg[][THREAD_FRAGS],           // 8
                          uint32_t (*weights_reg)[THREAD_FRAG_FP32],  // 4
                          uint32_t (*activs_reg)[THREAD_FRAG_FP32],   // 4
                          uint32_t* __restrict__ weight_1bit_smem,
                          uint32_t* __restrict__ weight_2bit_smem,
                          half (*__restrict__ activ_smem)[BlockConfig::WARP_K + ALIGN_8],
                          uint32_t centers_reg[][NumCentersRow / FP32_FP16S],
                          int      slice_id)  // writing slice[slice_id] to registers, k=0 -> slice_id=1 for prefetching
{
    using Bits = BitSegments<BitWidth>;
    // Double buffering configuration:
    // - num_weight_reg_sets: Number of register sets for matrix A (4 sets for 4 MMA tensors per row)
    // - num_activ_reg_sets: Number of register sets for matrix B (1, 1, 2, 4) - COL_MMAS = 1,2,4,8
    const int num_weight_reg_sets = BlockConfig::ROW_MMAS;  // 4
    const int num_activ_reg_sets  = (BlockConfig::COL_MMAS == 1) ? 1 : BlockConfig::COL_MMAS / 2;

    // Cast output accumulator to uint32 for tensor core operations
    // Registers for accumulated FP32 results
    uint32_t(*accum_curr)[THREAD_FRAGS] = reinterpret_cast<uint32_t(*)[THREAD_FRAGS]>(accums_reg);

    // Double buffer pointer setup:
    // - a_curr/b_curr: Points to current buffer being used for computation
    // - a_next/b_next: Points to buffer being loaded with next slice data
    uint32_t(*weights_compute_buffer)[THREAD_FRAG_FP32] = weights_reg;
    uint32_t(*weights_load_buffer)[THREAD_FRAG_FP32]    = weights_reg;
    uint32_t(*activs_compute_buffer)[THREAD_FRAG_FP32]  = activs_reg;
    uint32_t(*activs_load_buffer)[THREAD_FRAG_FP32]     = activs_reg;

    // Double buffer switching based on slice_id:
    // - Odd slice_id: Read from first half, write to second half
    // - Even slice_id: Read from second half, write to first half
    if (slice_id % 2 == 1) {
        activs_load_buffer += num_activ_reg_sets;  // Point to second half for writing
        weights_load_buffer += num_weight_reg_sets;
    }
    else {
        activs_compute_buffer += num_activ_reg_sets;  // Point to second half for reading
        weights_compute_buffer += num_weight_reg_sets;
    }

    // Matrix multiplication using tensor cores:
    // - Outer loop: Iterates over row MMA tensors (4 iterations)
    // - Inner loop: Processes column MMA tensors based on configuration (1, 2, 4, 8)
    // if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0) {
    //     printf("BlockConfig::COL_MMAS = %d\n", BlockConfig::COL_MMAS);
    // }

#pragma unroll
    for (int i = 0; i < BlockConfig::ROW_MMAS; i++) {  // i < 4
        if constexpr (BlockConfig::COL_MMAS == 1) {
            // if (reinterpret_cast<uint32_t*>(weights_compute_buffer)
            //     >= reinterpret_cast<uint32_t*>(weights_reg) + sizeof(weights_reg) / sizeof(uint32_t)) {
            //     printf("ILLEGAL WEIGHT ACCESS:, weights_compute_buffer=%p, weights_reg=%p\n", weights_compute_buffer,
            //     weights_reg);
            // }
            // if (activs_compute_buffer >= activs_reg + sizeof(activs_reg) / sizeof(activs_reg[0])) {
            //     printf("ILLEGAL ACTIV ACCESS: activs_compute_buffer=%p, activs_reg=%p\n", activs_compute_buffer,
            //     activs_reg);
            // }
            // Single MMA tensor per warp column case
            MMA_FP16_M16N8K16(accum_curr[i], weights_compute_buffer[i], activs_compute_buffer[0]);
        }
        else {
            // Multiple MMA tensors per warp column case
#pragma unroll
            for (int j = 0; j < BlockConfig::COL_MMAS / 2; j++) {  // j < 1,2,4
                /*
                 *   with row_mma = 4, col_mma = 4:
                 *   8 columns - j = 0
                 *        [MMA1 (16x8)] [MMA2 (16x8)]  ← activs_compute_buffer[0] and activs_compute_buffer[0]+2
                 *   16   [............][............]  ← weights_compute_buffer[0], writes to accum_curr[0] and
                 * accum_curr[0]+4 rows [............][............]  ← weights_compute_buffer[1], writes to
                 * accum_curr[1] and accum_curr[1]+4
                 *        [............][............]  ← weights_compute_buffer[2], writes to accum_curr[2] and
                 * accum_curr[2]+4
                 *        [............][............]  ← weights_compute_buffer[3], writes to accum_curr[3] and
                 * accum_curr[3]+4 Next 8 columns - j = 1 [MMA1 (16x8)] [MMA2 (16x8)]  ← activs_compute_buffer[1] and
                 * activs_compute_buffer[1]+2 16   [............][............]  ← weights_compute_buffer[0], writes to
                 * accum_curr[4] and accum_curr[4]+4 rows [............][............]  ← weights_compute_buffer[1],
                 * writes to accum_curr[5] and accum_curr[5]+4
                 *        [............][............]  ← weights_compute_buffer[2], writes to accum_curr[6] and
                 * accum_curr[6]+4
                 *        [............][............]  ← weights_compute_buffer[3], writes to accum_curr[7] and
                 * accum_curr[7]+4
                 */
                MMA_FP16_M16N8K16(
                    accum_curr[i + j * BlockConfig::ROW_MMAS], weights_compute_buffer[i], activs_compute_buffer[j]);
                MMA_FP16_M16N8K16(accum_curr[i + j * BlockConfig::ROW_MMAS] + 4,
                                  weights_compute_buffer[i],
                                  activs_compute_buffer[j] + 2);
            }
        }
    }

    // Load next slice data into write buffers
    // Registers to store FP6 fragments for a slice (64*16) of A matrix => 32 FP6 per thread => 6 register per thread;
    // uint32_t weight_1bit[1];  // NO double buffer
    // uint32_t weight_2bit[2];  // NO double buffer
    // uint32_t weight_4bit[4];  // NO double buffer

    // // Load quantized weights from shared memory based on active segments
    // if (Bits::USE_1BIT)
    //     copy_bit_S2R<1>(weight_1bit, weight_1bit_smem, slice_id);
    // if (Bits::USE_2BIT)
    //     copy_bit_S2R<2>(weight_2bit, weight_2bit_smem, slice_id);
    // if (Bits::USE_4BIT)
    //     copy_bit_S2R<4>(weight_4bit, weight_4bit_smem, slice_id);
    uint32_t  weight_reg[BitWidth];
    uint32_t* weight_1bit_reg = weight_reg;                    // NO double buffer
    uint32_t* weight_2bit_reg = weight_reg + Bits::SIZE_1BIT;  // NO double buffer

    //? for slice 1, 2, 3, weight_1bit_smem: weight_1bit_smem_curr
    //? for slice 0,       weight_1bit_smem: weight_1bit_smem_next
    load_weight_slice_S2R<BitWidth>(weight_1bit_reg, weight_2bit_reg, weight_1bit_smem, weight_2bit_smem, slice_id);

    // SIMT Dequant: dequantizing FP6 to FP16 at register level, dequantizing a slice each time
    dequant_weights_fp3_to_fp16_3bit<BlockConfig, BitWidth>(
        weights_load_buffer, weight_1bit_reg, weight_2bit_reg, centers_reg);

    // Load next B matrix slice into write buffer
    copy_activations_S2R<BlockConfig>(activs_load_buffer, activ_smem, slice_id);  // Loading B from shared to registers
}
