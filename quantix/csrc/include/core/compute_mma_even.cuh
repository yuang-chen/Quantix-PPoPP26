#pragma once

#include <assert.h>

#include "common/config.h"
#include "core/mma_ptx.cuh"
#include "memory/shared.cuh"
#include "quantization/gpu/dequant_parallel_even.cuh"

template<typename BlockConfig, typename BitSegments>
__device__ __forceinline__ void
compute_matrix_slice_even(float accums_reg[][THREAD_FRAGS],           // 8
                          uint32_t (*weights_reg)[THREAD_FRAG_FP32],  // 4
                          uint32_t (*activs_reg)[THREAD_FRAG_FP32],   // 4
                          uint32_t* __restrict__ qweight_smem,
                          half (*__restrict__ activ_smem)[BlockConfig::WARP_K + ALIGN_8],
                          uint32_t centers_reg[][BitSegments::NUM_CENTERS / FP32_FP16S],
                          int      slice_id)  // writing slice[slice_id] to registers, k=0 -> slice_id=1 for prefetching
{
    constexpr int BitWidth      = BitSegments::BIT_WIDTH;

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

    uint32_t qweight_reg[BitWidth];
    //? for slice 1, 2, 3, qweight_smem: qweight_smem_curr
    //? for slice 0,       qweight_smem: qweight_smem_next
    load_weight_slice_S2R<BitWidth>(qweight_reg, qweight_smem, slice_id);

    // SIMT Dequant: dequantizing FP6 to FP16 at register level, dequantizing a slice each time
    dequant_weights_even_to_fp16<BlockConfig, BitSegments>(weights_load_buffer, qweight_reg, centers_reg);

    // Load next B matrix slice into write buffer
    copy_activations_S2R<BlockConfig>(activs_load_buffer, activ_smem, slice_id);  // Loading B from shared to registers
}
