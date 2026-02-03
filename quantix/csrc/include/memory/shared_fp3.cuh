#pragma once
#include <assert.h>

#include "quantization/gpu/dequant_parallel_fp3.cuh"
#include "shared.cuh"

template<int BIT_WIDTH>
__device__ __forceinline__ void load_weight_slice_S2R(
    // Output registers
    uint32_t* weight_1bit_reg,
    uint32_t* weight_2bit_reg,
    // Input shared memory
    const uint32_t* weight_1bit_smem,
    const uint32_t* weight_2bit_smem,
    // Offset in shared memory
    int slice_id)
{
    using Bits = BitSegments<BIT_WIDTH>;

    // Get thread's position within warp
    const int lane_id = threadIdx.x % WARP_SIZE;

    // Handle 1-bit segment
    const int       segment_offset_1bit = slice_id * WARP_SIZE;
    const uint32_t* smem_1bit           = weight_1bit_smem + segment_offset_1bit;
    weight_1bit_reg[0]                  = smem_1bit[lane_id];

    // Handle 2-bit segment
    const int       segment_offset_2bit = slice_id * (Bits::SIZE_2BIT * WARP_SIZE);
    const uint32_t* smem_2bit           = weight_2bit_smem + segment_offset_2bit;
#pragma unroll
    for (int elem_idx = 0; elem_idx < Bits::SIZE_2BIT; elem_idx++) {
        const int smem_offset     = lane_id + elem_idx * WARP_SIZE;
        weight_2bit_reg[elem_idx] = smem_2bit[smem_offset];
    }
}

template<typename BlockConfig, int BitWidth, int NumCentersRow = 1 << BitWidth>
__device__ __forceinline__ void
copy_weights_S2R_dequant_3bit(uint32_t weights_reg[][THREAD_FRAG_FP32],
                              uint32_t* __restrict__ weight_1bit_smem,
                              uint32_t* __restrict__ weight_2bit_smem,
                              const uint32_t __restrict__ centers_reg[][NumCentersRow / FP32_FP16S])
{
    // Writing registers
    // Registers to store FP6 fragments for a slice (64*16) of A matrix => 32 FP6 per thread => 6 register per thread;
    uint32_t weight_1bit_reg[1];  // NO double buffer
    uint32_t weight_2bit_reg[2];  // NO double buffer

    load_weight_slice_S2R<BitWidth>(weight_1bit_reg, weight_2bit_reg, weight_1bit_smem, weight_2bit_smem, 0);

    dequant_weights_fp3_to_fp16_3bit<BlockConfig, BitWidth>(weights_reg, weight_1bit_reg, weight_2bit_reg, centers_reg);
}
template<typename BlockConfig, int BitWidth, int NumCentersRow = 1 << BitWidth>
__device__ __forceinline__ void
copy_weights_S2R_dequant_fast(uint32_t weights_reg[][THREAD_FRAG_FP32],
                              uint32_t* __restrict__ weight_1bit_smem,
                              uint32_t* __restrict__ weight_2bit_smem,
                              const uint32_t __restrict__ centers_reg[][NumCentersRow / FP32_FP16S])
{
    // Writing registers
    // Registers to store FP6 fragments for a slice (64*16) of A matrix => 32 FP6 per thread => 6 register per thread;
    uint32_t weight_1bit_reg[1];  // NO double buffer
    uint32_t weight_2bit_reg[2];  // NO double buffer

    load_weight_slice_S2R<BitWidth>(weight_1bit_reg, weight_2bit_reg, weight_1bit_smem, weight_2bit_smem, 0);

    dequant_weights_fp3_to_fp16_fast<BlockConfig, BitWidth>(weights_reg, weight_1bit_reg, weight_2bit_reg, centers_reg);
}

template<typename BlockConfig, int BitWidth, int NumCentersRow = 1 << BitWidth>
__device__ __forceinline__ void copy_weights_S2R_dequant_smem(uint32_t weights_reg[][THREAD_FRAG_FP32],
                                                              const uint32_t* __restrict__ weight_1bit_smem,
                                                              const uint32_t* __restrict__ weight_2bit_smem,
                                                              const half* __restrict__ centers_smem)
{
    // Writing registers
    using Bits = BitSegments<BitWidth>;
    // Registers to store FP6 fragments for a slice (64*16) of A matrix => 32 FP6 per thread => 6 register per thread;

    uint32_t  weight_reg[Bits::SIZE_QWEIGHT];
    uint32_t* weight_1bit_reg = weight_reg;                    // NO double buffer
    uint32_t* weight_2bit_reg = weight_reg + Bits::SIZE_1BIT;  // NO double buffer

    load_weight_slice_S2R<BitWidth>(weight_1bit_reg, weight_2bit_reg, weight_1bit_smem, weight_2bit_smem, 0);

    dequant_weights_fp3_to_fp16_smem<BlockConfig, BitWidth>(
        weights_reg, weight_1bit_reg, weight_2bit_reg, centers_smem);
}

template<typename BlockConfig, int BitWidth>
__device__ __forceinline__ void configure_weight_smem_ptrs(uint32_t* __restrict__& weight_1bit_buffer,
                                                           uint32_t* __restrict__& weight_2bit_buffer,
                                                           uint32_t*               weight_1bit_smem,
                                                           uint32_t*               weight_2bit_smem,
                                                           int                     tile_id_k,
                                                           int                     offset)
{
    using Bits = BitSegments<BitWidth>;

    // weight_1bit_buffer = weight_1bit_smem + ((tile_id_k + offset) % PIPELINE_LEVEL) * SMEM_WARP_1BIT / 4 * 4;
    weight_1bit_buffer = configure_single_weight_smem_ptrs<SMEM_WARP_1BIT>(weight_1bit_smem, tile_id_k, offset);

    // weight_2bit_buffer = weight_2bit_smem + ((tile_id_k + offset) % PIPELINE_LEVEL) * SMEM_WARP_2BIT / 4 * 4;
    weight_2bit_buffer = configure_single_weight_smem_ptrs<SMEM_WARP_2BIT>(weight_2bit_smem, tile_id_k, offset);
}
