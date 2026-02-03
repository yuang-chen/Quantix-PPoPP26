#pragma once

#include "memory/global.cuh"

template<typename BlockConfig, int BitWidth>
__device__ __forceinline__ void copy_weight_tile_G2S(uint32_t* __restrict__ weight_1bit_smem_dst,
                                                     uint32_t* __restrict__ weight_2bit_smem_dst,
                                                     const uint4* weight_1bit_gmem_src,
                                                     const uint4* weight_2bit_gmem_src,
                                                     uint32_t     enable_copy)
{
    using Bits = BitSegments<BitWidth>;

    copy_weight_segment_G2S<SMEM_WARP_1BIT>(weight_1bit_smem_dst, weight_1bit_gmem_src, enable_copy);

    copy_weight_segment_G2S<SMEM_WARP_2BIT>(weight_2bit_smem_dst, weight_2bit_gmem_src, enable_copy);
}