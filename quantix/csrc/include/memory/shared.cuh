#pragma once
#include <assert.h>

#include "common/config.h"
#include "core/mma_ptx.cuh"
#include "quantization/gpu/dequant_parallel.cuh"

/*
 * Copies data from shared memory to registers for a fragment of matrix A.
 *
 * Template Parameters:
 *   NUM_INT_PER_THREAD - Number of 32-bit integers each thread will copy from shared memory to registers
 *
 * Parameters:
 *   Reg - Array of registers to store the copied data
 *   weight_smem - Pointer to the shared memory source
 *   slice_id - Identifier for the slice of data to be copied
 *
 * Implementation Details:
 * - Adjusts the shared memory pointer (weight_smem) based on the slice_id and number of integers per thread
 * - Each thread in a warp (32 threads) copies NUM_INT_PER_THREAD 32-bit integers from shared memory to registers
 * - Uses unrolled loop to perform the copy operation
 *
 * Memory Access Pattern:
 * - Shared memory offset = slice_id * (NUM_INT_PER_THREAD * WARP_SIZE)
 * - Each thread copies NUM_INT_PER_THREAD 32-bit integers from shared memory to its registers
 */
template<int NUM_INT_PER_THREAD>  // 1, 2, 4
__device__ __forceinline__ void copy_bit_S2R(uint32_t weight_reg[], uint32_t* weight_smem, int slice_id)
{
    // Adjust shared memory pointer based on slice_id and number of integers per thread
    weight_smem += slice_id * (NUM_INT_PER_THREAD * WARP_SIZE);

    // Get thread's lane ID within warp (0-31)
    int lane_id = threadIdx.x % WARP_SIZE;

// Unrolled loop to copy data from shared memory to registers
#pragma unroll
    for (int i = 0; i < NUM_INT_PER_THREAD; i++) {
        weight_reg[i] = weight_smem[lane_id + i * WARP_SIZE];
    }
}

template<int BIT_WIDTH>
__device__ __forceinline__ void load_weight_slice_S2R(
    // Output registers
    uint32_t* weight_1bit_reg,
    uint32_t* weight_2bit_reg,
    uint32_t* weight_4bit_reg,
    // Input shared memory
    const uint32_t* weight_1bit_smem,
    const uint32_t* weight_2bit_smem,
    const uint32_t* weight_4bit_smem,
    // Offset in shared memory
    int slice_id)
{
    using Bits = BitSegments<BIT_WIDTH>;

    // Get thread's position within warp
    const int lane_id = threadIdx.x % WARP_SIZE;

    // Handle 1-bit segment
    if constexpr (Bits::USE_1BIT) {
        const int       segment_offset = slice_id * WARP_SIZE;
        const uint32_t* smem           = weight_1bit_smem + segment_offset;
        weight_1bit_reg[0]             = smem[lane_id];
    }

    // Handle 2-bit segment
    if constexpr (Bits::USE_2BIT) {
        const int       segment_offset = slice_id * (Bits::SIZE_2BIT * WARP_SIZE);
        const uint32_t* smem           = weight_2bit_smem + segment_offset;

#pragma unroll
        for (int elem_idx = 0; elem_idx < Bits::SIZE_2BIT; elem_idx++) {
            const int smem_offset     = lane_id + elem_idx * WARP_SIZE;
            weight_2bit_reg[elem_idx] = smem[smem_offset];
        }
    }

    // Handle 4-bit segment
    if constexpr (Bits::USE_4BIT) {
        const int       segment_offset = slice_id * (Bits::SIZE_4BIT * WARP_SIZE);
        const uint32_t* smem           = weight_4bit_smem + segment_offset;

#pragma unroll
        for (int elem_idx = 0; elem_idx < Bits::SIZE_4BIT; elem_idx++) {
            const int smem_offset     = lane_id + elem_idx * WARP_SIZE;
            weight_4bit_reg[elem_idx] = smem[smem_offset];
        }
    }
}

template<int BIT_WIDTH>
__device__ __forceinline__ void load_weight_slice_S2R(
    // Output registers
    uint32_t* qweight_reg,
    // Input shared memory
    const uint32_t* qweight_smem,
    // Offset in shared memory
    int slice_id)
{
    // Get thread's position within warp
    const int lane_id = threadIdx.x % WARP_SIZE;

    // Handle 2-bit segment
    const int       segment_offset    = slice_id * (BIT_WIDTH * WARP_SIZE);
    const uint32_t* qweight_smem_curr = qweight_smem + segment_offset;

#pragma unroll
    for (int elem_idx = 0; elem_idx < BIT_WIDTH; elem_idx++) {
        const int smem_offset = lane_id + elem_idx * WARP_SIZE;
        qweight_reg[elem_idx] = qweight_smem_curr[smem_offset];
    }
}

template<typename BlockConfig, int BitWidth, int NumCenters = 1 << BitWidth>
__device__ __forceinline__ void
copy_weights_S2R_dequant(uint32_t weights_reg[][THREAD_FRAG_FP32],
                         uint32_t* __restrict__ weight_1bit_smem,
                         uint32_t* __restrict__ weight_2bit_smem,
                         uint32_t* __restrict__ weight_4bit_smem,
                         const uint32_t __restrict__ centers_reg[][NumCenters / FP32_FP16S])
{
    // Writing registers
    // Registers to store FP6 fragments for a slice (64*16) of A matrix => 32 FP6 per thread => 6 register per thread;
    uint32_t weight_1bit_reg[1];  // NO double buffer
    uint32_t weight_2bit_reg[2];  // NO double buffer
    uint32_t weight_4bit_reg[4];  // NO double buffer

    load_weight_slice_S2R<BitWidth>(
        weight_1bit_reg, weight_2bit_reg, weight_4bit_reg, weight_1bit_smem, weight_2bit_smem, weight_4bit_smem, 0);

    dequant_weights_fp3_to_fp16<BlockConfig, BitWidth>(
        weights_reg, weight_1bit_reg, weight_2bit_reg, weight_4bit_reg, centers_reg);
}

/*
 * Loads matrix B data from shared memory into registers for matrix multiplication.
 *
 * Template Parameters:
 *   BlockConfig - Configuration class defining tiling parameters
 *
 * Parameters:
 *   activs_reg - Output register array to store loaded matrix B data
 *   activ_smem - Input shared memory pointer to matrix B data with padding
 *   slice_id - ID of the current slice being processed
 *
 * Implementation Details:
 * - Uses ldmatrix PTX instruction to efficiently load matrix fragments
 * - Handles both single tensor (COL_MMAS=1) and multiple tensor cases
 * - For single tensor: Loads 2 32-bit registers per thread using ldmatrix.x2
 * - For multiple tensors: Loads 4 32-bit registers per thread using ldmatrix.x4
 * - Each warp processes a portion of columns based on warp_start_col
 * - Thread mapping:
 *   - col = (lane_id%8) + (lane_id/16)*8  -> Maps threads to matrix columns
 *   - row = (lane_id%16)/8 * 8            -> Maps threads to matrix rows
 */
template<typename BlockConfig>
__device__ __forceinline__ void
copy_activations_S2R(uint32_t (*activs_reg)[THREAD_FRAG_FP32],                 // Register array for activations
                     const half (*activ_smem)[BlockConfig::WARP_K + ALIGN_8],  // Shared memory array
                     const int slice_id)

{
// Verify tiling configuration in debug mode
#ifdef DEBUG_MODE
    static_assert((BlockConfig::COL_MMAS == 1) || (BlockConfig::COL_MMAS % 2 == 0));
#endif

    // Calculate thread indices and offsets
    const int warpId  = threadIdx.x / WARP_SIZE;
    int       lane_id = threadIdx.x % WARP_SIZE;
    int       WARP_j  = warpId % BlockConfig::COL_WARPS;
    // Calculate starting column for this warp's processing
    int warp_start_col = BlockConfig::COL_MMAS * MMA_N * WARP_j;

#ifdef DEBUG_MODE
    assert(warp_start_col == 0);
#endif

    // Calculate thread's position in the matrix
    //     Visual Pattern:
    // [Threads 0-7]:   row 0, cols 0-7; [Threads 16-23]: row 0, cols 8-15
    // [Threads 8-15]:  row 8, cols 0-7; [Threads 24-31]: row 8, cols 8-15
    int col = (lane_id % 8) + (lane_id / 16) * 8;  // Interleaved column mapping
    int row = (lane_id % 16) / 8 * 8;              // Row mapping with 8-element grouping

    // Convert shared memory pointer to raw address for PTX assembly
    uint32_t smem_local_ptr =
        static_cast<uint32_t>(__cvta_generic_to_shared(&activ_smem[warp_start_col + col][slice_id * MMA_M + row]));

    if (BlockConfig::COL_MMAS == 1) {
        // Single tensor case: Load 2x32-bit registers
        LDMATRIX_X2_M8N8_B16(activs_reg[0], smem_local_ptr);
    }
    else {
// Multiple tensor case: Load 4x32-bit registers per iteration
#pragma unroll
        for (int i = 0; i < BlockConfig::COL_MMAS / 2; i++) {
            LDMATRIX_X4_M8N8_B16(activs_reg[i], smem_local_ptr);
            // Advance pointer to next tensor group
            smem_local_ptr += 16 * (BlockConfig::WARP_K + ALIGN_8) * sizeof(half);
        }
    }
}

template<typename BlockConfig>
__device__ __forceinline__ void store_accum_reg_to_shared(float accum_smem[][BlockConfig::BLOCK_M + ALIGN_4],
                                                          float accums_reg[][THREAD_FRAGS])
{
    const int lane_id         = threadIdx.x % WARP_SIZE;
    const int warpId          = threadIdx.x / WARP_SIZE;
    int       warp_row_offset = warpId * (MMA_M * BlockConfig::ROW_MMAS);
#pragma unroll
    for (int i = 0; i < BlockConfig::ROW_MMAS; i++) {
#pragma unroll
        for (int j = 0; j < BlockConfig::COL_MMAS; j++) {  // Dealing with one 16*8 Tensor
            int RegSetID          = i + (j / 2) * BlockConfig::ROW_MMAS;
            int RegOffset         = (j % 2) * (THREAD_FRAGS / 2);
            int Tensor_row_offset = warp_row_offset + i * MMA_M;
            int Tensor_col_offset = j * MMA_N;
#pragma unroll
            for (int r = 0; r < THREAD_FRAGS / 2; r++) {
                int row_offset = lane_id / 4;
                if (r >= 2)
                    row_offset += 8;
                int col_offset = (lane_id % 4) * 2;
                if (r % 2 == 1)
                    col_offset += 1;
                accum_smem[Tensor_col_offset + col_offset][Tensor_row_offset + row_offset] =
                    accums_reg[RegSetID][r + RegOffset];
            }
        }
    }
}

template<typename BlockConfig>
__device__ __forceinline__ void load_accum_reg_from_shared(float       accums_reg[][THREAD_FRAGS],
                                                           const float accum_smem[][BlockConfig::BLOCK_M + ALIGN_4])
{
    const int lane_id         = threadIdx.x % WARP_SIZE;
    const int warpId          = threadIdx.x / WARP_SIZE;
    int       warp_row_offset = warpId * (MMA_M * BlockConfig::ROW_MMAS);
#pragma unroll
    for (int i = 0; i < BlockConfig::ROW_MMAS; i++) {
#pragma unroll
        for (int j = 0; j < BlockConfig::COL_MMAS; j++) {
            int RegSetID          = i + (j / 2) * BlockConfig::ROW_MMAS;
            int RegOffset         = (j % 2) * (THREAD_FRAGS / 2);
            int Tensor_row_offset = warp_row_offset + i * MMA_M;
            int Tensor_col_offset = j * MMA_N;
#pragma unroll
            for (int r = 0; r < THREAD_FRAGS / 2; r++) {
                int row_offset = lane_id / 4;
                if (r >= 2)
                    row_offset += 8;
                int col_offset = (lane_id % 4) * 2;
                if (r % 2 == 1)
                    col_offset += 1;
                accums_reg[RegSetID][r + RegOffset] =
                    accum_smem[Tensor_col_offset + col_offset][Tensor_row_offset + row_offset];
            }
        }
    }
}

/*
 * Extracts quantization scales from shared memory into registers for each thread in a warp.
 *
 * Parameters:
 *   uint32_t scales_reg[4]; - Output array of uint32_t registers to store the scales
 *   WARP_SPTR_Scales - Input pointer to shared memory containing FP16 scales
 *
 * Implementation Details:
 * - Each thread loads one uint32_t value from shared memory based on its lane ID
 * - Uses warp shuffle operations to distribute values across threads:
 *   - All threads participate (mask 0xffffffff)
 *   - Width of 4 creates 4 sub-warps of 8 threads each
 *   - Each thread gets 4 scale values from threads 0-3 within its sub-warp
 *
 * Memory Access Pattern:
 * - Shared memory: Coalesced read of one uint32_t per thread
 * - Register output: Each thread gets same 4x2 scale values as others in its sub-warp
 */
__device__ __forceinline__ void extract_scales_S2R(uint32_t* Scales, half* WARP_SPTR_Scales)
{
    // Get thread's lane ID within warp (0-31)
    int lane_id = threadIdx.x % WARP_SIZE;

    // Cast shared memory pointer to uint32_t for 32-bit loads
    uint32_t* SPTR_uint = reinterpret_cast<uint32_t*>(WARP_SPTR_Scales);

    // Each thread loads one uint32_t value based on its lane ID
    uint32_t tmpReg = SPTR_uint[lane_id];

// Distribute values to all threads using warp shuffles
#pragma unroll
    for (int i = 0; i < 4; i++) {
        // Shuffle operation:
        // - 0xffffffff mask means all threads participate
        // - Source lane i (0-3) within each sub-warp of 4 threads
        Scales[i] = __shfl_sync(0xffffffff, tmpReg, i, 4);
    }
}

// Thread 0: tmpReg = 1.0
// Thread 1: tmpReg = 2.0
// Thread 2: tmpReg = 3.0
// Thread 3: tmpReg = 4.0
// Thread 4: tmpReg = 5.0
// Thread 5: tmpReg = 6.0
// Thread 6: tmpReg = 7.0
// Thread 7: tmpReg = 8.0
// Output:
// Threads 0-3:
// Scales[] = [1.0, 2.0, 3.0, 4.0]

// Threads 4-7:
// Scales[] = [5.0, 6.0, 7.0, 8.0]

// This pattern repeats for threads 8-15, 16-23, and 24-31

// Helper template to select packed type based on NumCenters

template<int NumCenters>
__device__ __forceinline__ void interleave_centers_S2R(uint32_t    center_regs[][NumCenters / FP32_FP16S],  // int4[8]
                                                       const half* centers_smem)
{
    const int lane_id = threadIdx.x % WARP_SIZE;

    // Select data type based on NumCenters using the helper template
    using packed_type = packed_type_t<NumCenters>;

    const packed_type* packed_centers_smem = reinterpret_cast<const packed_type*>(centers_smem);
    packed_type*       packed_centers_reg  = reinterpret_cast<packed_type*>(center_regs);

    // int subgroup_id = lane_id / 4;  // 0, 8, 16, 24
    // int sub_lane    = lane_id % 4;  // 0, 1, 2, 3

    // Load two consecutive uint4s from shared memory
    packed_type packed_tmp[2] = {packed_centers_smem[lane_id * 2], packed_centers_smem[lane_id * 2 + 1]};

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // Shuffle the entire uint4 from lane 'i' in the subgroup
        packed_type shuffled0, shuffled1;
        shuffled0.x = __shfl_sync(0xffffffff, packed_tmp[0].x, i, 4);
        shuffled0.y = __shfl_sync(0xffffffff, packed_tmp[0].y, i, 4);

        shuffled1.x = __shfl_sync(0xffffffff, packed_tmp[1].x, i, 4);
        shuffled1.y = __shfl_sync(0xffffffff, packed_tmp[1].y, i, 4);

        if constexpr (NumCenters == 8 || NumCenters == 16) {
            shuffled0.z = __shfl_sync(0xffffffff, packed_tmp[0].z, i, 4);
            shuffled0.w = __shfl_sync(0xffffffff, packed_tmp[0].w, i, 4);
            shuffled1.z = __shfl_sync(0xffffffff, packed_tmp[1].z, i, 4);
            shuffled1.w = __shfl_sync(0xffffffff, packed_tmp[1].w, i, 4);
        }

        if constexpr (NumCenters == 16) {
            shuffled0.a = __shfl_sync(0xffffffff, packed_tmp[0].a, i, 4);
            shuffled0.b = __shfl_sync(0xffffffff, packed_tmp[0].b, i, 4);
            shuffled0.c = __shfl_sync(0xffffffff, packed_tmp[0].c, i, 4);
            shuffled0.d = __shfl_sync(0xffffffff, packed_tmp[0].d, i, 4);
            shuffled1.a = __shfl_sync(0xffffffff, packed_tmp[1].a, i, 4);
            shuffled1.b = __shfl_sync(0xffffffff, packed_tmp[1].b, i, 4);
            shuffled1.c = __shfl_sync(0xffffffff, packed_tmp[1].c, i, 4);
            shuffled1.d = __shfl_sync(0xffffffff, packed_tmp[1].d, i, 4);
        }

        packed_centers_reg[i * 2]     = shuffled0;
        packed_centers_reg[i * 2 + 1] = shuffled1;
    }
    // uint4 tmp_uint4[2];
    // tmp_uint4[0] = centers_smem_uint4[lane_id * 2];
    // tmp_uint4[1] = centers_smem_uint4[lane_id * 2 + 1];

    // if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x < 4) {
    //     printf("Thread %d: tmp_uint4[0] = [%.4f, %.4f, %.4f, %.4f]\n",
    //            threadIdx.x,
    //            __half2float(reinterpret_cast<const half*>(&tmp_uint4[0])[0]),
    //            __half2float(reinterpret_cast<const half*>(&tmp_uint4[0])[1]),
    //            __half2float(reinterpret_cast<const half*>(&tmp_uint4[0])[2]),
    //            __half2float(reinterpret_cast<const half*>(&tmp_uint4[0])[3]));
    //     printf("Thread %d: tmp_uint4[1] = [%.4f, %.4f, %.4f, %.4f]\n",
    //            threadIdx.x,
    //            __half2float(reinterpret_cast<const half*>(&tmp_uint4[1])[0]),
    //            __half2float(reinterpret_cast<const half*>(&tmp_uint4[1])[1]),
    //            __half2float(reinterpret_cast<const half*>(&tmp_uint4[1])[2]),
    //            __half2float(reinterpret_cast<const half*>(&tmp_uint4[1])[3]));
    // }

    // // Broadcast values within each subgroup using shuffle
    // for (int i = 0; i < 4; i++) {
    //     uint4 broadcast_val0, broadcast_val1;
    //     // Shuffle each component separately
    //     broadcast_val0.x = __shfl_sync(0xffffffff, tmp_uint4[0].x, i, 4);
    //     broadcast_val0.y = __shfl_sync(0xffffffff, tmp_uint4[0].y, i, 4);
    //     broadcast_val0.z = __shfl_sync(0xffffffff, tmp_uint4[0].z, i, 4);
    //     broadcast_val0.w = __shfl_sync(0xffffffff, tmp_uint4[0].w, i, 4);

    //     broadcast_val1.x = __shfl_sync(0xffffffff, tmp_uint4[1].x, i, 4);
    //     broadcast_val1.y = __shfl_sync(0xffffffff, tmp_uint4[1].y, i, 4);
    //     broadcast_val1.z = __shfl_sync(0xffffffff, tmp_uint4[1].z, i, 4);
    //     broadcast_val1.w = __shfl_sync(0xffffffff, tmp_uint4[1].w, i, 4);

    //     // Store the broadcast values
    //     centers_reg_uint4[i * 2]     = broadcast_val0;
    //     centers_reg_uint4[i * 2 + 1] = broadcast_val1;
    // }
}

// Thread 0: tmpReg = [1.0, 1.1, 1.2, 1.3]
// Thread 1: tmpReg = [2.0, 2.1, 2.2, 2.3]
// Thread 2: tmpReg = [3.0, 3.1, 3.2, 3.3]
// Thread 3: tmpReg = [4.0, 4.1, 4.2, 4.3]
// Thread 4: tmpReg = [5.0, 5.1, 5.2, 5.3]
// Thread 5: tmpReg = [6.0, 6.1, 6.2, 6.3]
// Thread 6: tmpReg = [7.0, 7.1, 7.2, 7.3]
// Thread 7: tmpReg = [8.0, 8.1, 8.2, 8.3]
// Output:
// Threads 0-3:
// centers_reg[0][0-3] = [1.0, 1.1, 1.2, 1.3] centers_reg_int4[0, 1]
// centers_reg[1][0-3] = [2.0, 2.1, 2.2, 2.3] centers_reg_int4[2, 3]
// centers_reg[2][0-3] = [3.0, 3.1, 3.2, 3.3] centers_reg_int4[4, 5]
// centers_reg[3][0-3] = [4.0, 4.1, 4.2, 4.3] centers_reg_int4[6, 7]

// Threads 4-7:
// centers_reg[0][0-3] = [5.0, 5.1, 5.2, 5.3]
// centers_reg[1][0-3] = [6.0, 6.1, 6.2, 6.3]
// centers_reg[2][0-3] = [7.0, 7.1, 7.2, 7.3]
// centers_reg[3][0-3] = [8.0, 8.1, 8.2, 8.3]

template<typename BlockConfig, int BitWidth, int NumCenters = 1 << BitWidth>
__device__ __forceinline__ void copy_weights_S2R_dequant_smem(uint32_t weights_reg[][THREAD_FRAG_FP32],
                                                              const uint32_t* __restrict__ weight_1bit_smem,
                                                              const uint32_t* __restrict__ weight_2bit_smem,
                                                              const uint32_t* __restrict__ weight_4bit_smem,
                                                              const half* __restrict__ centers_smem)
{
    // Writing registers
    using Bits = BitSegments<BitWidth>;
    // Registers to store FP6 fragments for a slice (64*16) of A matrix => 32 FP6 per thread => 6 register per thread;

    uint32_t  weight_reg[Bits::SIZE_QWEIGHT];
    uint32_t* weight_1bit_reg = weight_reg;                                      // NO double buffer
    uint32_t* weight_2bit_reg = weight_reg + Bits::SIZE_1BIT;                    // NO double buffer
    uint32_t* weight_4bit_reg = weight_reg + Bits::SIZE_1BIT + Bits::SIZE_2BIT;  // NO double buffer

    load_weight_slice_S2R<BitWidth>(
        weight_1bit_reg, weight_2bit_reg, weight_4bit_reg, weight_1bit_smem, weight_2bit_smem, weight_4bit_smem, 0);

    dequant_weights_fp3_to_fp16_smem<BlockConfig, BitWidth>(
        weights_reg, weight_1bit_reg, weight_2bit_reg, weight_4bit_reg, centers_smem);
}

template<int SMEM_SIZE_PER_WARP>
__device__ __forceinline__ uint32_t* __restrict__ configure_single_weight_smem_ptrs(uint32_t* weight_smem,
                                                                                    int       tile_id_k,
                                                                                    int       offset)
{
    return weight_smem + ((tile_id_k + offset) % PIPELINE_LEVEL) * SMEM_SIZE_PER_WARP / 4 * 4;
}

template<typename BlockConfig, int BitWidth>
__device__ __forceinline__ void configure_weight_smem_ptrs(uint32_t* __restrict__& weight_1bit_buffer,
                                                           uint32_t* __restrict__& weight_2bit_buffer,
                                                           uint32_t* __restrict__& weight_4bit_buffer,
                                                           uint32_t*               weight_1bit_smem,
                                                           uint32_t*               weight_2bit_smem,
                                                           uint32_t*               weight_4bit_smem,
                                                           int                     tile_id_k,
                                                           int                     offset)
{
    using Bits = BitSegments<BitWidth>;

    if constexpr (Bits::USE_1BIT) {
        // weight_1bit_buffer = weight_1bit_smem + ((tile_id_k + offset) % PIPELINE_LEVEL) * SMEM_WARP_1BIT / 4 * 4;
        weight_1bit_buffer = configure_single_weight_smem_ptrs<SMEM_WARP_1BIT>(weight_1bit_smem, tile_id_k, offset);
    }
    if constexpr (Bits::USE_2BIT) {
        // weight_2bit_buffer = weight_2bit_smem + ((tile_id_k + offset) % PIPELINE_LEVEL) * SMEM_WARP_2BIT / 4 * 4;
        weight_2bit_buffer = configure_single_weight_smem_ptrs<SMEM_WARP_2BIT>(weight_2bit_smem, tile_id_k, offset);
    }
    if constexpr (Bits::USE_4BIT) {
        weight_4bit_buffer = configure_single_weight_smem_ptrs<SMEM_WARP_4BIT>(weight_4bit_smem, tile_id_k, offset);
    }
}

template<typename BlockConfig>
__device__ __forceinline__ half (*__restrict__ configure_single_activ_smem_ptrs(
    half (*activ_smem)[BlockConfig::WARP_K + ALIGN_8], int tile_id_k, int offset))[BlockConfig::WARP_K + ALIGN_8]
{
    return activ_smem + ((tile_id_k + offset) % PIPELINE_LEVEL) * BlockConfig::BLOCK_N;
}

template<typename BlockConfig>
__device__ __forceinline__ void
configure_activ_smem_ptrs(half (*__restrict__& activ_curr)[BlockConfig::WARP_K + ALIGN_8],
                          half (*__restrict__& activ_next)[BlockConfig::WARP_K + ALIGN_8],
                          half (*__restrict__& activ_prefetch)[BlockConfig::WARP_K + ALIGN_8],
                          half (*activ_smem)[BlockConfig::WARP_K + ALIGN_8],
                          int tile_id_k)
{
    activ_curr     = configure_single_activ_smem_ptrs<BlockConfig>(activ_smem, tile_id_k, 0);
    activ_next     = configure_single_activ_smem_ptrs<BlockConfig>(activ_smem, tile_id_k, 1);
    activ_prefetch = configure_single_activ_smem_ptrs<BlockConfig>(activ_smem, tile_id_k, PIPELINE_LEVEL - 1);
}
