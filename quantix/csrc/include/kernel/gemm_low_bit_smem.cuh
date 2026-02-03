#pragma once
#include "common/config.h"
#include "core/compute_mma.cuh"
#include "memory/global.cuh"
#include "memory/shared.cuh"
#include <cstdio>

/*
 * C = A*B
 * A: row major with ahead-of-time layout transformation, FP6
 * B: col major, FP16
 * C: col major, FP16
 */
// __global__ void VecQuant3MatMulKernelNUQPerChannel(const float* __restrict__ vec,
//                                                    const int* __restrict__ mat,
//                                                    float* __restrict__ mul,
//                                                    const float* __restrict__ lookup_table,
//                                                    int height,
//                                                    int width);
template<typename BlockConfig, typename OutputDataType, int BitWidth>
__global__ void quant_gemm_low_bit_kernel_smem(const uint4*    weights,  // 4*32-bit words
                                               const half*     centers,
                                               const half*     activations,
                                               OutputDataType* accumulations,
                                               const size_t    M_Global,
                                               const size_t    N_Global,
                                               const size_t    K_Global,
                                               int             Split_K)
{
// Debug assertions to validate input dimensions
#ifdef DEBUG_MODE
    assert(K_Global % BlockConfig::BLOCK_K == 0);
    assert(M_Global % BlockConfig::BLOCK_M == 0);
    assert(gridDim.y == Split_K * (M_Global / BlockConfig::BLOCK_M));
#endif

    using Bits = BitSegments<BitWidth>;

    constexpr int NumCentersRow = 1 << BitWidth;

    const uint4* weight_1bit = weights;
    const uint4* weight_2bit = weight_1bit + M_Global * K_Global * Bits::SIZE_1BIT / UINT4_BITS;
    const uint4* weight_4bit = weight_2bit + M_Global * K_Global * Bits::SIZE_2BIT / UINT4_BITS;

    // Allocate shared memory for matrix tiles
    extern __shared__ __align__(128) half smem[];
    // Dynamic shared memory for FP16 B tiles
    constexpr int activ_tile_size = BlockConfig::WARP_K + ALIGN_8;

    constexpr int SMEM_BLOCK = (BitWidth == 3) ? SMEM_BLOCK_1BIT + SMEM_BLOCK_2BIT : SMEM_BLOCK_4BIT;

    half(*activ_smem)[activ_tile_size] = reinterpret_cast<half(*)[activ_tile_size]>(smem + SMEM_BLOCK / FP16_BYTES);
    // __shared__ half QuantScales[64 * BlockConfig::NUM_WARPS];  // Shared memory for quantization scales
    constexpr int   NumCentersBlock = BlockConfig::BLOCK_M * NumCentersRow;
    __shared__ half centers_smem[NumCentersBlock];
    // Each thread block of 4 warps processes a BLOCK_M × BLOCK_K (256 x 64) portion of the output matrix.
    // Each warp processes 64 rows (WARP_M) and 64 cols (BlockConfig::WARP_K).
    // Warp 0: Processes rows 0-63
    // Warp 1: Processes rows 64-127
    // Warp 2: Processes rows 128-191
    // Warp 3: Processes rows 192-255

    // Calculate thread block mapping with Split-K
    // batch_id determines which split of K dimension this thread block processes
    const size_t batch_id = blockIdx.y / (M_Global / BlockConfig::BLOCK_M);  // BlockConfig::BLOCK_M = 256

    // x,y coordinates map thread blocks to output matrix tiles
    // Block column index in N dimension
    const size_t block_col_idx = blockIdx.x;
    // Block row index in M dimension after accounting for Split-K
    const size_t block_row_idx = blockIdx.y % (M_Global / BlockConfig::BLOCK_M);
    // Calculate starting positions of this thread block's output tile
    const size_t tile_row_start = block_row_idx * BlockConfig::BLOCK_M;  // BLOCK_M: 256
    const size_t tile_col_start = block_col_idx * BlockConfig::BLOCK_N;  // BLOCK_N: 8, 16, 32, 64

    // Handle edge case where output tile would exceed matrix bounds
    const size_t num_cols_to_copy =
        (N_Global - tile_col_start) < BlockConfig::BLOCK_N ? (N_Global - tile_col_start) : BlockConfig::BLOCK_N;
#ifdef DEBUG_MODE
    // Print tile_col_start and num_cols_to_copy for each warp in each block
    if (threadIdx.x % WARP_SIZE == 0) {  // First thread in each warp
        printf("Block [%d, %d], Warp %d: tile_col_start = %d, num_cols_to_copy = %d\n",
               blockIdx.x,
               blockIdx.y,
               threadIdx.x / WARP_SIZE,
               static_cast<int>(tile_col_start),
               static_cast<int>(num_cols_to_copy));

        printf("block row idx: %d, block col idx: %d\n", block_row_idx, block_col_idx);
    }
#endif
    // Calculate Split-K parameters
    const size_t num_blocks_k         = K_Global / BlockConfig::BLOCK_K;          // BLOCK_K: 64
    const size_t avg_blocks_per_split = num_blocks_k / Split_K;                   // Base number of K tiles per split
    const size_t extra_blocks_k = num_blocks_k - avg_blocks_per_split * Split_K;  // Remaining K tiles to distribute

    // Initialize iteration count and starting K block for this thread block
    size_t num_iterations = avg_blocks_per_split;             // Number of K tiles to process
    size_t start_block_k  = avg_blocks_per_split * batch_id;  // Starting K block for this split

#ifdef DEBUG_MODE
    // Print debug info for first block first thread
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 4) {
        printf("num_iterations: %d, num_blocks_k: %d, avg_blocks_per_split: %d, extra_blocks_k: %d\n",
               static_cast<int>(num_iterations),
               static_cast<int>(num_blocks_k),
               static_cast<int>(avg_blocks_per_split),
               static_cast<int>(extra_blocks_k));
        printf("BLOCK_K: %d, K_Global: %d, SPLIT_K: %d\n", BlockConfig::BLOCK_K, static_cast<int>(K_Global), Split_K);
    }
#endif
    // Handle uneven Split-K distribution by assigning extra blocks to early batches
    if (batch_id < extra_blocks_k) {
        num_iterations++;           // Process one extra K tile
        start_block_k += batch_id;  // Adjust start position for extra tile
    }
    else
        start_block_k += extra_blocks_k;  // Later batches skip over extra tiles

    // Calculate warp indices
    const int warp_id      = threadIdx.x / WARP_SIZE;
    const int warp_row_idx = warp_id / BlockConfig::COL_WARPS;  // COL_WARPS = 1

    // Block-level base pointers for quantized weights
    const uint4* block_weight_1bit =
        weight_1bit + (block_row_idx * BlockConfig::ROW_WARPS) * num_blocks_k * NUM_UINT4_1BIT;
    const uint4* block_weight_2bit =
        weight_2bit + (block_row_idx * BlockConfig::ROW_WARPS) * num_blocks_k * NUM_UINT4_2BIT;
    const uint4* block_weight_4bit =
        Bits::USE_4BIT ? weight_4bit + (block_row_idx * BlockConfig::ROW_WARPS) * num_blocks_k * NUM_UINT4_4BIT :
                         nullptr;

    // Warp-level pointers with offset from block base
    const uint4* weight_1bit_gmem = block_weight_1bit + warp_row_idx * num_blocks_k * NUM_UINT4_1BIT;
    const uint4* weight_2bit_gmem = block_weight_2bit + warp_row_idx * num_blocks_k * NUM_UINT4_2BIT;
    const uint4* weight_4bit_gmem = block_weight_4bit + warp_row_idx * num_blocks_k * NUM_UINT4_4BIT;

    // Adjust pointers for Split-K
    const size_t k_tile_starting_offset = start_block_k;
    weight_1bit_gmem += k_tile_starting_offset * NUM_UINT4_1BIT;
    weight_2bit_gmem += k_tile_starting_offset * NUM_UINT4_2BIT;
    weight_4bit_gmem += k_tile_starting_offset * NUM_UINT4_4BIT;

    // Setup shared memory pointers for weight tiles
    uint32_t* weight_1bit_smem = reinterpret_cast<uint32_t*>(smem);
    uint32_t* weight_2bit_smem = weight_1bit_smem + SMEM_BLOCK_1BIT / FP32_BYTES;
    uint32_t* weight_4bit_smem = weight_2bit_smem + SMEM_BLOCK_2BIT / FP32_BYTES;

    // Adjust shared memory pointers per warp
    // SIZE_PER_BLK = SIZE_PER_WARP * 4 * PIPELINE_LEVEL
    weight_1bit_smem += warp_id * SMEM_WARP_1BIT / FP32_BYTES;
    weight_2bit_smem += warp_id * SMEM_WARP_2BIT / FP32_BYTES;
    weight_4bit_smem += warp_id * SMEM_WARP_4BIT / FP32_BYTES;

    //! Pre-fetch weight bits into shared memory
    for (int i = 0; i < PIPELINE_LEVEL - 1; i++) {
        int offset_1bit = i * SMEM_WARP_1BIT / FP32_BYTES * BlockConfig::NUM_WARPS;
        int offset_2bit = i * SMEM_WARP_2BIT / FP32_BYTES * BlockConfig::NUM_WARPS;
        int offset_4bit = i * SMEM_WARP_4BIT / FP32_BYTES * BlockConfig::NUM_WARPS;
        // copy 4*32-bit packed words from global memory to 32-bit words in shared memory
        copy_weight_tile_G2S<BlockConfig, BitWidth>(weight_1bit_smem + offset_1bit,
                                                    weight_2bit_smem + offset_2bit,
                                                    weight_4bit_smem + offset_4bit,
                                                    weight_1bit_gmem,
                                                    weight_2bit_gmem,
                                                    weight_4bit_gmem,
                                                    1);

        weight_1bit_gmem += SMEM_WARP_1BIT / UINT4_BYTES;
        weight_2bit_gmem += SMEM_WARP_2BIT / UINT4_BYTES;
        weight_4bit_gmem += SMEM_WARP_4BIT / UINT4_BYTES;
    }
#ifdef DEBUG_MODE
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 4) {
        printf("Shared memory for 1-bit weights: ");
        printf("%u (binary: ", weight_1bit_smem[0]);
        for (int j = 31; j >= 0; j--) {
            printf("%d", (weight_1bit_smem[0] >> j) & 1);
        }
        printf(") ... ");

        printf("\n");

        printf("Shared memory for 2-bit weights: ");
        printf("%u (binary: ", weight_2bit_smem[0]);
        for (int j = 31; j >= 0; j--) {
            printf("%d", (weight_2bit_smem[0] >> j) & 1);
        }
        printf(") ");
        printf("... ");
        printf("\n");

        // printf("Shared memory for 4-bit weights: ");
        // for (int i = 0; i < SMEM_BLOCK_4BIT / FP32_BYTES; i++) {
        //     printf("%u ", weight_4bit_smem[i]);
        // }
        printf("\n");
    }
#endif
    // Setup quantization centers pointers and copy to shared memory
    constexpr int rows_per_warp      = BlockConfig::WARP_M;
    constexpr int centers_per_warp   = rows_per_warp * NumCentersRow;
    const half*   block_centers_gmem = centers + (block_row_idx * BlockConfig::ROW_WARPS) * centers_per_warp;
    const half*   warp_centers_gmem  = block_centers_gmem + warp_row_idx * centers_per_warp;

    copy_centers_G2S<BlockConfig, NumCentersRow>(centers_smem + warp_row_idx * centers_per_warp, warp_centers_gmem);
    // load_centers_G2S<BlockConfig, NumCentersRow>(centers_smem, centers_gmem);
    // Print centers_smem for the first thread of the first warp of the first block
    // Centers for first thread:
    // 0.0000 1.0000 2.0000 3.0000 4.0000 5.0000 6.0000 7.0000 64.0000 65.0000 66.0000 67.0000 68.0000 69.0000 70.0000 71.0000
#ifdef DEBUG_MODE
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 4) {
        printf("warp_centers in shared memory: ");
        for (int i = 0; i < NumCentersRow * 16; i++) {
            if (i % 16 == 0) {
                printf("\n");
            }
            printf("%.4f ", __half2float(warp_centers_gmem[i]));
        }
        printf("\n\n");
    }
#endif
    //! Copy B matrix tiles to shared memory
    const half* activ_gmem = activations + tile_col_start * K_Global + start_block_k * BlockConfig::BLOCK_K;
    for (int i = 0; i < PIPELINE_LEVEL - 1; i++) {
        copy_activations_G2S<BlockConfig>(
            activ_smem + i * BlockConfig::BLOCK_N, activ_gmem, K_Global, num_cols_to_copy);
        activ_gmem += BlockConfig::BLOCK_K;
    }

    // Allocate registers for matrix multiplication
    constexpr int num_mma_rows = BlockConfig::ROW_MMAS;
    constexpr int num_mma_cols = (BlockConfig::COL_MMAS == 1) ? 1 : BlockConfig::COL_MMAS / 2;
    // the actual computation is shaped as m16n16k16, with 2 x m16n8k16 mma.
    // hence, the number of registers for weights, activs and accums are all 8 = 256/32
    // since weights and activs are both fp16 type, they can be packed into 4 uint32_t words
    // Tensor Core Registers for FP16 weights, dequantized from FP6
    uint32_t weights_reg[num_mma_rows * PIPELINE_LEVEL][THREAD_FRAG_FP32];
    // Tensor Core Registers for FP16 activations
    uint32_t activs_reg[num_mma_cols * PIPELINE_LEVEL][THREAD_FRAG_FP32];
    // Tensor Core Registers for output accumulation
    float accums_reg[num_mma_rows * num_mma_cols][THREAD_FRAGS];

    // Initialize output registers to zero
    for (int i = 0; i < num_mma_rows * num_mma_cols; i++) {
        for (int j = 0; j < THREAD_FRAGS; j++) {
            accums_reg[i][j] = 0.0f;
        }
    }

    // Wait for all async copies to complete
    cp_async_wait_all();
    __syncthreads();
    // 64 rows / 8 rows of a stride per thread = 8 rows per thread
    // each row has NumCentersRow halfs, so NumCentersRow / FP32_FP16S uint32_t values
    // uint32_t centers_reg[8][NumCentersRow / FP32_FP16S];
    // interleave_centers_S2R<NumCentersRow>(centers_reg, centers_smem + warp_row_idx * centers_per_warp);

    // #ifdef DEBUG_MODE
    //     // Print centers_reg for the first thread of the first warp of the first block
    //     if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 4) {
    //         printf("Centers in registers: ");
    //         for (int i = 0; i < 8; i++) {
    //             for (int j = 0; j < NumCentersRow / FP32_FP16S; j++) {
    //                 half* center_half = reinterpret_cast<half*>(&centers_reg[i][j]);
    //                 printf("%.4f %.4f ", __half2float(center_half[0]), __half2float(center_half[1]));
    //             }
    //         }
    //         printf("\n");
    //     }
    // #endif
    // load weights to registers and then dequant
    const half* warp_centers_smem = centers_smem + warp_row_idx * BlockConfig::WARP_M * NumCentersRow;

#ifdef DEBUG_MODE
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 4) {
        printf("First 16 elements in warp_centers_smem: ");
        for (int i = 0; i < NumCentersRow * 16; i++) {
            if (i % 16 == 0) {
                printf("\n");
            }
            printf("%.4f ", __half2float(warp_centers_smem[i]));
        }
        printf("\n");
    }
#endif

    copy_weights_S2R_dequant_smem<BlockConfig, BitWidth>(
        weights_reg, weight_1bit_smem, weight_2bit_smem, weight_4bit_smem, warp_centers_smem);

    // A_fp16_val_h[0,0] = 0.000000
    // A_fp16_val_h[0,1] = 1.000000
    // A_fp16_val_h[8,0] = 67.000000
    // A_fp16_val_h[8,1] = 67.000000
    // A_fp16_val_h[0,8] = 4.000000
    // A_fp16_val_h[0,9] = 3.000000
    // A_fp16_val_h[8,8] = 69.000000
    // A_fp16_val_h[8,9] = 64.000000

#ifdef DEBUG_MODE
    // Print centers_reg for the first thread of the first warp of the first block
    if (threadIdx.x == 4) {
        printf("weight in registers: ");
        for (int i = 0; i < 4; i++) {
            half* weight_half = reinterpret_cast<half*>(&weights_reg[0][i]);
            printf("%.4f %.4f ", __half2float(weight_half[0]), __half2float(weight_half[1]));
        }
        printf("\n");
    }
#endif
    // load activations to registers
    copy_activations_S2R<BlockConfig>(activs_reg, activ_smem, 0);
#ifdef DEBUG_MODE
    if (threadIdx.x == 4) {
        printf("activ in registers: ");
        for (int i = 0; i < 4; i++) {
            half* activ_half = reinterpret_cast<half*>(&activs_reg[0][i]);
            printf("%.4f %.4f ", __half2float(activ_half[0]), __half2float(activ_half[1]));
        }
        printf("\n");
    }
#endif

    //! Main computation loop
    // #pragma unroll(1)
    for (size_t tile_id_k = 0; tile_id_k < num_iterations; tile_id_k++) {
        // Current tile pointers (tile_id_k + 0)
        // These point to the tile currently being processed
        // Constants for shared memory layout and pipeline buffering:

        uint32_t* __restrict__ weight_1bit_smem_curr;
        uint32_t* __restrict__ weight_2bit_smem_curr;
        uint32_t* __restrict__ weight_4bit_smem_curr;

        uint32_t* __restrict__ weight_1bit_smem_next;
        uint32_t* __restrict__ weight_2bit_smem_next;
        uint32_t* __restrict__ weight_4bit_smem_next;

        uint32_t* __restrict__ weight_1bit_smem_prefetch;
        uint32_t* __restrict__ weight_2bit_smem_prefetch;
        uint32_t* __restrict__ weight_4bit_smem_prefetch;

        // Setup current compute buffers
        configure_weight_smem_ptrs<BlockConfig, BitWidth>(weight_1bit_smem_curr,
                                                          weight_2bit_smem_curr,
                                                          weight_4bit_smem_curr,
                                                          weight_1bit_smem,
                                                          weight_2bit_smem,
                                                          weight_4bit_smem,
                                                          tile_id_k,
                                                          0);

        // Setup next compute buffers
        // Next tile pointers (tile_id_k + 1)
        // These point to the next tile that will be processed
        configure_weight_smem_ptrs<BlockConfig, BitWidth>(weight_1bit_smem_next,
                                                          weight_2bit_smem_next,
                                                          weight_4bit_smem_next,
                                                          weight_1bit_smem,
                                                          weight_2bit_smem,
                                                          weight_4bit_smem,
                                                          tile_id_k,
                                                          1);

        // Setup next prefetch buffers
        // Write pointers (tile_id_k + PIPELINE_LEVEL - 1)
        // These point to the buffer where the next tile from global memory will be written
        // The offset is PIPELINE_LEVEL-1 to maintain proper distance from read pointers
        configure_weight_smem_ptrs<BlockConfig, BitWidth>(weight_1bit_smem_prefetch,
                                                          weight_2bit_smem_prefetch,
                                                          weight_4bit_smem_prefetch,
                                                          weight_1bit_smem,
                                                          weight_2bit_smem,
                                                          weight_4bit_smem,
                                                          tile_id_k,
                                                          PIPELINE_LEVEL - 1);

        // Setup B matrix shared memory pointers
        half(*__restrict__ activ_curr)[BlockConfig::WARP_K + ALIGN_8];
        half(*__restrict__ activ_next)[BlockConfig::WARP_K + ALIGN_8];
        half(*__restrict__ activ_prefetch)[BlockConfig::WARP_K + ALIGN_8];

        configure_activ_smem_ptrs<BlockConfig>(activ_curr, activ_next, activ_prefetch, activ_smem, tile_id_k);

        // Check if global memory copy is needed: the last iteration does not need global copy
        // tile_id_k + 1 < num_iterations? when tile_id_k < num_iterations - 1, holds true.
        bool GlobalCopy = (tile_id_k + PIPELINE_LEVEL - 1) < num_iterations;

        //! Prefetch from global memory to shared memory for A fragments (i.e., filling the 'next' buffer)
        copy_weight_tile_G2S<BlockConfig, BitWidth>(weight_1bit_smem_prefetch,
                                                    weight_2bit_smem_prefetch,
                                                    weight_4bit_smem_prefetch,
                                                    weight_1bit_gmem,
                                                    weight_2bit_gmem,
                                                    weight_4bit_gmem,
                                                    GlobalCopy);

        //! Prefetch from global memory to shared memory for B matrix
        copy_activations_G2S<BlockConfig>(activ_prefetch, activ_gmem, K_Global, num_cols_to_copy, GlobalCopy);

        cp_async_group_commit();  // group consists of copy weights and activations

        // Process current data (curr) while next copy (prefetch) is in flight
        // todo 4: mma - compute & prefetch
        // the tile with 256 rows are divided into 4 slices, each with 64 rows handled by a warp
        //? Process slices 1-3 of current buffer
        compute_matrix_slice_smem<BlockConfig, BitWidth>(accums_reg,
                                                         weights_reg,
                                                         activs_reg,
                                                         weight_1bit_smem_curr,
                                                         weight_2bit_smem_curr,
                                                         weight_4bit_smem_curr,
                                                         activ_curr,
                                                         warp_centers_smem,
                                                         1);
        compute_matrix_slice_smem<BlockConfig, BitWidth>(accums_reg,
                                                         weights_reg,
                                                         activs_reg,
                                                         weight_1bit_smem_curr,
                                                         weight_2bit_smem_curr,
                                                         weight_4bit_smem_curr,
                                                         activ_curr,
                                                         warp_centers_smem,
                                                         2);
        compute_matrix_slice_smem<BlockConfig, BitWidth>(accums_reg,
                                                         weights_reg,
                                                         activs_reg,
                                                         weight_1bit_smem_curr,
                                                         weight_2bit_smem_curr,
                                                         weight_4bit_smem_curr,
                                                         activ_curr,
                                                         warp_centers_smem,
                                                         3);

        //!  Wait for prefetch to complete (fills the 'next' buffer)
        cp_async_wait_group<PIPELINE_LEVEL - 2>();  // that is: cp.async.wait_all
        __syncthreads();

        //? Process slice 0 of the next buffer
        compute_matrix_slice_smem<BlockConfig, BitWidth>(accums_reg,
                                                         weights_reg,
                                                         activs_reg,
                                                         weight_1bit_smem_next,
                                                         weight_2bit_smem_next,
                                                         weight_4bit_smem_next,
                                                         activ_next,
                                                         warp_centers_smem,
                                                         0);

        // Update global memory pointers
        weight_1bit_gmem += SMEM_WARP_1BIT / 16;
        weight_2bit_gmem += SMEM_WARP_2BIT / 16;
        weight_4bit_gmem += SMEM_WARP_4BIT / 16;
        activ_gmem += BlockConfig::BLOCK_K;
    }

    // Store results to shared memory
    float(*accum_smem)[BlockConfig::BLOCK_M + ALIGN_4] =
        reinterpret_cast<float(*)[BlockConfig::BLOCK_M + ALIGN_4]>(smem);
    store_accum_reg_to_shared<BlockConfig>(accum_smem, accums_reg);
    __syncthreads();

    // Write final results to global memory
    OutputDataType* accum_gmem =
        accumulations + batch_id * (M_Global * N_Global) + tile_row_start + tile_col_start * M_Global;
    for (size_t i = warp_id; i < num_cols_to_copy; i += BlockConfig::NUM_WARPS) {
#pragma unroll
        for (size_t j = threadIdx.x % WARP_SIZE; j < BlockConfig::BLOCK_M; j += WARP_SIZE) {
            if constexpr (std::is_same<OutputDataType, half>::value) {
                accum_gmem[j + i * M_Global] = __float2half_rn(accum_smem[i][j]);
            }
            else {
                accum_gmem[j + i * M_Global] = accum_smem[i][j];  // Column-major writes
            }
        }
    }
}