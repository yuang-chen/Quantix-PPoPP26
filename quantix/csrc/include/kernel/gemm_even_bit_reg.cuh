#include "common/config.h"
#include "core/compute_mma_even.cuh"
#include "memory/global.cuh"
#include "memory/shared.cuh"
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
template<typename BlockConfig, typename OutputDataType, typename BitSegments>
__global__ void qx_gemm_even_bit_kernel_reg(const uint4*    weights,  // 4*32-bit words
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
    constexpr int NumCentersRow = BitSegments::NUM_CENTERS;

    // Calculate weight pointers for different bit segments
    const uint4* qweight = weights;

    // Allocate shared memory for matrix tiles
    extern __shared__ __align__(128) half smem[];
    // Dynamic shared memory for FP16 B tiles
    constexpr int activ_tile_size = BlockConfig::WARP_K + ALIGN_8;

    constexpr int SMEM_BLOCK = SMEM_BLOCK_QWEIGHT;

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

    // Calculate Split-K parameters
    const size_t num_blocks_k         = K_Global / BlockConfig::BLOCK_K;          // BLOCK_K: 64
    const size_t avg_blocks_per_split = num_blocks_k / Split_K;                   // Base number of K tiles per split
    const size_t extra_blocks_k = num_blocks_k - avg_blocks_per_split * Split_K;  // Remaining K tiles to distribute

    // Initialize iteration count and starting K block for this thread block
    size_t num_iterations = avg_blocks_per_split;             // Number of K tiles to process
    size_t start_block_k  = avg_blocks_per_split * batch_id;  // Starting K block for this split

    // Handle uneven Split-K distribution by assigning extra blocks to early batches
    if (batch_id < extra_blocks_k) {
        num_iterations++;           // Process one extra K tile
        start_block_k += batch_id;  // Adjust start position for extra tile
    }
    else
        start_block_k += extra_blocks_k;  // Later batches skip over extra tiles

    // Calculate warp indices
    const int warp_id      = threadIdx.x / WARP_SIZE;
    int       warp_row_idx = warp_id / BlockConfig::COL_WARPS;  // COL_WARPS = 1

    // Block-level base pointers for quantized weights
    const uint4* block_qweight = qweight + (block_row_idx * BlockConfig::ROW_WARPS) * num_blocks_k * NUM_UINT4_QWEIGHT;

    // Warp-level pointers with offset from block base
    const uint4* warp_qweight = block_qweight + warp_row_idx * num_blocks_k * NUM_UINT4_QWEIGHT;

    // Adjust pointers for Split-K
    const size_t k_tile_starting_offset = start_block_k;
    warp_qweight += k_tile_starting_offset * NUM_UINT4_QWEIGHT;

    // Setup shared memory pointers for weight tiles
    uint32_t* qweight_smem = reinterpret_cast<uint32_t*>(smem);

    // Adjust shared memory pointers per warp
    // SIZE_PER_BLK = SIZE_PER_WARP * 4 * PIPELINE_LEVEL
    qweight_smem += warp_id * SMEM_WARP_QWEIGHT / FP32_BYTES;

    //! Pre-fetch weight bits into shared memory
    for (int i = 0; i < PIPELINE_LEVEL - 1; i++) {
        auto offset_all = i * SMEM_WARP_QWEIGHT / FP32_BYTES * BlockConfig::NUM_WARPS;
        // copy 4*32-bit packed words from global memory to 32-bit words in shared memory
        copy_weight_segment_G2S<SMEM_WARP_QWEIGHT>(qweight_smem + offset_all, warp_qweight, true);

        warp_qweight += SMEM_WARP_QWEIGHT / UINT4_BYTES;
    }

    // centers_smem: [64 * BlockConfig::NUM_WARPS * NumCentersRow]
    // Setup quantization centers pointers and copy to shared memory
    constexpr int RowsWarp           = BlockConfig::WARP_M;
    constexpr int NumCentersWarp     = RowsWarp * NumCentersRow;
    const half*   centers_block_gmem = centers + (block_row_idx * BlockConfig::ROW_WARPS) * NumCentersWarp;
    const half*   centers_warp_gmem  = centers_block_gmem + warp_row_idx * NumCentersWarp;

    copy_centers_G2S<BlockConfig, NumCentersRow>(centers_smem + warp_row_idx * NumCentersWarp, centers_warp_gmem);
    // load_centers_G2S<BlockConfig, NumCentersRow>(centers_smem, centers_gmem);
    // Print centers_smem for the first thread of the first warp of the first block
    // Centers for first thread:
    // 0.0000 1.0000 2.0000 3.0000 4.0000 5.0000 6.0000 7.0000 64.0000 65.0000 66.0000 67.0000 68.0000 69.0000 70.0000 71.0000

    //! Copy B matrix tiles to shared memory
    const half* activ_gmem = activations + tile_col_start * K_Global + start_block_k * BlockConfig::BLOCK_K;
    for (int i = 0; i < PIPELINE_LEVEL - 1; i++) {
        copy_activations_G2S<BlockConfig>(
            activ_smem + i * BlockConfig::BLOCK_N, activ_gmem, K_Global, num_cols_to_copy);
        activ_gmem += BlockConfig::BLOCK_K;
    }

    // Allocate registers for matrix multiplication
    constexpr int ROW_MMAS = BlockConfig::ROW_MMAS;
    constexpr int COL_MMAS = (BlockConfig::COL_MMAS == 1) ? 1 : BlockConfig::COL_MMAS / 2;
    // the actual computation is shaped as m16n16k16, with 2 x m16n8k16 mma.
    // hence, the number of registers for weights, activs and accums are all 8 = 256/32
    // since weights and activs are both fp16 type, they can be packed into 4 uint32_t words
    // Tensor Core Registers for FP16 weights, dequantized from FP6
    uint32_t weights_reg[ROW_MMAS * PIPELINE_LEVEL][THREAD_FRAG_FP32];
    // Tensor Core Registers for FP16 activations
    uint32_t activs_reg[COL_MMAS * PIPELINE_LEVEL][THREAD_FRAG_FP32];
    // Tensor Core Registers for output accumulation
    float accums_reg[ROW_MMAS * COL_MMAS][THREAD_FRAGS];

    // Initialize output registers to zero
    for (int i = 0; i < ROW_MMAS * COL_MMAS; i++) {
        for (int j = 0; j < THREAD_FRAGS; j++) {
            accums_reg[i][j] = 0.0f;
        }
    }

    // Wait for all async copies to complete
    cp_async_wait_all();
    __syncthreads();
    // 64 rows / 8 rows of a stride per thread = 8 rows per thread
    // each row has NumCentersRow halfs, so NumCentersRow / FP32_FP16S uint32_t values
    uint32_t centers_reg[8][NumCentersRow / FP32_FP16S];
    interleave_centers_S2R<NumCentersRow>(centers_reg,
                                          centers_smem + warp_row_idx * BlockConfig::WARP_M * NumCentersRow);

#ifdef DEBUG_MODE
    // Print centers_reg for the first thread of the first warp of the first block
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        printf("Centers in registers: ");
        for (int i = 0; i < 8; i++) {
            for (int j = 0; j < NumCentersRow / FP32_FP16S; j++) {
                half* center_half = reinterpret_cast<half*>(&centers_reg[i][j]);
                printf("%.4f %.4f ", __half2float(center_half[0]), __half2float(center_half[1]));
            }
        }
        printf("\n");
    }
#endif
    // load weights to registers and then dequant
    copy_weights_S2R_dequant_even<BlockConfig, BitSegments>(weights_reg, qweight_smem, centers_reg);
#ifdef DEBUG_MODE
    // Print centers_reg for the first thread of the first warp of the first block
    if (threadIdx.x == 0) {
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
    if (threadIdx.x == 0) {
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
        // Usage in kernel:
        uint32_t* __restrict__ qweight_smem_curr =
            configure_single_weight_smem_ptrs<SMEM_WARP_QWEIGHT>(qweight_smem, tile_id_k, 0);
        uint32_t* __restrict__ qweight_smem_next =
            configure_single_weight_smem_ptrs<SMEM_WARP_QWEIGHT>(qweight_smem, tile_id_k, 1);
        uint32_t* __restrict__ qweight_smem_prefetch =
            configure_single_weight_smem_ptrs<SMEM_WARP_QWEIGHT>(qweight_smem, tile_id_k, PIPELINE_LEVEL - 1);

        // Setup B matrix shared memory pointers
        half(*__restrict__ activ_curr)[BlockConfig::WARP_K + ALIGN_8];
        half(*__restrict__ activ_next)[BlockConfig::WARP_K + ALIGN_8];
        half(*__restrict__ activ_prefetch)[BlockConfig::WARP_K + ALIGN_8];

        configure_activ_smem_ptrs<BlockConfig>(activ_curr, activ_next, activ_prefetch, activ_smem, tile_id_k);

        // Check if global memory copy is needed
        bool GlobalCopy = (tile_id_k + PIPELINE_LEVEL - 1) < num_iterations;

        // Async copy next tiles from global memory to shared memory for A fragments
        copy_weight_segment_G2S<SMEM_WARP_QWEIGHT>(qweight_smem_prefetch, warp_qweight, GlobalCopy);

        // Async copy next tiles from global memory to shared memory for B matrix
        copy_activations_G2S<BlockConfig>(activ_prefetch, activ_gmem, K_Global, num_cols_to_copy, GlobalCopy);

        cp_async_group_commit();  // group consists of copy weights and activations

        // Process current data while next copy is in flight
        // todo 4: mma - compute & prefetch
        compute_matrix_slice_even<BlockConfig, BitSegments>(
            accums_reg, weights_reg, activs_reg, qweight_smem_curr, activ_curr, centers_reg, 1);
        compute_matrix_slice_even<BlockConfig, BitSegments>(
            accums_reg, weights_reg, activs_reg, qweight_smem_curr, activ_curr, centers_reg, 2);
        compute_matrix_slice_even<BlockConfig, BitSegments>(
            accums_reg, weights_reg, activs_reg, qweight_smem_curr, activ_curr, centers_reg, 3);

        //  Wait until previous copies complete
        cp_async_wait_group<PIPELINE_LEVEL - 2>();  // that is: cp.async.wait_all
        __syncthreads();

        // Process next tile
        compute_matrix_slice_even<BlockConfig, BitSegments>(
            accums_reg, weights_reg, activs_reg, qweight_smem_next, activ_next, centers_reg, 0);

        // Update global memory pointers
        warp_qweight += SMEM_WARP_QWEIGHT / 16;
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