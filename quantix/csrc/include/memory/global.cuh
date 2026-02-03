#pragma once

#include "common/config.h"
#include "memory/async.cuh"
#include <assert.h>

/*
 * Copying A1/A2 from global memory to shared memory.
 * Usually 1024 or 2048 Bytes
 */
/*
 * Copy quantized weights from global memory to shared memory.
 *
 * Template Parameters:
 *   SMEM_SIZE_IN_BYTES_PER_WARP - Size of shared memory allocated per warp in bytes
 *
 * Parameters:
 *   smem_weight_dst - Pointer to shared memory destination (uint32_t*)
 *   gmem_weight_src - Pointer to global memory source (const uint4*)
 *   pred_guard - enable_copyicate to conditionally enable/disable copy (default true)
 *
 * Implementation Details:
 * - Each thread in a warp copies 8 half precision values at a time
 * - Uses cp_async for asynchronous memory copy
 * - Advances pointers by 256 halfs (512 bytes) each iteration
 * - Total bytes copied = SMEM_SIZE_IN_BYTES_PER_WARP per warp
 */
template<int SMEM_SIZE_IN_BYTES_PER_WARP>
__device__ __forceinline__ void
copy_weight_segment_G2S(uint32_t* __restrict__ smem_weight_dst, const uint4* gmem_weight_src, bool pred_guard = true)
{
// Verify template parameter is valid multiple of 16 bytes per thread
#ifdef DEBUG_MODE
    static_assert(SMEM_SIZE_IN_BYTES_PER_WARP / WARP_SIZE % 16 == 0);
#endif

    // Get thread's lane ID within warp (0-31)
    int lane_id = threadIdx.x % WARP_SIZE;

    // Cast pointers to half precision for easier addressing
    half*       smem_weight_dst_half = reinterpret_cast<half*>(smem_weight_dst);
    const half* gmem_weight_src_half = reinterpret_cast<const half*>(gmem_weight_src);

    // Offset pointers based on lane ID - each thread handles 8 halfs - 16 bytes - 128 bits
    smem_weight_dst_half += lane_id * 8;
    gmem_weight_src_half += lane_id * 8;

// Copy data in chunks of 16 bytes per thread
// i < 512/32/16 = 1, for 1bit, i < 2 for 2bit, i < 4 for 4bit
#pragma unroll
    for (int i = 0; i < SMEM_SIZE_IN_BYTES_PER_WARP / WARP_SIZE / 16; i++) {
        // each thread asynchronously copies 16 bytes (8 halfs)
        cp_async<16>(smem_weight_dst_half, gmem_weight_src_half, pred_guard);

        // Advance pointers by 32*8 halfs = 256 halfs <=> 512 bytes -- 32 threads * 16 bytes
        smem_weight_dst_half += 256;  // Forward 512 Bytes in shared memory
        gmem_weight_src_half += 256;  // Forward 512 Bytes in global memory
    }
}

/*
 * Copying 64 Quant Scales (FP16) from global memory to shared memory.
 */
/*
 * Copies 64 quantization scales (FP16) from global memory to shared memory.
 *
 * Parameters:
 *   scales_smem_dst - Pointer to shared memory destination for scales
 *   scales_gmem_src - Pointer to global memory source containing scales
 *
 * Implementation Details:
 * - Each thread in a warp (32 threads) copies 2 FP16 values
 * - Total values copied = 32 threads * 2 values = 64 scales
 * - Shared memory layout: Linear array of 64 FP16 values
 * - Global memory layout: 4x16 matrix of FP16 values
 *
 * Memory Access Pattern:
 * - Shared memory offset = lane_id * 2 (consecutive locations)
 * - Global memory offset = (lane_id/4) + (lane_id%4)*16
 *   This maps threads to read the 4x16 matrix in a coalesced way
 * - Each thread does 2 iterations, offset by 8 in global memory
 */
__device__ __forceinline__ void copy_scales_G2S(half* scales_smem_dst, const half* scales_gmem_src)
{
    int lane_id       = threadIdx.x % WARP_SIZE;
    int Offset_Shared = lane_id * 2;
    int Offset_Global = lane_id / 4 + (lane_id % 4) * 16;

    for (int i = 0; i < 2; i++) {
        scales_smem_dst[Offset_Shared + i] = scales_gmem_src[Offset_Global + i * 8];
        //  Thread ID  Read Global Memory (i=0, i=1)    Write Shared Memory (Offset_Shared + i)
        // -----------------------------------------------------------------------------
        //  0:          0,  8                            0, 1    (0*2 + 0,  0*2 + 1)
        //  1:         16, 24                            2, 3    (1*2 + 0,  1*2 + 1)
        //  2:         32, 40                            4, 5    (2*2 + 0,  2*2 + 1)
        //  3:         48, 56                            6, 7    (3*2 + 0,  3*2 + 1)
        // -----------------------------------------------------------------------------
        //  4:          1,  9                            8, 9    (4*2 + 0,  4*2 + 1)
        //  5:         17, 25                           10,11   (5*2 + 0,  5*2 + 1)
        //  6:         33, 41                           12,13   (6*2 + 0,  6*2 + 1)
        //  7:         49, 57                           14,15   (7*2 + 0,  7*2 + 1)
        // -----------------------------------------------------------------------------
        // 28:         7, 15                           24,25   (28*2 + 0,  28*2 + 1)
        // 29:         23, 31                           26,27   (29*2 + 0,  29*2 + 1)
        // 30:         39, 47                           28,29   (30*2 + 0,  30*2 + 1)
        // 31:         55, 63                           30,31   (31*2 + 0,  31*2 + 1)
        // -----------------------------------------------------------------------------
    }
}
/*
Example for copy_centers_G2S:

- Global memory structure for centers (showing first 64 centers):
Row 0: [  0,  1,  2,  3,  4,  5,  6,  7]  // Centers for row 0
Row 1: [  8,  9, 10, 11, 12, 13, 14, 15]  // Centers for row 1
Row 2: [ 16, 17, 18, 19, 20, 21, 22, 23]  // Centers for row 2
Row 3: [ 24, 25, 26, 27, 28, 29, 30, 31]  // Centers for row 3
Row 4: [ 32, 33, 34, 35, 36, 37, 38, 39]  // Centers for row 4
Row 5: [ 40, 41, 42, 43, 44, 45, 46, 47]  // Centers for row 5
Row 6: [ 48, 49, 50, 51, 52, 53, 54, 55]  // Centers for row 6
Row 7: [ 56, 57, 58, 59, 60, 61, 62, 63]  // Centers for row 7
...
after copying to shared memory:
- First 64 centers in shared memory (as uint4 indices followed by the half values)
uint4[0]:  [  0,  1,  2,  3,  4,  5,  6,  7]  // Thread 0, first copy
uint4[1]:  [ 64, 65, 66, 67, 68, 69, 70, 71]  // Thread 0, second copy
uint4[2]:  [ 16, 17, 18, 19, 20, 21, 22, 23]  // Thread 1, first copy
uint4[3]:  [ 80, 81, 82, 83, 84, 85, 86, 87]  // Thread 1, second copy
uint4[4]:  [ 32, 33, 34, 35, 36, 37, 38, 39]  // Thread 2, first copy
uint4[5]:  [ 96, 97, 98, 99,100,101,102,103]  // Thread 2, second copy
uint4[6]:  [ 48, 49, 50, 51, 52, 53, 54, 55]  // Thread 3, first copy
uint4[7]:  [112,113,114,115,116,117,118,119]  // Thread 3, second copy
uint4[8]:  [  8,  9, 10, 11, 12, 13, 14, 15]  // Thread 4, first copy
uint4[9]:  [ 72, 73, 74, 75, 76, 77, 78, 79]  // Thread 4, second copy
...
*/
template<typename BlockConfig, int NumCenters>
__device__ __forceinline__ void copy_centers_G2S(half* centers_smem_dst, const half* centers_gmem_src)
{
    using packed_type = packed_type_t<NumCenters>;

    int lane_id       = threadIdx.x % WARP_SIZE;
    int Offset_Shared = lane_id * 2;
    int Offset_Global = lane_id / 4 + (lane_id % 4) * 16;

    packed_type*       centers_smem_packed = reinterpret_cast<packed_type*>(centers_smem_dst);
    const packed_type* centers_gmem_packed = reinterpret_cast<const packed_type*>(centers_gmem_src);

    for (int i = 0; i < 2; i++) {
        centers_smem_packed[Offset_Shared + i] = centers_gmem_packed[Offset_Global + i * 8];
        // scales_smem_dst[Offset_Shared + i] = scales_gmem_src[Offset_Global + i * 8];
    }
}

/*
 * Assuming centers are stored in row-major order
 * Copying 64 centers (FP16) from global memory to shared memory.
 * one warp fetch WARP_M * NumCentersRow = 64 * 8 centers, totally 64 * 8 * 2 = 1024 bytes
 * 16 centers (in half type) per thread
 * 16 * 2 = 32 bytes per thread
 */

template<typename BlockConfig, int NumCentersRow>
__device__ __forceinline__ void load_centers_G2S(half* centers_smem_dst, const half* centers_gmem_src)
{
    // Each warp processes WARP_M * NumCentersRow elements
    // Total elements = WARP_M * NumCentersRow * NUM_WARPS
    constexpr int THREADS_PER_BLOCK = WARP_SIZE * BlockConfig::NUM_WARPS;

    // Calculate the total number of uint4s needed to store all centers
    constexpr int NumCentersBlock = BlockConfig::WARP_M * BlockConfig::NUM_WARPS * NumCentersRow;  // 64*8*8 = 4096
    constexpr int HALF_PER_UINT4  = UINT4_BYTES / FP16_BYTES;                                      // 8
    constexpr int TOTAL_UINT4S    = NumCentersBlock / HALF_PER_UINT4;

    uint4*       smem_vec = reinterpret_cast<uint4*>(centers_smem_dst);
    const uint4* gmem_vec = reinterpret_cast<const uint4*>(centers_gmem_src);

    for (int idx = threadIdx.x; idx < TOTAL_UINT4S; idx += THREADS_PER_BLOCK) {
        smem_vec[idx] = __ldg(gmem_vec + idx);
    }
    __syncthreads();
}

/*
 * (1) Copying X  rows * 64 columns of FP16 values, originally in row    major
 * (2) Copying 64 rows * X  columns of FP16 values, originally in column major
 * 16 Bytes per thread -> 512 Bytes per WARP = 4 line per WARP = 1 line per 8 Threads
 */
/*
 * Copies data from global memory to shared memory in an optimized way for matrix B.
 *
 * Template Parameters:
 *   MaxNumOfLinesToCopy - Maximum number of lines that need to be copied
 *   NUM_WARPS - Number of warps in a thread block
 *
 * Function Parameters:
 *   activ_smem_dst - Destination shared memory pointer with padding for bank conflict avoidance
 *   activ_gmem_src - Source global memory pointer
 *   gmem_stride - Stride between rows in global memory
 *   num_lines_remaining - Actual number of lines that need to be copied (supports arbitrary sizes)
 *   enable_copy - enable_copyicate to conditionally enable/disable copying (default: true)
 *
 * Implementation Details:
 * - Groups threads into sets of 8 threads, where each group copies one line of 64 FP16 (128 bytes) values
 * - Uses asynchronous copy instructions (cp_async) for better performance
 * - Memory layout:
 *   - Each line is 64 (BlockConfig::WARP_K) FP16 (totally 128 bytes) values plus padding
 *   - Each group of 8 threads copies 8 values each to form a complete line
 *
 * Memory Access Pattern:
 * - Divides threads into groups of 8 (NumOfGroups = total_threads/8)
 * - Each thread within a group handles 8 consecutive elements (8*2 = 16 bytes)
 * - Uses strided access pattern for multiple lines
 * - Supports arbitrary matrix dimensions through num_lines_remaining parameter
 */
template<typename BlockConfig>
__device__ __forceinline__ void
copy_activations_G2S(half (*__restrict__ activ_smem_dst)[BlockConfig::WARP_K + ALIGN_8],
                     const half* activ_gmem_src,
                     const int   gmem_stride,
                     const int   num_lines_remaining,  // To support arbitrary N dimensions.
                     bool        enable_copy = true)
{
    // Calculate static parameters for thread organization
    constexpr int NumOfThreads        = BlockConfig::NUM_WARPS * WARP_SIZE;  // 128, Total threads in block
    constexpr int NumOfGroups         = NumOfThreads / 8;                    // 16, Number of 8-thread groups
    constexpr int MaxNumOfLinesToCopy = BlockConfig::BLOCK_N;
    constexpr int MaxIteration = (MaxNumOfLinesToCopy - 1) / NumOfGroups + 1;  // 8, Iterations needed to copy all lines

    // Calculate per-thread indices
    // Thread Block: 128 threads (4 warps)
    // Divided into 16 groups of 8 threads each:
    // Group 0: threads 0-7    -> line 0, offset 0
    // Group 1: threads 8-15   -> line 1, offset 8
    // Group 2: threads 16-23  -> line 2, offset 16
    // ...
    // Group 15: threads 112-127 -> line 15, offset 56
    const int line_id     = threadIdx.x / 8;        // Which line this thread helps copy
    const int line_offset = (threadIdx.x % 8) * 8;  // Starting offset within the line

    // For line 0:
    // [0-7]  [8-15]  [16-23] [24-31] [32-39] [40-47] [48-55] [56-63]
    //   ^       ^       ^       ^       ^       ^       ^       ^
    //   |       |       |       |       |       |       |       |
    //   T0      T1      T2      T3      T4      T5      T6      T7

    // For line 1:
    // [0-7]  [8-15]  [16-23] [24-31] [32-39] [40-47] [48-55] [56-63]
    //   ^       ^       ^       ^       ^       ^       ^       ^
    //   |       |       |       |       |       |       |       |
    //   T8      T9      T10     T11     T12     T13     T14     T15

    // Adjust pointers to starting positions for this thread
    activ_gmem_src += line_id * gmem_stride + line_offset;
    activ_smem_dst += line_id;

#pragma unroll
    for (int i = 0; i < MaxIteration; i++) {
        // Check if this line should be copied (within bounds and predicate true)
        bool AsyncCopyenable_copy = (line_id + i * NumOfGroups) < num_lines_remaining && enable_copy;

        // Perform async copy of 16 bytes (8 FP16 values)
        cp_async<16>(&(*activ_smem_dst)[line_offset], activ_gmem_src, AsyncCopyenable_copy);

        // Advance pointers to next set of lines
        activ_gmem_src += NumOfGroups * gmem_stride;
        activ_smem_dst += NumOfGroups;
    }
}

template<typename BlockConfig, int BitWidth>
__device__ __forceinline__ void copy_weight_tile_G2S(uint32_t* __restrict__ weight_1bit_smem_dst,
                                                     uint32_t* __restrict__ weight_2bit_smem_dst,
                                                     uint32_t* __restrict__ weight_4bit_smem_dst,
                                                     const uint4* weight_1bit_gmem_src,
                                                     const uint4* weight_2bit_gmem_src,
                                                     const uint4* weight_4bit_gmem_src,
                                                     uint32_t     enable_copy)
{
    using Bits = BitSegments<BitWidth>;

    if constexpr (Bits::USE_1BIT) {
        copy_weight_segment_G2S<SMEM_WARP_1BIT>(weight_1bit_smem_dst, weight_1bit_gmem_src, enable_copy);
    }

    if constexpr (Bits::USE_2BIT) {
        copy_weight_segment_G2S<SMEM_WARP_2BIT>(weight_2bit_smem_dst, weight_2bit_gmem_src, enable_copy);
    }

    if constexpr (Bits::USE_4BIT) {
        copy_weight_segment_G2S<SMEM_WARP_4BIT>(weight_4bit_smem_dst, weight_4bit_gmem_src, enable_copy);
    }
}