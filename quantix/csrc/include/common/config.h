#pragma once
// User-defined data type
//  Custom vector type for packing 8 32-bit integers
struct int8 {
    int                 x, y, z, w, a, b, c, d;
    __host__ __device__ int8() {}
    __host__ __device__ int8(int x_, int y_, int z_, int w_, int a_, int b_, int c_, int d_):
        x(x_), y(y_), z(z_), w(w_), a(a_), b(b_), c(c_), d(d_)
    {
    }
} __attribute__((aligned(32)));

struct uint8 {
    unsigned int        x, y, z, w, a, b, c, d;
    __host__ __device__ uint8() {}
    __host__ __device__ uint8(unsigned int x_,
                              unsigned int y_,
                              unsigned int z_,
                              unsigned int w_,
                              unsigned int a_,
                              unsigned int b_,
                              unsigned int c_,
                              unsigned int d_):
        x(x_), y(y_), z(z_), w(w_), a(a_), b(b_), c(c_), d(d_)
    {
    }
} __attribute__((aligned(32)));

template<int NumCenters>
using packed_type_t = std::conditional_t<NumCenters == 4, uint2, std::conditional_t<NumCenters == 8, uint4, uint8>>;

// Hardware Parameters
#define WARP_SIZE 32
#define REG_BITS 32

// Tensor Core Parameters
#define MMA_M 16
#define MMA_N 8
#define MMA_K 16

// Memory Access Parameters
#define MEMORY_ACCESS_BITS 128  // LDS.128, cp_async.128

// Memory Padding
#define ALIGN_16 16  // byte
#define ALIGN_8 8    // half
#define ALIGN_4 4    // float

// Pipeline Configuration
#define PIPELINE_LEVEL 2

// Quantization Parameters
#define BITS_1 1
#define BITS_2 2
#define BITS_4 4

// Byte Sizes
#define FP16_BYTES 2
#define FP32_BYTES 4
#define UINT4_BYTES 16

#define FP32_FP16S 2
#define UINT4_FP32S 4
// Bit Sizes
#define BYTE_BITS 8
#define FP16_BITS 16
#define FP32_BITS 32
#define UINT4_BITS 128

// Register Allocation
#define THREAD_FRAGS 8
#define THREAD_FRAG_FP32 (THREAD_FRAGS / FP32_FP16S)  // Number of 32-bit words needed for 8 FP16 values

#define PACK_SIZE 8

template<int BIT_WIDTH_>
struct BitSegments {
    static constexpr int SEG_1BIT = 1;
    static constexpr int SEG_2BIT = 2;
    static constexpr int SEG_4BIT = 4;

    static constexpr bool USE_1BIT = BIT_WIDTH_ & SEG_1BIT;
    static constexpr bool USE_2BIT = BIT_WIDTH_ & SEG_2BIT;
    static constexpr bool USE_4BIT = BIT_WIDTH_ & SEG_4BIT;

    // Helper for array sizes
    static constexpr int SIZE_1BIT = USE_1BIT ? 1 : 0;
    static constexpr int SIZE_2BIT = USE_2BIT ? 2 : 0;
    static constexpr int SIZE_4BIT = USE_4BIT ? 4 : 0;

    static constexpr int BIT_WIDTH   = BIT_WIDTH_;
    static constexpr int NUM_CENTERS = 1 << BIT_WIDTH;
};

// Common configurations:
//   BlockConfig<4,1,4,1>  - in a block (4 warps per row, 1 warp per column), in a warp (4 MMA per row-warp, 1 MMA per
//   column-warp) 
//BlockConfig<4,1,4,2>  - in a block (4 warps per row, 1 warp per column), in a warp (4 MMA per
//   row-warp, 2 MMA per column-warp) BlockConfig<4,1,4,4>  - in a block (4 warps per row, 1 warp per column), in a warp
//   (4 MMA per row-warp, 4 MMA per column-warp) BlockConfig<4,1,4,8>  - in a block (4 warps per row, 1 warp per
//   column), in a warp (4 MMA per row-warp, 8 MMA per column-warp)
template<int ROW_WARPS_, int COL_WARPS_, int ROW_MMAS_, int COL_MMAS_>
struct BlockConfig {
    // Block-Level Parallelism
    static constexpr int ROW_WARPS   = ROW_WARPS_;
    static constexpr int COL_WARPS   = COL_WARPS_;
    static constexpr int NUM_WARPS   = ROW_WARPS * COL_WARPS;
    static constexpr int NUM_THREADS = NUM_WARPS * WARP_SIZE;

    // MMA Layout per Warp
    static constexpr int ROW_MMAS = ROW_MMAS_;
    static constexpr int COL_MMAS = COL_MMAS_;
    static constexpr int K_MMAS   = 4;

    // Tile Dimensions
    static constexpr int WARP_M = ROW_MMAS * MMA_M;  // 64
    static constexpr int WARP_N = COL_MMAS * MMA_N;  // 8, 16, 32, 64
    static constexpr int WARP_K = K_MMAS * MMA_K;    // 64

    static constexpr int BLOCK_M = WARP_M * ROW_WARPS;  // 256
    static constexpr int BLOCK_N = WARP_N * COL_WARPS;  // 8, 16, 32, 64
    static constexpr int BLOCK_K = WARP_K;              // 64
};

// Shared Memory Strides
#define SMEM_STRIDE_K (BlockConfig::BLOCK_K + ALIGN_16)  // 64 + 16 = 80
#define SMEM_STRIDE_M (BlockConfig::BLOCK_M + ALIGN_16)  // 64 + 16 = 80

// Shared Memory Sizes for Activation/Accumulation
#define SMEM_ACTIV (BlockConfig::BLOCK_N * SMEM_STRIDE_K * FP16_BYTES * PIPELINE_LEVEL)  // BLOCK_N*320
#define SMEM_ACCUM (BlockConfig::BLOCK_N * SMEM_STRIDE_M * FP32_BYTES)                   // BLOCK_N*320

// Weight Matrix Size (per Warp)
#define WARP_WEIGHT_ELEMS (BlockConfig::WARP_M * BlockConfig::WARP_K)  // 4096 elements per warp

// Shared Memory per Warp (after bit packing)
#define SMEM_WARP_1BIT (WARP_WEIGHT_ELEMS * BITS_1 / BYTE_BITS)  // 512B
#define SMEM_WARP_2BIT (WARP_WEIGHT_ELEMS * BITS_2 / BYTE_BITS)  // 1024B
#define SMEM_WARP_4BIT (WARP_WEIGHT_ELEMS * BITS_4 / BYTE_BITS)  // 2048B

// Total Shared Memory for Block (including pipeline buffers)
#define SMEM_BLOCK_1BIT (SMEM_WARP_1BIT * BlockConfig::NUM_WARPS * PIPELINE_LEVEL)  // 4KB
#define SMEM_BLOCK_2BIT (SMEM_WARP_2BIT * BlockConfig::NUM_WARPS * PIPELINE_LEVEL)  // 8KB
#define SMEM_BLOCK_4BIT (SMEM_WARP_4BIT * BlockConfig::NUM_WARPS * PIPELINE_LEVEL)  // 16KB
#define SMEM_BLOCK_7BIT (SMEM_BLOCK_1BIT + SMEM_BLOCK_2BIT + SMEM_BLOCK_4BIT)       // 28KB

// number of uint4 elements needed for loading from global memory per warp
#define NUM_UINT4_1BIT (WARP_WEIGHT_ELEMS * BITS_1 / UINT4_BITS)  // 32
#define NUM_UINT4_2BIT (WARP_WEIGHT_ELEMS * BITS_2 / UINT4_BITS)  // 64
#define NUM_UINT4_4BIT (WARP_WEIGHT_ELEMS * BITS_4 / UINT4_BITS)  // 128

#define SMEM_WARP_QWEIGHT (WARP_WEIGHT_ELEMS * BitSegments::BIT_WIDTH / BYTE_BITS)
#define SMEM_BLOCK_QWEIGHT (SMEM_WARP_QWEIGHT * BlockConfig::NUM_WARPS * PIPELINE_LEVEL)
#define NUM_UINT4_QWEIGHT (WARP_WEIGHT_ELEMS * BitSegments::BIT_WIDTH / UINT4_BITS)
