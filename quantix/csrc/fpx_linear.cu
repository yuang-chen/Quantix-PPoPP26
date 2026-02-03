
#include "kernel/gemm_3bit_reg.cuh"
#include "kernel/gemm_even_bit_reg.cuh"
#include "kernel/gemm_low_bit_reg.cuh"
#include "kernel/gemm_low_bit_smem.cuh"
#include "kernel/reduction.cuh"
#include "quantization/cpu/bit_pack.h"
#include "quantization/cpu/dequant.h"
#include "quantization/cpu/quant.h"

#include <algorithm>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <type_traits>

// Kernel selector as a variable template; function pointer
template<typename BlockConfig, typename OutputDataType, int Exponent, int Mantissa>
constexpr auto QX_GEMM_Kernel = [] {
    constexpr int BIT_WIDTH = Exponent + Mantissa + 1;

    if constexpr (BIT_WIDTH == 3) {
        return &qx_gemm_3bit_kernel_reg<BlockConfig, OutputDataType, 3>;
    }
    else if constexpr (BIT_WIDTH == 2 || BIT_WIDTH == 4) {
        return &qx_gemm_even_bit_kernel_reg<BlockConfig, OutputDataType, BitSegments<BIT_WIDTH>>;
    }
    else {
        static_assert(BIT_WIDTH == 2 || BIT_WIDTH == 3 || BIT_WIDTH == 4,
                      "Only 2, 3, and 4-bit quantization supported");
        return nullptr;
    }
}();

template<typename BlockConfig, int BIT_WIDTH>
constexpr int get_smem_size()
{
    if constexpr (BIT_WIDTH == 3) {
        return SMEM_BLOCK_1BIT + SMEM_BLOCK_2BIT;
    }
    else if constexpr (BIT_WIDTH == 4) {
        return SMEM_BLOCK_4BIT;
    }
    else if constexpr (BIT_WIDTH == 2) {
        return SMEM_BLOCK_2BIT;
    }
    else {
        static_assert(BIT_WIDTH == 2 || BIT_WIDTH == 3 || BIT_WIDTH == 4,
                      "Only 2, 3, and 4-bit quantization supported");
        return -1;
    }
}

template<typename BlockConfig, typename OutputDataType, int Exponent, int Mantissa>
static void Kernel_Ex(cudaStream_t    stream,
                      const uint4*    Weight,
                      const half*     Scales,
                      const half*     Activation,
                      OutputDataType* Accumulation,
                      const size_t    M_Global,
                      const size_t    N_Global,
                      const size_t    K_Global,
                      int             Split_K)
{
#ifdef DEBUG_MODE

    printf("\n");
    printf("Launcher.cu->Kernel_Ex():\n");
    printf("M: %zu, N: %zu, K: %zu, SplitK: %d\n", M_Global, N_Global, K_Global, Split_K);
    printf("BLOCK_M: %d, BLOCK_K: %d, BLOCK_N: %d\n", BlockConfig::BLOCK_M, BlockConfig::BLOCK_K, BlockConfig::BLOCK_N);
#endif

    constexpr int Bit_Width   = 1 + Exponent + Mantissa;
    constexpr int SMEM_WEIGHT = get_smem_size<BlockConfig, Bit_Width>();

    static size_t SHMEM_SZ = std::max(SMEM_ACTIV + SMEM_WEIGHT, SMEM_ACCUM);
    cudaFuncSetAttribute(QX_GEMM_Kernel<BlockConfig, OutputDataType, Exponent, Mantissa>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         SHMEM_SZ);
    //! Matrix Layout:
    // C = A * B where:
    // A (M×K): Weight matrix in FP6, row-major
    // B (K×N): Activation matrix in FP16, column-major
    // C (M×N): Output matrix in FP16, column-major

    size_t dimN = (N_Global - 1) / BlockConfig::BLOCK_N + 1;  // BLOCK_N = 8, 16, 32, 64
    size_t dimM = M_Global * Split_K / BlockConfig::BLOCK_M;  // BLOCK_M = 256
    //! Split-K = 2:
    // Original:          Split-K=2:
    // A * B = C         (A1 * B1) + (A2 * B2) = C

    // [M×K] * [K×N]     [M×K/2] * [K/2×N]   +   [M×K/2] * [K/2×N]
    //                   \__ Batch 0 __/       +   \__ Batch 1 __/
    // Multiple thread blocks work on different K-splits simultaneously
    // Each split accesses a smaller portion of the matrices

    dim3 GridDim(dimN, dimM, 1);
    dim3 BlockDim(WARP_SIZE * BlockConfig::NUM_WARPS, 1, 1);

    // Matrix C (M×N) Computation Organization:

    // 1. Grid-Level Distribution (Thread Blocks)
    // ----------------------------------------------
    // GridDim.x = N/BLOCK_N (columns)    // Maps to matrix columns for coalesced access
    // GridDim.y = M/BLOCK_M (rows)       // Maps to matrix rows

    // Why map columns to GridDim.x?
    // - Matrix C is stored in column-major format:
    //   [col0]: C[0,0], C[1,0], C[2,0], ..., C[M-1,0]  // Contiguous in memory
    //   [col1]: C[0,1], C[1,1], C[2,1], ..., C[M-1,1]  // Contiguous in memory
    //   ...

    // - When consecutive thread blocks along x process consecutive columns:
    //   Block(0,0) → col0   // Threads write to contiguous addresses
    //   Block(1,0) → col1   // Next block writes to next contiguous segment
    //   Block(2,0) → col2   // Maintains coalesced memory access pattern

    // - Benefits:
    //   1. Coalesced global memory writes (threads in a warp access consecutive addresses)
    //   2. Better memory throughput (fewer memory transactions)
    //   3. Efficient cache utilization (spatial locality)

    // 2. Block-Level Distribution (4 Warps)
    // ----------------------------------------------
    // Each Thread Block processes 256×BLOCK_N elements:
    // [Warp 0] → Rows   0-63  × BLOCK_N columns
    // [Warp 1] → Rows  64-127 × BLOCK_N columns
    // [Warp 2] → Rows 128-191 × BLOCK_N columns
    // [Warp 3] → Rows 192-255 × BLOCK_N columns

    // 3. Warp-Level Distribution (Tensor Core Operations)
    // ----------------------------------------------
    // Each Warp (64×BLOCK_N sub-tile) uses multiple 16×8×16 MMA operations:
    // - 4 MMA ops in row dimension    (64/16 = 4 MMAs per warp-row)
    // - BLOCK_N/8 MMA ops in column dimension (1,2,4,8 MMAs per warp-column)

    // Example for BLOCK_N=64:
    // [16×8][16×8][16×8][16×8][16×8][16×8][16×8][16×8]  // 4 row blocks
    // [16×8][16×8][16×8][16×8][16×8][16×8][16×8][16×8]  // × 8 column blocks
    // [16×8][16×8][16×8][16×8][16×8][16×8][16×8][16×8]  // = 32 MMA operations
    // [16×8][16×8][16×8][16×8][16×8][16×8][16×8][16×8]  // per warp

    // Total MMA operations per warp = 4 * (BLOCK_N/8) = BLOCK_N/2

#ifdef DEBUG_MODE
    printf(
        "GridDim.x: %d, GridDim.y: %d, GridDim.z: %d, BlockDim.x: %d, BlockDim.y: %d, BlockDim.z: %d SHMEM_SZ: %zu\n",
        GridDim.x,
        GridDim.y,
        GridDim.z,
        BlockDim.x,
        BlockDim.y,
        BlockDim.z,
        SHMEM_SZ);
    printf("\n");
#endif
    QX_GEMM_Kernel<BlockConfig, OutputDataType, Exponent, Mantissa><<<GridDim, BlockDim, SHMEM_SZ, stream>>>(
        Weight, Scales, Activation, Accumulation, M_Global, N_Global, K_Global, Split_K);
}

inline size_t align_N_power_of_2(size_t N_Global)
{
    // Align N to the nearest supported size
    if (N_Global <= 8)
        return 8;
    if (N_Global <= 16)
        return 16;
    if (N_Global <= 32)
        return 32;
    if (N_Global <= 64)
        return 64;
    if (N_Global <= 128)
        return 128;

    // For N > 128, round up to next multiple of 128
    return ((N_Global - 1) / 128 + 1) * 128;
}

template<int Exponent, int Mantissa>
cudaError_t quantix_gemm_kernel(
    cudaStream_t stream,
    const uint4* Weight,
    const half*  Scales,
    const half*  Activation,
    half*        Accumulation,
    const size_t M_Global,
    const size_t N_Global,
    const size_t K_Global,
    float*       Reduction_Workspace,  // Reduction_Workspace_Size = Split_K * M_Global * N_Global * sizeof(fp32)
    int          Split_K)
{
    assert(M_Global % 256 == 0);
    assert(K_Global % 64 == 0);
    assert(N_Global > 0);

    // Work around to support more N shapes:
    size_t N_PowerOf2 = align_N_power_of_2(N_Global);

    // The Root Cause is NOW Clear!
    // The shared memory requirement scales linearly with batch size N because:
    // Larger N → Larger BLOCK_N (to process more columns per block)
    // Larger BLOCK_N → More activation/accumulation storage needed
    // L40's 100KB shared memory limit creates the hard occupancy cliff
    // This is exactly why we see the occupancy drop from 16.67% to 8.33% at N=64,
    // the shared memory requirement exceeds ~35KB per block, forcing only 1 block per SM instead of 2-3.
    // So the answer is: No, shared memory sizes are not fixed,
    // they scale proportionally with the batch size through the BLOCK_N parameter!

    if (Split_K == 1) {
        switch (N_PowerOf2) {
            case 8:
                // warps per row: 4, warps per col: 1
                // MMAs per row-warp: 1, MMAs per col-warp: 1-8
                Kernel_Ex<BlockConfig<4, 1, 4, 1>, half, Exponent, Mantissa>(
                    stream, Weight, Scales, Activation, Accumulation, M_Global, N_Global, K_Global, Split_K);
                break;
            case 16:
                Kernel_Ex<BlockConfig<4, 1, 4, 2>, half, Exponent, Mantissa>(
                    stream, Weight, Scales, Activation, Accumulation, M_Global, N_Global, K_Global, Split_K);
                break;
            case 32:
                Kernel_Ex<BlockConfig<4, 1, 4, 4>, half, Exponent, Mantissa>(
                    stream, Weight, Scales, Activation, Accumulation, M_Global, N_Global, K_Global, Split_K);
                break;
            case 64:
                Kernel_Ex<BlockConfig<4, 1, 4, 8>, half, Exponent, Mantissa>(
                    stream, Weight, Scales, Activation, Accumulation, M_Global, N_Global, K_Global, Split_K);
                break;
            case 128:
                Kernel_Ex<BlockConfig<4, 1, 4, 8>, half, Exponent, Mantissa>(
                    stream, Weight, Scales, Activation, Accumulation, M_Global, N_Global, K_Global, Split_K);
                break;
            default:
                if (N_PowerOf2 % 128 != 0) {
                    printf("FP6LLM_API Error: Unsupported N dimension %zu!\n", N_PowerOf2);
                    return cudaErrorUnknown;
                }
                Kernel_Ex<BlockConfig<4, 1, 4, 8>, half, Exponent, Mantissa>(
                    stream, Weight, Scales, Activation, Accumulation, M_Global, N_Global, K_Global, Split_K);
                break;
        }
    }
    else {
        switch (N_PowerOf2) {
            case 8:
                Kernel_Ex<BlockConfig<4, 1, 4, 1>, float, Exponent, Mantissa>(
                    stream, Weight, Scales, Activation, Reduction_Workspace, M_Global, N_Global, K_Global, Split_K);
                break;
            case 16:
                Kernel_Ex<BlockConfig<4, 1, 4, 2>, float, Exponent, Mantissa>(
                    stream, Weight, Scales, Activation, Reduction_Workspace, M_Global, N_Global, K_Global, Split_K);
                break;
            case 32:
                Kernel_Ex<BlockConfig<4, 1, 4, 4>, float, Exponent, Mantissa>(
                    stream, Weight, Scales, Activation, Reduction_Workspace, M_Global, N_Global, K_Global, Split_K);
                break;
            case 64:
                Kernel_Ex<BlockConfig<4, 1, 4, 8>, float, Exponent, Mantissa>(
                    stream, Weight, Scales, Activation, Reduction_Workspace, M_Global, N_Global, K_Global, Split_K);
                break;
            case 128:
                Kernel_Ex<BlockConfig<4, 1, 4, 8>, float, Exponent, Mantissa>(
                    stream, Weight, Scales, Activation, Reduction_Workspace, M_Global, N_Global, K_Global, Split_K);
                break;
            default:
                if (N_PowerOf2 % 128 != 0) {
                    printf("FP6LLM_API Error: Unsupported N dimension %zu!\n", N_PowerOf2);
                    return cudaErrorUnknown;
                }
                Kernel_Ex<BlockConfig<4, 1, 4, 8>, float, Exponent, Mantissa>(
                    stream, Weight, Scales, Activation, Reduction_Workspace, M_Global, N_Global, K_Global, Split_K);
                break;
        }
        // Reduction for SplitK
        dim3 GridDim((M_Global * N_Global) / REDUCTION_ELEMENT_PER_THREADBLOCK, 1, 1);
        dim3 BlockDim(WARP_SIZE, 1, 1);
        SplitK_Reduction<<<GridDim, BlockDim, 0, stream>>>(
            Accumulation, Reduction_Workspace, M_Global, N_Global, Split_K);
    }
    return cudaGetLastError();
}

// Legacy FP6 function removed - FP6 is no longer supported
// Only FP2 (E1M0), FP3 (E2M0), and FP4 (E3M0) are supported

cudaError_t quantix_linear_kernel(const int    Exponent,
                                  const int    Mantissa,
                                  cudaStream_t stream,
                                  const uint4* Weight,
                                  const half*  Scales,
                                  const half*  Activation,
                                  half*        Accumulation,
                                  const size_t M_Global,
                                  const size_t N_Global,
                                  const size_t K_Global,
                                  float*       Reduction_Workspace,
                                  int          Split_K)
{
    //
    // FP2: E1M0 (2-bit)
    if (Exponent == 1 && Mantissa == 0)
        return quantix_gemm_kernel<1, 0>(stream,
                                         Weight,
                                         Scales,
                                         Activation,
                                         Accumulation,
                                         M_Global,
                                         N_Global,
                                         K_Global,
                                         Reduction_Workspace,
                                         Split_K);
    // FP3: E2M0 (3-bit)
    if (Exponent == 2 && Mantissa == 0)
        return quantix_gemm_kernel<2, 0>(stream,
                                         Weight,
                                         Scales,
                                         Activation,
                                         Accumulation,
                                         M_Global,
                                         N_Global,
                                         K_Global,
                                         Reduction_Workspace,
                                         Split_K);

    // FP4: E3M0 (4-bit)
    if (Exponent == 3 && Mantissa == 0)
        return quantix_gemm_kernel<3, 0>(stream,
                                         Weight,
                                         Scales,
                                         Activation,
                                         Accumulation,
                                         M_Global,
                                         N_Global,
                                         K_Global,
                                         Reduction_Workspace,
                                         Split_K);

    printf(
        "QuantLLM_API Error: Unsupported Exponent=%d, Mantissa=%d! Only FP2 (E1M0), FP3 (E2M0), and FP4 (E3M0) are supported.\n",
        Exponent,
        Mantissa);
    exit(-1);
}

#ifdef PYTORCH_API
#include <ATen/ATen.h>
#include <torch/extension.h>

/////////////////////////////////////////////////// Legacy FP6 Interface Removed
////////////////////////////////////////////////////////////////////////
// FP6 support has been removed. Only FP2, FP3, and FP4 are supported.
// Use quantix_linear_forward_cuda with appropriate exponent/mantissa values instead.

// FP3 packing is handled by quantix_pack_weights_cpu

// Legacy FP6 weight prepacking removed - use quantix_pack_weights_cpu instead

// Legacy FP6 weight dequant removed - use quantix_dequant_cpu instead

/////////////////////////////////////////////////// New Interface Supporting FPx
////////////////////////////////////////////////////////////////////////
/*
Computes FPx-FP16 GEMM (PyTorch interface).

[Mathmatical Formula]
Standard definition of linear layer:    Out = In * trans(W), where In, Out, and W are stored in row-major.
After Equivalent transformation    :    trans(Out) = W * trans(In). Note that we do not perform "transpose" during
runtime, we instead interpret the In/Out as column-major matrices when calling our CUDA kernel.

[Inputs]
  _in_feats:  tensor of shape [Activation, IC];                  // half
  _weights:   int tensor of shape [OC, IC // 32 * x];   // x INT32 words contains 32 FPx weights.
  _scales:    tensor of shape [OC];                     // half
  splitK:     spliting the MatMul problem along K dimension for higher GPU utilization, default 1.
[Outputs]
  _out_feats: tensor of shape [Activation, OC];                  // half
*/
torch::Tensor quantix_linear_forward_cuda(
    int Exponent, int Mantissa, torch::Tensor _in_feats, torch::Tensor _weights, torch::Tensor _scales, int splitK = 1)
{
    int num_in_feats     = _in_feats.size(0);
    int num_in_channels  = _in_feats.size(1);
    int num_out_channels = _weights.size(0);
    assert(num_in_channels % 64 == 0);
    assert((num_in_channels / 32 * (1 + Exponent + Mantissa))
           == _weights.size(1));  // Making sure the K dimension is matched.
    //
    int M = num_out_channels;
    int K = num_in_channels;
    int N = num_in_feats;
    // Input Tensors
    auto weight   = reinterpret_cast<const uint4*>(_weights.data_ptr<int>());  // weights is [OC, IC] but in FP6.
    auto in_feats = reinterpret_cast<const half*>(_in_feats.data_ptr<at::Half>());
    auto scales   = reinterpret_cast<const half*>(_scales.data_ptr<at::Half>());
    // Output Tensors
    auto       options    = torch::TensorOptions().dtype(_in_feats.dtype()).device(_in_feats.device());
    at::Tensor _out_feats = torch::empty({num_in_feats, num_out_channels}, options);
    auto       out_feats  = reinterpret_cast<half*>(_out_feats.data_ptr<at::Half>());

    options                        = torch::TensorOptions().dtype(torch::kFloat32).device(_in_feats.device());
    at::Tensor _workspace          = torch::empty({splitK, num_in_feats, num_out_channels}, options);
    auto       Reduction_Workspace = reinterpret_cast<float*>(
        _workspace.data_ptr<float>());  // Reduction_Workspace_Size = Split_K * M_Global * N_Global * sizeof(fp32)
    //
    quantix_linear_kernel(Exponent,
                          Mantissa,
                          0,  // Using default stream here.
                          weight,
                          scales,
                          in_feats,
                          out_feats,
                          M,
                          N,
                          K,
                          Reduction_Workspace,
                          splitK);
    return _out_feats;
}

/*
 * Weight prepacking (Pytorch interface).
 * [Input & Output]
 *  fpx_tensor: int tensor of shape [OC, IC // 32 * x];
 * [Output]
 *  packed_tensor: int tensor of shape [OC, IC // 32 * x];
 */
torch::Tensor quantix_pack_weights_cpu(int Exponent, int Mantissa, torch::Tensor fpx_tensor)
{
    int BIT_WIDTH = 1 + Exponent + Mantissa;
    //
    size_t OC = fpx_tensor.size(0);
    size_t IC = fpx_tensor.size(1);
    assert(IC % BIT_WIDTH == 0);
    IC = IC * 32 / BIT_WIDTH;
    assert((OC % 256 == 0) && (IC % 64 == 0));
    auto packed_tensor     = torch::empty_like(fpx_tensor);
    auto packed_tensor_ptr = reinterpret_cast<int*>(packed_tensor.data_ptr<int>());
    auto fpx_tensor_ptr    = reinterpret_cast<int*>(fpx_tensor.data_ptr<int>());
    //
    quantix_pack_weights(Exponent, Mantissa, packed_tensor_ptr, fpx_tensor_ptr, OC, IC);
    return packed_tensor;
}

/*
 * Dequant a FPx matrix to a equivalent FP16 matrix using CPUs.
 * A useful tool to construct input matrices for the FP16 GEMM baseline.
 * [Input]
 *  fpx_tensor:  int  tensor of shape [OC, IC // 32 * x];   //
 *  fp16_scale:  half tensor of shape [OC];                 // for row-wise quantization.
 * [Output]
 *  fp16_tensor: half tensor of shape [OC, IC].
 */
torch::Tensor quantix_dequant_cpu(int Exponent, int Mantissa, torch::Tensor fpx_tensor, torch::Tensor fp16_scale)
{
    int BIT_WIDTH = 1 + Exponent + Mantissa;
    //
    int OC = fpx_tensor.size(0);
    assert(fpx_tensor.size(1) % BIT_WIDTH == 0);
    int IC = fpx_tensor.size(1) / BIT_WIDTH * 32;
    assert(fp16_scale.size(0) == OC);
    //
    auto fpx_tensor_ptr = reinterpret_cast<int*>(fpx_tensor.data_ptr<int>());
    auto fp16_scale_ptr = reinterpret_cast<half*>(fp16_scale.data_ptr<at::Half>());
    //
    auto       options         = torch::TensorOptions().dtype(fp16_scale.dtype()).device(fp16_scale.device());
    at::Tensor fp16_tensor     = torch::empty({OC, IC}, options);
    auto       fp16_tensor_ptr = reinterpret_cast<half*>(fp16_tensor.data_ptr<at::Half>());
    //
    quantix_dequant_to_fp16(
        Exponent, Mantissa, fp16_tensor_ptr, (unsigned char*)fpx_tensor_ptr, OC, IC, fp16_scale_ptr);
    //
    return fp16_tensor;
}
#endif