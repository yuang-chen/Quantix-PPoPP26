#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// FP6 support removed - only FP2, FP3, and FP4 are supported

cudaError_t quantix_linear_kernel(const int    Exponent,
                                  const int    Mantissa,
                                  cudaStream_t stream,
                                  const uint4* Weight,
                                  const half*  Scales,
                                  const half*  B,
                                  half*        C,
                                  const size_t M_Global,
                                  const size_t N_Global,
                                  const size_t K_Global,
                                  float*       Reduction_Workspace,
                                  int          Split_K);
/*
 * In-place weight prepacking (C++ interface).
 */
void quantix_pack_weights(
    const int Exponent, const int Mantissa, int* packed_weights, int* FPxWeights, size_t M, size_t K);
void quantix_dequant_to_fp16(const int      Exponent,
                             const int      Mantissa,  // fpx
                             half*          A_16bit_h,
                             unsigned char* A_6bit_h,
                             size_t         M,
                             size_t         K,
                             half*          scale);

/*
 * quantizing (CPU interface).
 */
void quantix_quantize_fp16_to_fp3(const uint16_t* weight_16bit, uint8_t* weight_3bit_packed, size_t M, size_t K);
// void check_lookup_table_fp16(
//     half* output_val, const half* input_idx, const half* center_val, size_t M_Global, size_t K_Global, int
//     NUM_CENTERS);
#ifdef PYTORCH_API
#include <torch/extension.h>
/*
 * Computes FPx-FP16 GEMM (PyTorch interface) - FP2, FP3, FP4 only
 */
torch::Tensor quantix_linear_forward_cuda(
    int Exponent, int Mantissa, torch::Tensor _in_feats, torch::Tensor _weights, torch::Tensor _scales, int splitK = 1);

/*
 * Weight prepacking (PyTorch interface) - FP2, FP3, FP4 only
 */
torch::Tensor quantix_pack_weights_cpu(int Exponent, int Mantissa, torch::Tensor fpx_tensor);

/*
 * Dequant an FPx matrix to FP16 (PyTorch interface) - FP2, FP3, FP4 only
 */
torch::Tensor quantix_dequant_cpu(int Exponent, int Mantissa, torch::Tensor fpx_tensor, torch::Tensor fp16_scale);
#endif