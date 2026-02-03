#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "fpx_linear.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    // FP2, FP3, FP4 Interfaces
    m.def("linear_forward_cuda", &quantix_linear_forward_cuda, "Computes low-bit FP16 GEMM (FP2/FP3/FP4).");
    m.def("pack_weights_cpu", &quantix_pack_weights_cpu, "Low-bit weight prepacking (FP2/FP3/FP4).");
    m.def("dequant_cpu", &quantix_dequant_cpu, "Dequantize weight from low-bit to fp16 (FP2/FP3/FP4).");
}