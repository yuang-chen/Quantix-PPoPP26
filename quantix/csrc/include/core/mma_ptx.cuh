/***************************************************************************
 * Copyright 2023 The FLash-LLM Authors. All rights reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 ***************************************************************************/
#ifndef PTX_MMA_CUH
#define PTX_MMA_CUH

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <assert.h>

// https://docs.nvidia.com/cuda/parallel-thread-execution/index.html?highlight=ldmatrix%2520sync%2520aligned%2520x2%2520m8n8%2520shared%2520b16#warp-level-matrix-instructions-ldmatrix
//  Single tensor load (2x32-bit registers)
// Single tensor load (2x32-bit registers)
__device__ __forceinline__ void LDMATRIX_X2_M8N8_B16(uint32_t* regs, uint32_t smem_ptr)
{
    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(regs[0]), "=r"(regs[1])
                 : "r"(smem_ptr));
}

// Multiple tensor load (4x32-bit registers)
__device__ __forceinline__ void LDMATRIX_X4_M8N8_B16(uint32_t* regs, uint32_t smem_ptr)
{
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(regs[0]), "=r"(regs[1]), "=r"(regs[2]), "=r"(regs[3])
                 : "r"(smem_ptr));
}

__device__ __forceinline__ void
MMA_FP16_M16N8K16(uint32_t __restrict__ c[], uint32_t __restrict__* a, uint32_t __restrict__* b)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
        "{ %0, %1, %2, %3},"
        "{ %4, %5, %6, %7 },"
        "{ %8, %9 },"
        "{ %10, %11, %12, %13 };"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

#endif