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
// Extended from CUTLASS's source code

#ifndef PTX_CP_ASYNC_CUH
#define PTX_CP_ASYNC_CUH

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

/*
 * https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cp-async
 * Performs asynchronous copy from global memory to shared memory using cp.async PTX instruction.
 *
 * Template Parameters:
 *   SizeInBytes - Size of data to copy (must be 16 bytes)
 *
 * Parameters:
 *   smem_ptr - Destination pointer in shared memory
 *   global_ptr - Source pointer in global memory
 *   pred_guard - Predicate to conditionally enable/disable the copy (default: true)
 *
 * Implementation Details:
 * - Uses PTX inline assembly to generate cp.async instruction
 * - Converts shared memory pointer to PTX-compatible format using __cvta_generic_to_shared
 * - Creates predicate register to conditionally execute the copy
 * - Uses cache-global (cg) memory access modifier for optimal performance
 * - Instruction format: cp.async.cg.shared.global [dest], [src], size
 *
 * PTX Assembly Explanation:
 * .reg .pred p;                              // Declare predicate register
 * setp.ne.b32 p, %0, 0;                     // Set predicate if pred_guard != 0
 * @p cp.async.cg.shared.global [%1], [%2], %3; // Conditional async copy
 *  1. The mandatory .async qualifier indicates that the cp instruction will initiate the memory copy operation
 * asynchronously and control will return to the executing thread before the copy operation is complete.
 *  2. The .cg qualifier indicates caching of data only at global level cache L2 and not at L1 whereas .ca qualifier
 * indicates caching of data at all levels including L1 cache. Cache operator are treated as performance hints only.
 *  3. { 4, 8, 16 } are the only supported sizes for cp.async instruction.
 */
template<int SizeInBytes>
__device__ __forceinline__ void cp_async(half* smem_ptr, const half* global_ptr, bool pred_guard = true)
{
    static_assert(SizeInBytes == 16, "Size is not supported");
    unsigned smem_int_ptr = __cvta_generic_to_shared(smem_ptr);
    asm volatile("{ \n"
                 "  .reg .pred p;\n"                                 // Declares a predicate register named 'p'
                 "  setp.ne.b32 p, %0, 0;\n"                         // Sets p to true if pred_guard != 0
                 "  @p cp.async.cg.shared.global [%1], [%2], %3;\n"  // Only execute if p is true
                 "}\n" ::"r"((int)pred_guard),
                 "r"(smem_int_ptr),
                 "l"(global_ptr),
                 "n"(SizeInBytes));
}

/// Establishes an ordering w.r.t previously issued cp.async instructions. Does not block.
__device__ __forceinline__ void cp_async_group_commit()
{
    asm volatile("cp.async.commit_group;\n" ::);
}

/// Blocks until all but <N> previous cp.async.commit_group operations have committed.
template<int N>
__device__ __forceinline__ void cp_async_wait_group()
{
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

/// Blocks until all previous cp.async.commit_group operations have committed.
// cp.async.wait_all is equivalent to :
// cp.async.commit_group;
// cp.async.wait_group 0;
__device__ __forceinline__ void cp_async_wait_all()
{
    asm volatile("cp.async.wait_all;\n" ::);
}

#endif