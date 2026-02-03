# Register Optimization Strategies for 3-bit Quantized GEMM Kernel

## Overview

The current 3-bit GEMM kernel uses significant register resources for accumulator storage:
- **Original**: `float accums_reg[num_mma_rows * num_mma_cols][THREAD_FRAGS]`
- **For COL_MMAS=8**: 4×4×8 = 128 FP32 registers per thread
- **For COL_MMAS=4**: 4×2×8 = 64 FP32 registers per thread

## Implemented Optimization: Register Tiling

### Strategy 1: Accumulator Tiling with Shared Memory Buffering

**Key Changes Made:**
```cpp
// OLD: Store all accumulators in registers
float accums_reg[num_mma_rows * num_mma_cols][THREAD_FRAGS];

// NEW: Only store current tile in registers + shared memory buffer
constexpr int ACCUM_TILE_SIZE = 2; // Process 2 row MMAs at a time
float accums_reg_tile[ACCUM_TILE_SIZE * num_mma_cols][THREAD_FRAGS];
__shared__ float accums_shared_buffer[BlockConfig::BLOCK_M][BlockConfig::BLOCK_N + ALIGN_4];
```

**Register Savings:**
- **COL_MMAS=8**: 128 → 32 FP32 registers (75% reduction)
- **COL_MMAS=4**: 64 → 16 FP32 registers (75% reduction)
- **COL_MMAS=2**: 32 → 8 FP32 registers (75% reduction)

**Implementation Details:**
1. **Tiled Computation Loop**: Process accumulator matrix in tiles
2. **Incremental Accumulation**: Store intermediate results to shared memory
3. **Atomic Operations**: Use `atomicAdd` for safe accumulation across tiles
4. **Custom Functions**: 
   - `compute_matrix_slice_3bit_tiled()`: Processes only subset of row MMAs
   - `store_accum_tile_to_shared()`: Efficiently transfers tile results

## Additional Optimization Strategies

### Strategy 2: Reduced Precision Accumulation

```cpp
// Use FP16 accumulators where precision permits
half accums_reg_fp16[num_mma_rows * num_mma_cols][THREAD_FRAGS];
// Convert to FP32 only at final write
```

**Benefits:**
- 50% register reduction
- Faster arithmetic on modern GPUs
- Requires careful precision analysis

### Strategy 3: K-Dimension Streaming

```cpp
// Process K dimension in smaller chunks, accumulating incrementally
constexpr int K_CHUNK_SIZE = 16;
for (int k_chunk = 0; k_chunk < K_Global; k_chunk += K_CHUNK_SIZE) {
    // Process chunk and accumulate to shared memory
    process_k_chunk(k_chunk, K_CHUNK_SIZE);
    store_partial_results_to_shared();
}
```

**Benefits:**
- Constant register usage regardless of K dimension
- Better cache locality
- Enables processing larger matrices

### Strategy 4: Double Buffering for Accumulators

```cpp
// Alternate between two accumulator register sets
float accums_reg_ping[REDUCED_SIZE][THREAD_FRAGS];
float accums_reg_pong[REDUCED_SIZE][THREAD_FRAGS];
bool use_ping = true;

// Compute on one set while storing the other
if (use_ping) {
    compute_on(accums_reg_ping);
    store_to_shared(accums_reg_pong);
} else {
    compute_on(accums_reg_pong);
    store_to_shared(accums_reg_ping);
}
```

### Strategy 5: Warp-Level Collaboration

```cpp
// Distribute accumulation across warp threads
__shared__ float warp_accum_buffer[WARP_SIZE][REDUCED_ACCUM_SIZE];

// Each thread computes subset of output elements
int elements_per_thread = total_elements / WARP_SIZE;
compute_subset(threadIdx.x % WARP_SIZE, elements_per_thread);

// Reduce across warp at the end
warp_reduce_accumulators();
```

## Performance Considerations

### Memory Bandwidth
- **Shared Memory**: ~19TB/s on A100
- **Register File**: ~90TB/s on A100
- **Trade-off**: Register pressure vs memory bandwidth

### Occupancy Impact
- **High Register Usage**: Limits active warps per SM
- **Optimal Target**: 1024-2048 threads per SM
- **Register Budget**: ~65K registers per SM

### Synchronization Overhead
- **Atomic Operations**: Can create contention
- **Block Synchronization**: Required for shared memory consistency
- **Warp Synchronization**: Lower overhead alternative

## Implementation Guidelines

### 1. Profiling First
```bash
# Use nsight compute to analyze register usage
ncu --metrics smsp__warps_active.avg.pct_of_peak_sustained_active kernel
```

### 2. Tile Size Selection
```cpp
// Balance between register savings and compute efficiency
constexpr int OPTIMAL_TILE_SIZE = min(4, num_mma_rows / 2);
```

### 3. Precision Analysis
```cpp
// Verify numerical accuracy with reduced precision
if (use_fp16_accum) {
    validate_precision(output_fp16, output_fp32, tolerance);
}
```

### 4. Memory Layout Optimization
```cpp
// Ensure coalesced access patterns
alignas(128) float accums_shared_buffer[ROWS][COLS + PADDING];
```

## Expected Performance Improvements

### Register Pressure Reduction
- **75% less accumulator registers**
- **2-4x higher occupancy potential**
- **Better scheduling flexibility**

### Memory Hierarchy Utilization
- **Shared memory as register cache**
- **Reduced register spilling**
- **Better L1 cache utilization**

### Scalability
- **Support for larger COL_MMAS configurations**
- **Future-proof for new GPU architectures**
- **Adaptable tile sizes**

## Usage Example

```cpp
// Configure tiling parameters
constexpr int ACCUM_TILE_SIZE = 2;  // Adjust based on register budget
constexpr int MAX_ACCUM_REGS = 32;  // Target register limit

// Launch with optimized kernel
quant_gemm_3bit_kernel_reg_optimized<<<grid, block, shared_mem>>>(
    weights, centers, activations, outputs, M, N, K, Split_K);
```

## Validation

### Numerical Correctness
1. **Compare outputs** with original implementation
2. **Check convergence** in training scenarios
3. **Validate precision** across different input ranges

### Performance Verification
1. **Measure occupancy** with profiling tools
2. **Check throughput** improvements
3. **Monitor memory usage** patterns

This optimization provides a foundation for further register usage improvements while maintaining computational correctness and performance. 