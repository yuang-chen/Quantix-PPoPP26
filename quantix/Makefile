# host compiler
HOST_COMPILER ?= g++
NVCC          := nvcc -ccbin $(HOST_COMPILER)

# internal flags
NVCCFLAGS   := -m$(shell getconf LONG_BIT)
CCFLAGS     := -fPIC
LDFLAGS     :=

ALL_CCFLAGS :=
ALL_CCFLAGS += $(NVCCFLAGS)
ALL_CCFLAGS += $(addprefix -Xcompiler ,$(CCFLAGS))

################################################################################
ALL_CCFLAGS += -DNO_PYTORCH
ALL_CCFLAGS += --std=c++17
ALL_CCFLAGS += -maxrregcount=255
ALL_CCFLAGS += --use_fast_math
ALL_CCFLAGS += --ptxas-options=-v,-warn-lmem-usage,--warn-on-spills
################################################################################

ALL_LDFLAGS :=
ALL_LDFLAGS += $(ALL_CCFLAGS)
ALL_LDFLAGS += $(addprefix -Xlinker ,$(LDFLAGS))

# Common includes and paths for CUDA
INCLUDES  := -I/usr/local/cuda/include/

# Gencode arguments
SMS ?= 80
# Generate SASS code for each SM architecture listed in $(SMS)
$(foreach sm,$(SMS),$(eval GENCODE_FLAGS += -gencode arch=compute_$(sm),code=sm_$(sm)))


HEAD_FILES = csrc/fpx_linear.cuh \
			 csrc/include/core/compute_mma_even.cuh \
			 csrc/include/core/compute_mma_fp3.cuh \
			 csrc/include/core/compute_mma_fp6.cuh \
			 csrc/include/core/compute_mma.cuh \
			 csrc/include/core/mma_ptx.cuh \
			 csrc/include/kernel/gemm_3bit_reg.cuh \
			 csrc/include/kernel/gemm_even_bit_reg.cuh \
			 csrc/include/kernel/gemm_low_bit_reg.cuh \
			 csrc/include/kernel/gemm_low_bit_smem.cuh \
			 csrc/include/kernel/gemm_low_bit.cuh \
			 csrc/include/kernel/gemm.cuh \
			 csrc/include/kernel/reduction.cuh \
			 csrc/include/memory/global.cuh \
			 csrc/include/memory/global_fp3.cuh \
			 csrc/include/memory/global_fp6.cuh \
			 csrc/include/memory/shared.cuh \
			 csrc/include/memory/shared_fp3.cuh \
			 csrc/include/memory/shared_fp6.cuh \
			 csrc/include/quantization/cpu/bit_pack.h \
			 csrc/include/quantization/cpu/bit_pack_3bit.h \
			 csrc/include/quantization/cpu/bit_unpack.h \
			 csrc/include/quantization/cpu/dequant.h \
			 csrc/include/quantization/cpu/quant.h \
			 csrc/include/quantization/gpu/dequant_parallel.cuh \
			 csrc/include/quantization/gpu/dequant_parallel_fp3.cuh \
			 csrc/include/quantization/gpu/dequant_parallel_even.cuh \

# Target rules
all: libfpx.so

libfpx.so: fpx.o
	$(EXEC) $(NVCC) --shared $(ALL_LDFLAGS) $(GENCODE_FLAGS) -o $@ $+ $(LIBRARIES)

fpx.o:  csrc/fpx_linear.cu $(HEAD_FILES)  
	$(EXEC) $(NVCC) $(INCLUDES) $(ALL_CCFLAGS) $(GENCODE_FLAGS) -o $@ -c $<

clean:
	rm -f libfpx.so fpx.o