# Standalone benchmark for primus_turbo::quantize_mxfp8_impl
# ----------------------------------------------------------
# Compiles the benchmark driver together with the REAL kernel translation unit
# (csrc/kernels/quantization/quantization_mxfp8.cu) so the kernel code is never
# duplicated. The only project dependency is the header include path.

HIPCC   ?= hipcc
ARCH    ?= gfx1250

# Repo layout: this dir is <repo>/standalone_benchmark
REPO_ROOT := ..
INCDIR    := $(REPO_ROOT)/csrc/include
KERNEL    := $(REPO_ROOT)/csrc/kernels/quantization/quantization_mxfp8.cu
DRIVER    := bench_quantize_mxfp8.cpp

CXXFLAGS  := -O3 -std=c++17 --offload-arch=$(ARCH) -I$(INCDIR)

TARGET    := bench_quantize_mxfp8

# Self-contained bandwidth probe (no project dependency).
BW_DRIVER := bench_elementwise_add.cpp
BW_TARGET := bench_elementwise_add
BW_FLAGS  := -O3 -std=c++17 --offload-arch=$(ARCH)

.PHONY: all clean run run-bw

all: $(TARGET) $(BW_TARGET)

# Rebuild when any project header changes too (headers are compiled into the .cu).
HEADERS := $(shell find $(INCDIR) -name '*.h' -o -name '*.cuh' 2>/dev/null)

$(TARGET): $(DRIVER) $(KERNEL) $(HEADERS)
	$(HIPCC) $(CXXFLAGS) $(DRIVER) $(KERNEL) -o $(TARGET)

$(BW_TARGET): $(BW_DRIVER)
	$(HIPCC) $(BW_FLAGS) $(BW_DRIVER) -o $(BW_TARGET)

run: $(TARGET)
	./$(TARGET)

run-bw: $(BW_TARGET)
	./$(BW_TARGET)

clean:
	rm -f $(TARGET) $(BW_TARGET)
