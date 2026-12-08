HIP_PATH?= /opt/rocm/hip
HIPCC=$(HIP_PATH)/bin/hipcc
GEM5_PATH?= ../../platform
CFLAGS+= -I$(GEM5_PATH)/include
LDFLAGS+= -L$(GEM5_PATH)/util/m5/build/x86/out -lm5
BIN_DIR?= ./bin

GEMM: $(BIN_DIR)/GEMM

$(BIN_DIR)/GEMM: GEMM.cpp $(BIN_DIR)
	$(HIPCC) $(CFLAGS) --amdgpu-target=gfx900,gfx902 $(CXXFLAGS) GEMM.cpp $(LDFLAGS) -o $(BIN_DIR)/GEMM

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

clean:
	rm -rf $(BIN_DIR)

.PHONY: GEMM clean
