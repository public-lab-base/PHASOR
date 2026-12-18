NVCC ?= nvcc
ARCH ?= sm_110
CUDA_TARGET ?= /usr/local/cuda-13.0/targets/sbsa-linux
ENGINE ?= ../../../phasor_code/engine
BIN ?= bin
NVCCFLAGS ?= -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -fPIC -I$(ENGINE) -I. -I$(CUDA_TARGET)/include -L$(CUDA_TARGET)/lib
LDLIBS ?= -luring -lcufile

all: $(BIN)/data_path_bench $(BIN)/expert_read_bench

$(BIN)/libdatapaths.a: data_paths.cu gguf.c safetensors.c gguf.h $(ENGINE)/staging.h
	mkdir -p $(BIN)
	$(NVCC) $(NVCCFLAGS) -c -o $(BIN)/data_paths.o data_paths.cu
	gcc -O2 -fPIC -I. -c -o $(BIN)/gguf.o gguf.c
	gcc -O2 -fPIC -I. -c -o $(BIN)/safetensors.o safetensors.c
	ar rcs $@ $(BIN)/data_paths.o $(BIN)/gguf.o $(BIN)/safetensors.o

$(BIN)/data_path_bench: data_path_bench.cu cpucost.h $(BIN)/libdatapaths.a
	$(NVCC) $(NVCCFLAGS) -o $@ data_path_bench.cu $(BIN)/libdatapaths.a $(LDLIBS)

$(BIN)/expert_read_bench: expert_read_bench.cu cpucost.h $(BIN)/libdatapaths.a
	$(NVCC) $(NVCCFLAGS) -o $@ expert_read_bench.cu $(BIN)/libdatapaths.a $(LDLIBS)

clean:
	rm -rf $(BIN)
