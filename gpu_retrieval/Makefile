CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -fopenmp -march=native
NVCC     ?= nvcc
ARCH     ?= native
NVFLAGS  ?= -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -fopenmp -lineinfo
CPU_SRC  = src/cpu_pipeline.cpp
GPU_SRC  = src/gpu_pipeline.cu
HEADERS  = $(wildcard src/*.h)
.PHONY: all cpu gpu workers clean test
all: cpu
cpu: bench_cpu retrieval_cpu
gpu: bench_gpu retrieval_gpu
workers: retrieval_cpu retrieval_gpu
bench_cpu: src/main_cpu.cpp $(CPU_SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) src/main_cpu.cpp $(CPU_SRC) -o $@
bench_gpu: src/main_gpu.cu $(GPU_SRC) $(CPU_SRC) $(HEADERS)
	$(NVCC) $(NVFLAGS) src/main_gpu.cu $(GPU_SRC) $(CPU_SRC) -lcublas -o $@
retrieval_cpu: src/retrieval_worker.cpp $(CPU_SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) src/retrieval_worker.cpp $(CPU_SRC) -o $@
retrieval_gpu: src/retrieval_worker.cpp $(GPU_SRC) $(CPU_SRC) $(HEADERS)
	$(NVCC) $(NVFLAGS) -DUSE_CUDA src/retrieval_worker.cpp $(GPU_SRC) $(CPU_SRC) -lcublas -o $@
test: cpu
	$(CXX) $(CXXFLAGS) -Isrc tests/test_cpu.cpp $(CPU_SRC) -o /tmp/pgc_test_cpu
	/tmp/pgc_test_cpu
	python3 -m unittest discover -s tests -v
clean:
	rm -f bench_cpu bench_gpu retrieval_cpu retrieval_gpu
