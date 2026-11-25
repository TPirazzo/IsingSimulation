NVCC = nvcc
CXX = g++

NVCC_FLAGS = -O3 -std=c++17 -Iinclude
CXX_FLAGS  = -O3 -std=c++17 -Iinclude

CUDA_PATH ?= /usr/local/cuda
LDFLAGS = -L$(CUDA_PATH)/lib64 -lcudart

TARGET = build/ising_sim
OBJS = build/lattice.o build/io.o build/main.o

all: directories $(TARGET)

directories:
	mkdir -p build data

build/lattice.o: src/lattice.cu include/lattice.cuh include/cuda_utils.cuh
	$(NVCC) $(NVCC_FLAGS) -c src/lattice.cu -o build/lattice.o

build/io.o: src/io.cpp include/io.h
	$(CXX) $(CXX_FLAGS) -c src/io.cpp -o build/io.o

build/main.o: src/main.cpp include/lattice.cuh include/io.h include/cuda_utils.cuh
	$(CXX) $(CXX_FLAGS) -c src/main.cpp -o build/main.o

$(TARGET): $(OBJS)
	$(CXX) $(OBJS) -o $(TARGET) $(LDFLAGS)

clean:
	rm -rf build data/*.pgm
