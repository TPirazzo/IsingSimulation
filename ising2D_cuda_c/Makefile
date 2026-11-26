# Set the compiler
NVCC = nvcc
CXX = g++

# Set the cuda path only if it is not already set 
CUDA_PATH ?= /usr/local/cuda

# Flags meaning:
# -03: abilitate the maximum optimization methods in the compilation
# -std=c++11: set the c++ standard compatible with the jetson board
# -Iinclude: tell to the compilator to look for the header files alsoin the \include repo
NVCC_FLAGS = -O3 -std=c++11 -Iinclude
CXX_FLAGS  = -O3 -std=c++11 -Iinclude -I$(CUDA_PATH)/include

# linker flags
LDFLAGS = -L$(CUDA_PATH)/lib64 -lcudart

# Final executable file
TARGET = build/ising2d
# Intermediate files to build before the final program
OBJS = build/lattice.o build/io.o build/main.o

# First execute TARGET
all: directories $(TARGET)

# -p: if the repo already exist not create others
directories:
	mkdir -p build data

# -c: Compile separatly the intermiddiate files 
build/lattice.o: src/lattice.cu include/lattice.cuh include/cuda_utils.cuh
	$(NVCC) $(NVCC_FLAGS) -c src/lattice.cu -o build/lattice.o

build/io.o: src/io.cpp include/io.h
	$(CXX) $(CXX_FLAGS) -c src/io.cpp -o build/io.o

build/main.o: src/main.cpp include/lattice.cuh include/io.h include/cuda_utils.cuh
	$(CXX) $(CXX_FLAGS) -c src/main.cpp -o build/main.o

# Put toghether all the intermidiate object files
$(TARGET): $(OBJS)
	$(CXX) $(OBJS) -o $(TARGET) $(LDFLAGS)

# With the command "make clean" remove the .o files saved in build and created images
clean:
	rm -rf build data/*.pgm
