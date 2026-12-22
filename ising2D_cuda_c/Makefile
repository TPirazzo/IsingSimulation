# Set the compiler
NVCC = nvcc
CXX = g++

# Set the cuda path only if it is not already set 
CUDA_PATH ?= /usr/local/cuda

# Flags meaning:
# -03: abilitate the maximum optimization methods in the compilation
# -std=c++11: set the c++ standard compatible with the jetson board
# -Iinclude: tell to the compilator to look for the header files alsoin the \include repo
NVCC_FLAGS = -O3 -std=c++14 -Iinclude
CXX_FLAGS  = -O3 -std=c++14 -Iinclude -I$(CUDA_PATH)/include

# linker flags
LDFLAGS = -L$(CUDA_PATH)/lib64 -lcudart

# Final executable file
TARGET1 = build/ising2d_init
TARGET2 = build/ising_single_step
TARGET3 = build/ising_single_step_iterated
TARGET4 = build/ising_multi_step
TARGET5 = build/ising_imp


# Shared object files (used by both executables)
COMMON_OBJS = build/lattice.o build/io.o

# Specific object files for each main
OBJS1 = $(COMMON_OBJS) build/main.o
OBJS2 = $(COMMON_OBJS) build/observables.o build/main_single_step.o
OBJS3 = $(COMMON_OBJS) build/observables.o build/main_single_step_iterated.o
OBJS4 = $(COMMON_OBJS) build/observables.o build/main_multi_step.o
OBJS5 = build/split_lattices.o build/io_imp.o build/main_full_simulation.o


# First execute TARGET
all: directories $(TARGET1) $(TARGET2) $(TARGET3) $(TARGET4) $(TARGET5)

# -p: if the repo already exist not create others
directories:
	mkdir -p build data

# Shared modules compilation
# -c: Compile separatly the intermiddiate files 
build/lattice.o: src/lattice.cu include/lattice.cuh include/cuda_utils.cuh
	$(NVCC) $(NVCC_FLAGS) -c src/lattice.cu -o build/lattice.o

build/cuda_utils.o: src/cuda_utils.cu include/cuda_utils.cuh
	$(NVCC) $(NVCC_FLAGS) -c src/cuda_utils.cu -o build/cuda_utils.o

build/observables.o: src/observables.cu include/observables.cuh include/cuda_utils.cuh include/lattice.cuh
	$(NVCC) $(NVCC_FLAGS) -c src/observables.cu -o build/observables.o

build/io.o: src/io.cpp include/io.h include/observables.cuh
	$(CXX) $(CXX_FLAGS) -c src/io.cpp -o build/io.o

# Initialization main compilation
build/main.o: src/main.cpp include/lattice.cuh include/io.h include/cuda_utils.cuh
	$(CXX) $(CXX_FLAGS) -c src/main.cpp -o build/main.o

# Single step main compilation
build/main_single_step.o: src/main_single_step.cpp include/lattice.cuh include/io.h include/cuda_utils.cuh include/observables.cuh
	$(CXX) $(CXX_FLAGS) -c src/main_single_step.cpp -o build/main_single_step.o

# Single step iterated main compilation
build/main_single_step_iterated.o: src/main_single_step_iterated.cpp include/lattice.cuh include/io.h include/cuda_utils.cuh include/observables.cuh
	$(CXX) $(CXX_FLAGS) -c src/main_single_step_iterated.cpp -o build/main_single_step_iterated.o

# Single step iterated main compilation
build/main_multi_step.o: src/main_multi_step.cpp include/lattice.cuh include/io.h include/cuda_utils.cuh include/observables.cuh
	$(CXX) $(CXX_FLAGS) -c src/main_multi_step.cpp -o build/main_multi_step.o

build/split_lattices.o: src/split_lattices.cu include/split_lattices.cuh include/cuda_utils.cuh
	$(NVCC) $(NVCC_FLAGS) -c src/split_lattices.cu -o build/split_lattices.o

build/io_imp.o: src/io_imp.cpp include/io_imp.h include/split_lattices.cuh
	$(CXX) $(CXX_FLAGS) -c src/io_imp.cpp -o build/io_imp.o

build/main_full_simulation.o: src/main_full_simulation.cpp include/split_lattices.cuh include/io_imp.h include/cuda_utils.cuh
	$(CXX) $(CXX_FLAGS) -c src/main_full_simulation.cpp -o build/main_full_simulation.o


# Put toghether all the intermidiate object files
$(TARGET1): $(OBJS1)
	$(CXX) $(OBJS1) -o $(TARGET1) $(LDFLAGS)

$(TARGET2): $(OBJS2)
	$(CXX) $(OBJS2) -o $(TARGET2) $(LDFLAGS)

$(TARGET3): $(OBJS3)
	$(CXX) $(OBJS3) -o $(TARGET3) $(LDFLAGS)

$(TARGET4): $(OBJS4)
	$(CXX) $(OBJS4) -o $(TARGET4) $(LDFLAGS)

$(TARGET5): $(OBJS5)
	$(CXX) $(OBJS5) -o $(TARGET5) $(LDFLAGS)

# With the command "make clean" remove the .o files saved in build and created images
clean:
	-rm build/*.o $(TARGET1) $(TARGET2) $(TARGET3) $(TARGET4) $(TARGET5) data/*.pgm data/*.log data/*.csv
