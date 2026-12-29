# Set the compiler
CXX = g++

# Flags meaning:
# -O3: enable maximum compiler optimizations
# -march=native: optimize for the local CPU architecture
# -g: include debug symbols for profiling (perf / gprof) without slowing down -O3
# -std=c++14: C++ standard compatible with Jetson boards
# -Iinclude: search header files in the include/ directory
CXX_FLAGS = -O3 -march=native -g -std=c++14 -Wall -Wextra -Iinclude

# Linker flags (empty for standard CPU build; add -fopenmp later)
LDFLAGS = 

# Final executable file
TARGET1 = build/ising2d_naive

# Shared object files (used by multiple executables)
COMMON_OBJS = build/Lattice.o build/Simulators.o build/SimulationHistory.o

# Specific object files for each main
OBJS1 = $(COMMON_OBJS) build/main_naive_sim.o

# Default target
all: directories $(TARGET1)

# Create output directories if they do not exist
directories:
	@mkdir -p build data

# Shared modules compilation
build/Lattice.o: src/Lattice.cpp include/Lattice.hpp
	$(CXX) $(CXX_FLAGS) -c src/Lattice.cpp -o build/Lattice.o

build/Simulators.o: src/Simulators.cpp include/Simulators.hpp include/Lattice.hpp
	$(CXX) $(CXX_FLAGS) -c src/Simulators.cpp -o build/Simulators.o

build/SimulationHistory.o: src/SimulationHistory.cpp include/SimulationHistory.hpp include/Lattice.hpp
	$(CXX) $(CXX_FLAGS) -c src/SimulationHistory.cpp -o build/SimulationHistory.o

# Main compilation
build/main_naive_sim.o: src/main_naive_sim.cpp include/Lattice.hpp include/Simulators.hpp include/SimulationHistory.hpp
	$(CXX) $(CXX_FLAGS) -c src/main_naive_sim.cpp -o build/main_naive_sim.o

# Link all intermediate object files
$(TARGET1): $(OBJS1)
	$(CXX) $(OBJS1) -o $(TARGET1) $(LDFLAGS)

# Clean build artifacts
clean:
	rm -f build/*.o $(TARGET1)

