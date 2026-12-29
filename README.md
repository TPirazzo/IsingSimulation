# IsingSimulation
This repository implements and benchmarks two-dimensional Ising model simulations using different languages and parallelization techniques. The code compares algorithmic and hardware optimizations while modeling spin evolution with the Metropolis Monte Carlo method.

## Python simulation
This section contains the NumPy-based reference implementations and notebooks for learning, visualizing, and benchmarking the 2D Ising model on the CPU.

### Serial version
The serial implementation performs a sequential Monte Carlo sweep with NumPy: it initializes the lattice, computes the change in energy for random spin flips, and applies the Metropolis acceptance criterion. It provides the simplest baseline for physical validation and performance comparison.

### Numba
This version accelerates the Python simulation with Numba just-in-time compilation, keeping the Python structure while compiling the hot lattice-update loops to native code. It serves as an optimized CPU baseline before comparing C++, OpenMP, and CUDA implementations.

## C++ simulation
This section provides native C++ implementations of the Ising model, including lattice and observable management, serial versions, and OpenMP parallelization. The code also includes profiling tools and scripts for collecting CPU performance data.

In order to use 'perf' we have to disable a kernel security parameter with the following command:

```bash
sudo sysctl -w kernel.perf_event_paranoid=1
```

Record the CPU performances during the simulation execution. This instruction generate a .data file where the results are stored.

```bash
perf record -g -o data/perf_naive.data ./build/ising2d_naive 2.269 512 1000
```

With this command we can easily save a detailed report in a .txt file:

```bash
perf report -i data/perf_naive.data --stdio > data/report_naive.txt
```

### Single thread version
This implementation runs one Monte Carlo spin sweep on a single CPU thread. It includes a naive loop that uses modulo operations and repeated exponential calculations, as well as an optimized version that replaces boundary modulo checks and caches possible Boltzmann factors in lookup tables.

### Parallelized version: OpenMP
This version distributes lattice sweeps across multiple CPU threads with OpenMP. It explores shared-memory parallelism and can improve throughput for large lattices, with synchronization and scheduling considerations used to preserve the correctness of the simulation.

## CUDA
This section contains GPU implementations written in CUDA C/C++, including lattice initialization, Metropolis updates, random-number states, and reduction kernels for observables. The code targets highly parallel lattice updates and provides timing and data-generation utilities for scaling experiments.

### "Chessboard" trick
This implementation separates the lattice into even and odd (checkerboard) sites. It launches alternating CUDA kernels for the two subsets so neighboring spins do not change during the same update, avoiding race conditions while allowing independent GPU threads to update the lattice in parallel.

### "Split lattice" trick
This implementation stores the even and odd spins in two compact, separate device arrays. Dedicated split, merge, and Monte Carlo kernels maximize coalesced memory access and process each half-lattice efficiently with CUDA threads, with block-level reductions used to accumulate flips and observable changes.