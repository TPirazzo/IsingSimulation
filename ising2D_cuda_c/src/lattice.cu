#include "lattice.cuh"
#include "cuda_utils.cuh"
#include <curand_kernel.h>
#include <cstdlib>
#include <chrono>

// ==============================
//      Kernels definition
// ==============================
__global__ void lattice_initialization_kernel(int *d_lattice, curandState *d_states, int lattice_linear_size, unsigned long long seed) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < lattice_linear_size && col < lattice_linear_size) {
        int idx = row * lattice_linear_size + col;

        curandState local_state;
        curand_init(seed, idx, 0, &local_state);

        float r = curand_uniform(&local_state);
        d_lattice[idx] = (r < 0.5f) ? -1 : 1;

        d_states[idx] = local_state;
    }
}

// ==============================
//      Host wrappers
// ==============================

// Wrap function to allocate and manage the memory
void allocate_system(IsingSystem &sys, int L) {
    sys.L = L;
    size_t lattice_mem_size = L * L * sizeof(int);
    size_t states_mem_size = L * L * sizeof(curandState);

    sys.h_lattice = (int *)malloc(lattice_mem_size);
    if (sys.h_lattice == NULL) {
        fprintf(stderr, "Host malloc failed\n");
        exit(EXIT_FAILURE);
    }

    cudaCheckError(cudaMalloc((void **)&sys.d_lattice, lattice_mem_size));
    cudaCheckError(cudaMalloc((void **)&sys.d_rnd_state, states_mem_size));
}

// Wrap function to free the memory
void free_system(IsingSystem &sys) {
    free(sys.h_lattice);
    cudaCheckError(cudaFree(sys.d_lattice));
    cudaCheckError(cudaFree(sys.d_rnd_state));
}

// Wrap function to do the initialization on the gpu and measure execution time
float init_hot_gpu(IsingSystem &sys, unsigned long long seed) {
    dim3 blockDim(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);
    dim3 gridDim((sys.L + blockDim.x - 1) / blockDim.x,
                 (sys.L + blockDim.y - 1) / blockDim.y);

    cudaEvent_t start, stop;
    cudaCheckError(cudaEventCreate(&start));
    cudaCheckError(cudaEventCreate(&stop));

    cudaCheckError(cudaEventRecord(start));
    lattice_initialization_kernel<<<gridDim, blockDim>>>(sys.d_lattice, sys.d_rnd_state, sys.L, seed);
    cudaCheckError(cudaGetLastError());
    cudaCheckError(cudaEventRecord(stop));
    cudaCheckError(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    cudaCheckError(cudaEventElapsedTime(&elapsed_ms, start, stop));

    cudaCheckError(cudaEventDestroy(start));
    cudaCheckError(cudaEventDestroy(stop));
    return elapsed_ms;
}

float init_hot_cpu(IsingSystem &sys) {
    auto start = std::chrono::high_resolution_clock::now();

    int N = sys.L * sys.L;
    for (int i = 0; i < N; i++) {
        sys.h_lattice[i] = (rand() % 2) * 2 - 1;
    }

    auto stop = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<float, std::milli>(stop - start).count();
}

float init_cold_cpu(IsingSystem &sys) {
    auto start = std::chrono::high_resolution_clock::now();

    int N = sys.L * sys.L;
    for (int i = 0; i < N; i++) {
        sys.h_lattice[i] = 1;
    }

    auto stop = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<float, std::milli>(stop - start).count();
}

void sync_lattice_to_host(IsingSystem &sys) {
    size_t lattice_mem_size = sys.L * sys.L * sizeof(int);
    cudaCheckError(cudaMemcpy(sys.h_lattice, sys.d_lattice, lattice_mem_size, cudaMemcpyDeviceToHost));
}