#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define THREADS_PER_BLOCK_X 16
#define THREADS_PER_BLOCK_Y 16
#define RANDOM_SEED 40

// Macro to control CUDA errors
#define cudaCheckError(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true) {
    if (code != cudaSuccess) {
        fprintf(stderr, "CUDA Error: %s %s %d\n", cudaGetErrorString(code), file, line);
        if (abort) exit(code);
    }
}

// Function to compute the best number of threads to lunch the reduction kernel
inline int get_optimal_threads(int num_blocks) {
    int threads = 32; // Minimum = 1 warp (32 thread)
    
    // Smaller power of two bigger than the number of blocks
    while (threads < num_blocks && threads < 1024) {
        threads <<= 1; // Moltiplica per 2
    }
    
    return threads;
}

// Function to check if all the elements of two arrays are equal
inline bool consistency_check_arrays(const int* a, const int* b, int n) {
    for (int i = 0; i < n; i++) {
        if (a[i] != b[i]) {
            return false; 
        }
    }
    return true; 
}

