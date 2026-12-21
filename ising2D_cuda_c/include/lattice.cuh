/*
Declare the data structure to describe the system and the functions to be called
in the main section 
*/

#pragma once // avoid multiple includes 
#include "cuda_utils.cuh"
#include <curand_kernel.h>

// Forward declaration: main.cpp does not have to include curand_kernel.h
struct curandStatePhilox4_32_10;
typedef struct curandStatePhilox4_32_10 curandStatePhilox4_32_10_t;

// System attributes
struct IsingSystem{
    int L;              // Linear size of the lattice
    int N;      // Number of spins in the lattice
    float T;            // Temperature
    int *h_lattice;     // Pointer to lattice on the host
    int *d_lattice;     // Pointer to lattice on the device
    int *h_flip_count;  // Pointer to the variable to retrieve the correspondent variable from the device
    int *d_flip_count;  // Pointer to the variable to count the number of flips per step
    int *d_block_energies;      // Pointer to the array to compute the lattice energy
    float *d_total_energy;      // Pointer to the final energy result after final reduction
    float *h_total_energy;
    int* d_block_magnetizations;
    float* d_total_magnetization;
    float* h_total_magnetization;
    size_t lattice_mem_size;     // Lattice memory size 
    size_t states_mem_size;      // Random states memory size

    //int8_t* d_spins;    // Pointer to the spins on the GPU
    //curandState* d_rnd_state; // Pointer to the random states for random generator on GPU
    curandStatePhilox4_32_10_t *d_rnd_state; // Pointer to the random states for random generator on GPU
};

// System attributes structure designed to work with the implemented versions of the kernels
// to modify while the code is growing
struct IsingSystem_imp{
    int L;      // Linear size of the lattice
    int N;      // Number of spins in the lattice
    float T;    // Temperature

    int *h_lattice;     // Pointer to lattice on the host
    int *d_lattice;     // Pointer to lattice on the device

    int *d_even_lattice;    // Pointer to "even" lattice on the device
    int *d_odd_lattice;     // Pointer to "odd" lattice on the device

    int *d_block_flips; // Pointers to the block result for the observables
    int *d_block_dE;
    int *d_block_dM;

    int *h_hist_flips;  // Pointer to the array to retrieve the correspondent variable from the device
    int *d_hist_flips;  // Pointer to the variable to count the number of flips per step
    // ...
    size_t lattice_mem_size;     // Lattice memory size 
   
};

// Wrap functions for memory managment
void allocate_system(IsingSystem &sys, int L, float T, int L_max);
void free_system(IsingSystem &sys);

// Wrap functions for initializations (return the execution time in ms)
template <bool MeasureTime = false>
float init_hot_gpu(IsingSystem &sys, unsigned long long seed);
float init_hot_cpu(IsingSystem &sys);
float init_cold_cpu(IsingSystem &sys);

template <bool MeasureTime = false, bool InitLattice = false>
float mc_step_gpu(IsingSystem &sys, float beta, unsigned long long seed=RANDOM_SEED);

// Wrap function for data transmission Device -> Host
void sync_lattice_to_host(IsingSystem &sys);
