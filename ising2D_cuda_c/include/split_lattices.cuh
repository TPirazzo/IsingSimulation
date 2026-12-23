#pragma once // avoid multiple includes 
#include "cuda_utils.cuh"

// System attributes structure designed to work with the implemented versions of the kernels
// to modify while the code is growing
struct IsingSystem_imp{
    int L;      // Linear size of the lattice
    int N;      // Number of spins in the lattice
    float T;    // Temperature
    bool hot;   // If true we start from an "hot" state, otherwise we start from a "cold" state

    int8_t *h_lattice;     // Pointer to lattice on the host
    int8_t *d_lattice;     // Pointer to lattice on the device

    int8_t *d_even_lattice;    // Pointer to "even" lattice on the device
    int8_t *d_odd_lattice;     // Pointer to "odd" lattice on the device

    int *d_block_flips; // Pointers to the block result for the observables
    int *d_block_dE;
    int *d_block_dM;

    // History arrays for observables 
    int *h_hist_flips;
    int *d_hist_flips;
    int *h_hist_dE;
    int *d_hist_dE;
    int *h_hist_dM;  
    int *d_hist_dM;

    size_t lattice_mem_size;        // Lattice memory size
    size_t half_lattice_mem_size;   // Half lattice memory size for the "even"/"odd" division 
    size_t history_arrays_size;
   
};

// Wrapper functions
void allocate_system_imp(IsingSystem_imp &sys, int L, float T, int steps, bool hot_init);
void sync_lattice_to_host_imp(IsingSystem_imp &sys);
void free_system(IsingSystem_imp &sys);

template <bool SplitLattice = false, bool MergeLattices = false>
void mc_step_gpu_imp(IsingSystem_imp &sys, float exp4, float exp8, int step, unsigned long long seed=RANDOM_SEED);

template <bool MeasureTime = false>
float init_hot_gpu_imp(IsingSystem_imp &sys, unsigned long long seed=RANDOM_SEED);
