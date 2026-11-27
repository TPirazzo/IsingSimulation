/*
Declare the data structure to describe the system and the functions to be called
in the main section 
*/

#pragma once // avoid multiple includes 

// Dichiarazione forward: main.cpp non deve includere curand_kernel.h
struct curandStateXORWOW;
typedef struct curandStateXORWOW curandState;

// System attributes
struct IsingSystem {
    int L;              // Linear size of the lattice
    int N;      // Number of spins in the lattice
    float T;            // Temperature
    int *h_lattice;     // Pointer to lattice on the host
    int *d_lattice;     // Pointer to lattice on the device
    size_t lattice_mem_size;     // Lattice memory size 
    size_t states_mem_size;      // Random states memory size

    //int8_t* d_spins;    // Pointer to the spins on the GPU
    curandState* d_rnd_state; // Pointer to the random states for random generator on GPU
};

// Wrap functions for memory managment
void allocate_system(IsingSystem &sys, int L, float T);
void free_system(IsingSystem &sys);

// Wrap functions for initializations (return the execution time in ms)
float init_hot_gpu(IsingSystem &sys, unsigned long long seed);
float init_hot_cpu(IsingSystem &sys);
float init_cold_cpu(IsingSystem &sys);

// Wrap function for data transmission Device -> Host
void sync_lattice_to_host(IsingSystem &sys);
