#include <cstdio>
#include <cstdlib>
#include "cuda_utils.cuh"
#include "lattice.cuh"
#include "io.h"

int main() {
    srand(RANDOM_SEED);
    int L = 32;

    IsingSystem sys;
    allocate_system(sys, L);

    // 1. Hot initialization su GPU
    float time_gpu = init_hot_gpu(sys, RANDOM_SEED);
    printf("Time for a hot initialization of the lattice on GPU: %f ms\n", time_gpu);
    sync_lattice_to_host(sys);
    write_lattice_pgm("data/hot_lattice_gpu.pgm", sys.h_lattice, L, 10, 255);

    // 2. Hot initialization su CPU
    float time_hot_cpu = init_hot_cpu(sys);
    printf("Time for a hot initialization of the lattice on CPU: %f ms\n", time_hot_cpu);
    write_lattice_pgm("data/hot_lattice.pgm", sys.h_lattice, L, 10, 255);

    // 3. Cold initialization su CPU
    float time_cold_cpu = init_cold_cpu(sys);
    printf("Time for a cold initialization of the lattice on CPU: %f ms\n", time_cold_cpu);
    write_lattice_pgm("data/cold_lattice.pgm", sys.h_lattice, L, 10, 255);

    free_system(sys);
    printf("Immagini PGM generate con successo nella cartella data/!\n");
    return 0;
}