#include <cstdio>
#include <cstdlib>
#include "cuda_utils.cuh"
#include "lattice.cuh"
#include "io.h"

int main() {

    srand(RANDOM_SEED);
    int L = 32;
    float beta = 0.0;

    // Here we call the wrap functions -> no cuda syntax
    IsingSystem sys;
    allocate_system(sys, L, beta);

    // Define a log file path and write the system description
    std::string log_path = "data/simulation.log";
    header_log(log_path, sys);

    // Hot initialization and single step simulation on GPU
    float time_gpu = mc_step_gpu(sys, beta, RANDOM_SEED);
    printf("Time for a hot initialization of the lattice on GPU: %f ms\n", time_gpu);
    append_log(log_path, "GPU execution time (ms): " + std::to_string(time_gpu));
    sync_lattice_to_host(sys);
    write_lattice_pgm("data/one_step_lattice.pgm", sys.h_lattice, sys.L, 10, 255);

    free_system(sys);
    printf("Immagini PGM generate con successo nella cartella data/!\n");
    return 0;
}