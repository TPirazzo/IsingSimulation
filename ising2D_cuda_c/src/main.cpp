#include <cstdio>
#include <cstdlib>
#include <fstream>
#include "cuda_utils.cuh"
#include "lattice.cuh"
#include "io.h"

int main() {

    srand(RANDOM_SEED);
    int L = 32;
    float beta = 0.5;

    // Here we call the wrap functions -> no cuda syntax
    IsingSystem sys;
    allocate_system(sys, L, beta, L);

    // Define a log file path and write the system description
    std::string log_path = "data/simulation.log";
    std::ofstream log_stream = header_log(log_path, sys);

    // Hot initialization on GPU
    float time_gpu = init_hot_gpu<true>(sys, RANDOM_SEED);
    printf("Time for a hot initialization of the lattice on GPU: %f ms\n", time_gpu);
    append_log(log_stream, "GPU execution time (ms): " + std::to_string(time_gpu));
    sync_lattice_to_host(sys);
    write_lattice_pgm("data/hot_lattice_gpu.pgm", sys.h_lattice, sys.L, 10, 255);

    // Hot initialization on CPU
    float time_hot_cpu = init_hot_cpu(sys);
    printf("Time for a hot initialization of the lattice on CPU: %f ms\n", time_hot_cpu);
    append_log(log_stream, "CPU execution time for hot initialization (ms): " + std::to_string(time_hot_cpu));
    write_lattice_pgm("data/hot_lattice.pgm", sys.h_lattice, sys.L, 10, 255);

    // Cold initialization on CPU
    float time_cold_cpu = init_cold_cpu(sys);
    printf("Time for a cold initialization of the lattice on CPU: %f ms\n", time_cold_cpu);
    append_log(log_stream, "CPU execution time for cold initialization (ms): " + std::to_string(time_cold_cpu));
    write_lattice_pgm("data/cold_lattice.pgm", sys.h_lattice, sys.L, 10, 255);

    free_system(sys);
    printf("Immagini PGM generate con successo nella cartella data/!\n");

    // Close the .log file
    if (log_stream.is_open()) {
        printf("Close the .log file.\n");
            log_stream.close(); 
        }else{
            printf("The log file has been already closed! Check if the simulation is running in the right way!");
        }
        
    return 0;
}