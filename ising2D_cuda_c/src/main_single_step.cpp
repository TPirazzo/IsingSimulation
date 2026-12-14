#include <cstdio>
#include <cstdlib>
#include "observables.cuh"
#include "cuda_utils.cuh"
#include "lattice.cuh"
#include "io.h"

int main() {

    srand(RANDOM_SEED);
    int L = 128;
    int L_max = 1024;
    float beta = 0.5;

    // Here we call the wrap functions -> no cuda syntax
    IsingSystem sys;
    allocate_system(sys, L, beta, L_max);

    // Define a log file path and write the system description
    std::string log_path = "data/simulation.log";
    header_log(log_path, sys);

    // Hot initialization and single step simulation on GPU 
    float time_gpu = mc_step_gpu(sys, beta, RANDOM_SEED);
    printf("Time for a hot initialization of the lattice on GPU: %f ms\n", time_gpu);
    append_log(log_path, "GPU lattice initialization (ms): " + std::to_string(time_gpu));
    sync_lattice_to_host(sys); // -> From this point d_lattice == h_lattice
    write_lattice_pgm("data/one_step_lattice.pgm", sys.h_lattice, sys.L, 10, 255);
    printf("PGM images created in the data/ directory!\n");

    // Compute E and M with the GPU
    append_log(log_path, "OBSERVABLES\n");

    EnergyResult energy_res = compute_energy_gpu(sys);
    printf("Time for E computation of the lattice on GPU: %f ms\n", energy_res.execution_time);
    append_log(log_path, "Time for E computation of the lattice on GPU (ms): " + std::to_string(energy_res.execution_time));
    printf("Time for E reduction on GPU: %f ms\n", energy_res.red_time);
    append_log(log_path, "Time for E reduction on GPU: " + std::to_string(energy_res.red_time));

    MagnetizationResult magnetization_res = compute_magnetization_gpu(sys);
    printf("Time for the total M computation of the lattice on GPU: %f ms\n", magnetization_res.execution_time);
    append_log(log_path, "Time for the total M computation of the lattice on GPU: " + std::to_string(magnetization_res.execution_time));
    printf("Time for the total M reduction on GPU: %f ms\n", magnetization_res.red_time);
    append_log(log_path, "Time for the total M reduction on GPU: " + std::to_string(magnetization_res.red_time));

    // Check the results
    printf("E: %f \n", energy_res.total_energy);
    printf("M: %f \n", magnetization_res.total_magnetization);

    // Compute E and M with the CPU
    EnergyResult energy_res_cpu = compute_energy_cpu(sys);
    printf("Time for E computation of the lattice on PU: %f ms\n", energy_res_cpu.execution_time);
    append_log(log_path, "Time for E computation of the lattice on CPU (ms): " + std::to_string(energy_res_cpu.execution_time));

    MagnetizationResult magnetization_res_cpu = compute_magnetization_cpu(sys);
    printf("Time for the total M computation of the lattice on CPU: %f ms\n", magnetization_res_cpu.execution_time);
    append_log(log_path, "Time for the total M computation of the lattice on CPU: " + std::to_string(magnetization_res_cpu.execution_time));

    // Consistency check
    if (energy_res.total_energy == energy_res_cpu.total_energy){
        printf("Consistency check on E: OK \n");
    }else{
        printf("Consistency check on E: FAILED \n");
        printf("E gpu: %f \n", energy_res.total_energy);
        printf("E cpu: %f \n", energy_res_cpu.total_energy);
    }

    if (magnetization_res.total_magnetization == magnetization_res_cpu.total_magnetization){
        printf("Consistency check on M: OK \n");
    }else{
        printf("Consistency check on M: FAILED \n");
        printf("M gpu: %f \n", magnetization_res.total_magnetization);
        printf("M cpu: %f \n", magnetization_res_cpu.total_magnetization);
    }

    // Garbage collecting
    free_system(sys);
    return 0;
}