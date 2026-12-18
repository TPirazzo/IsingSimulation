#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <fstream>
#include "observables.cuh"
#include "cuda_utils.cuh"
#include "lattice.cuh"
#include "io.h"

// Here we call the wrap functions -> no cuda syntax
int main(int argc, char* argv[]) {

    // Default parameters for the simulation
    srand(RANDOM_SEED);
    int L = 128;
    int L_max = 1024;
    float beta = 0.5;
    int mc_steps_num = 100;

    // We can lunch the simulation also with different parameters
    if (argc > 1) {
        beta = std::atof(argv[1]); // read the first argument as a float (use std::atoi for int)
    } else {
        std::cout << "Insert the value of beta (1/T): ";
        std::cin >> beta;
    }

    if (argc > 2) {
        L = std::atoi(argv[2]); // read the first argument as a float (use std::atoi for int)
    } else {
        std::cout << "Insert the lattice linear size L: ";
        std::cin >> L;
    }

    if (argc > 3) {
        mc_steps_num = std::atoi(argv[3]); // read the first argument as a float (use std::atoi for int)
    } else {
        std::cout << "Insert the number of steps to simulate: ";
        std::cin >> mc_steps_num;
    }

    std::cout << "Running with beta = " << beta 
              << ", L = " << L 
              << ", steps = " << mc_steps_num << std::endl;



    // System initialization
    IsingSystem sys;
    allocate_system(sys, L, beta, L_max);

    // Open the log file
    std::string log_path = "data/sim_" + std::to_string(mc_steps_num) + "_steps.log";
    std::ofstream log_file_stream = header_log(log_path, sys);

    // Initialize the lattice and perform the first step
    init_hot_gpu<false>(sys, RANDOM_SEED);
    // Debug 
    printf("Lattice initialization done\n");
    append_log(log_file_stream, "Lattice initialization done!\n");

    // Retrieve the starting state of the system
    sync_lattice_to_host(sys);
    std::string pgm_filename_start = "data/starting_lattice_" + std::to_string(L) + ".pgm";
    write_lattice_pgm(pgm_filename_start.c_str(), sys.h_lattice, sys.L, 10, 255);
    printf("PGM image for L=%d created in the data/ directory!\n", sys.L);
    // Debug 
    printf("Initialization of the lattice saved in the .pgm file.\n");
    append_log(log_file_stream, "Initialization of the lattice saved in the .pgm file.\n");

    // Evolve the simulation
    printf("Simulation is running...\n");
    append_log(log_file_stream, "Start the simulation.\n");

    for (int s=0; s<mc_steps_num; s++){
        mc_step_gpu<false,false>(sys, beta);
    }

    // Retrive the final state of the system
    sync_lattice_to_host(sys);
    std::string pgm_filename_end = "data/ending_lattice_" + std::to_string(L) + ".pgm";
    write_lattice_pgm(pgm_filename_end.c_str(), sys.h_lattice, sys.L, 10, 255);
    printf("PGM image for L=%d created in the data/ directory!\n", sys.L);
    // Debug 
    printf("Ending state of the lattice saved in the .pgm file.\n");
    append_log(log_file_stream, "Ending state of the lattice saved in the .pgm file.\n");
    
}