#include <cstdio>
#include <cstdlib>
#include <string>
#include <fstream>
#include <cmath>

#include "cuda_utils.cuh"
#include "split_lattices.cuh"
#include "io_imp.h"

// Here we call the wrap functions -> no cuda syntax
int main() {

    srand(RANDOM_SEED);
    float beta = 0.5;
    int L = 500;
    int mc_steps_num = 1000;

    /*
    We have a kind of redundancy in the possible values of Delta_E and so, the only
    values we need for the flip probability probability calculation in the case of
    positive Delta_E are e^(-beta * 4) and e^(-beta * 8)
    */
    float exp4 = std::exp(-4.0f * beta);
    float exp8 = std::exp(-8.0f * beta);

    // Initialize the system
    IsingSystem_imp sys;
    allocate_system_imp(sys, L, 1/beta, mc_steps_num, false);

    // Prepare the log file
    std::string log_path = "data/full_sim_" + std::to_string(L) + ".log";
    std::ofstream log_file_stream = header_log_imp(log_path, sys); 

    // Initialize the lattice 
    printf("Lattice initialization ... ");
    init_hot_gpu_imp<false>(sys, RANDOM_SEED);
    sync_lattice_to_host_imp(sys);
    // Debug 
    printf("done!\n");

    // Compute the starting value of E and M
    // ...

    // Save the image of the starting state of the lattice
    printf("Saving the snapshot of the starting state of the lattice ... ");
    std::string pgm_filename_start = "data/starting_lattice_" + std::to_string(L) + ".pgm";
    write_lattice_pgm_imp(pgm_filename_start.c_str(), sys.h_lattice, sys.L, 10, 255);
    printf("done!\n");
    printf("PGM image for L=%d created in the data/ directory!\n", sys.L);

    for (int s=0; s < mc_steps_num; s++){
        if(s==0){
            // Split the lattice at the first iteration
            mc_step_gpu_imp<true,false>(sys, exp4, exp8, s, RANDOM_SEED);
        }

        // In the intermidiate steps do the simple step without split ot merge 
        mc_step_gpu_imp<false,false>(sys, exp4, exp8, s, RANDOM_SEED);


        if(s == mc_steps_num -1){
            // Merge the two lattices and retrieve the result at the last step 
            mc_step_gpu_imp<false,true>(sys, exp4, exp8, s, RANDOM_SEED);
            sync_lattice_to_host_imp(sys);
        }   
    }

    // Debug 
    printf("Simulation completed!\n");

    // Save the ending state of the lattice
    printf("Saving the snapshot of the ending state of the lattice ... ");
    std::string pgm_filename_end = "data/ending_lattice_" + std::to_string(L) + ".pgm";
    write_lattice_pgm_imp(pgm_filename_end.c_str(), sys.h_lattice, sys.L, 10, 255);
    printf("done!\n");
    printf("PGM image for L=%d created in the data/ directory!\n", sys.L);
    // Debug 
    printf("Ending state of the lattice saved in the .pgm file %s.\n", pgm_filename_end.c_str());

    // Save the data in the csv file
    printf("Saving the data in a csv file ... ");
    std::string data_filename = "data/data_history_" + std::to_string(L) + ".csv";
    history_results_csv(data_filename, sys.h_hist_flips, sys.h_hist_dE, sys.h_hist_dM, mc_steps_num);
    printf("done!\n");
    printf("Data saved int the file %s!\n", data_filename.c_str());

    // Garbage collecting
    free_system(sys);

}