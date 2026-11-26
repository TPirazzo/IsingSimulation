#include "io.h"
#include "lattice.cuh"
#include <cstdio>
#include <fstream>
#include <iostream>

//Function to write a PGM file of the lattice
void write_lattice_pgm(const char *filename, const int *lattice, int lattice_linear_size, int scaling_factor, int max_val) {
    FILE *file = fopen(filename, "w");
    if (file == NULL) {
        printf("Error: Could not open file for writing.\n");
        return;
    }

    // Scale up the lattice for a readable representation
    int L = lattice_linear_size * scaling_factor;

    // Write the PGM header
    fprintf(file, "P2\n");
    fprintf(file, "%d %d\n", L, L);
    fprintf(file, "%d\n", max_val);

    // Write the pixel values considering the zoom
    // r is the row index
    for (int r = 0; r < lattice_linear_size; r++) {

        // Repeat the full row 'scaling_factor' times 
        for (int kr = 0; kr < scaling_factor; kr++) {
            
            // Select the right value to write 
            for (int col = 0; col < lattice_linear_size; col++) {
                
                // here spin_val is +1 or -1 ...
                int spin_val = lattice[r * lattice_linear_size + col];

                // ... rescale to 0 or 255 (bw scale)
                if (spin_val==1) {
                    spin_val = spin_val * max_val;
                }else{
                    spin_val = 0;
                }

                // repeat without changing the value 'scaling_factor' times (horizontal zoom)
                for (int kc = 0; kc < scaling_factor; kc++) {
                    fprintf(file, "%d ", spin_val);
                }
            }
            // New line and repeat all equal!
            fprintf(file, "\n");  
        }
    }

    fclose(file);  // Close the file
}

void header_log(const std::string& log_filename, const IsingSystem& system){

    // std::ios::trunc -> clear the file before writing in the header
    std::ofstream log_file(log_filename, std::ios::trunc);
    if (!log_file.is_open()) {
        std::cerr << "Error in the opening of the log file: " << log_filename << "\n";
        return;
    }
    log_file << "===========================" << "\n";
    log_file << "         LOG FILE          " << "\n";
    log_file << "===========================" << "\n" << "\n";
    log_file << "SYSTEM PARAMETERS" << "\n" << "\n";
    log_file << "Linear size of the simulated system: " << system.L << "\n";
    
}

// append the message at the end of the logfile
void append_log(const std::string& log_filename, const std::string& message) {
    
    // std::ios::app -> add the message at the end of the file
    std::ofstream log_file(log_filename, std::ios::app);
    if (!log_file.is_open()) {
        std::cerr << "Error in the opening of the log file: " << log_filename << "\n";
        return;
    }
    log_file << message << "\n";
}