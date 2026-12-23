# pragma once
#include <string>
#include "split_lattices.cuh"

// Function to build the images representing the lattice
void write_lattice_pgm_imp(const char *filename, const int8_t *lattice, int lattice_linear_size, int scaling_factor, int max_val);

std::ofstream header_log_imp(const std::string& log_filename, const IsingSystem_imp& system);
void append_log_imp(std::ofstream& log_stream,  const std::string& message);
void history_results_csv(const std::string& data_filename, const int *flips, const int *D_E, const int *D_M, int history_length);
