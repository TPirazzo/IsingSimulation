# pragma once
#include <string>
#include "lattice.cuh"

// Function to build the images representing the lattice
void write_lattice_pgm(const char *filename, const int *lattice, int lattice_linear_size, int scaling_factor, int max_val);

// Function to save measurements/messagges
void append_log(const std::string& log_filename, const std::string& message);
void header_log(const std::string& log_filename, const IsingSystem& system);
std::ofstream init_results_csv(std::string& data_filename);
void save_result_csv(std::ofstream& data_filename, float t_mc, EnergyResult E_gpu, MagnetizationResult M_gpu, EnergyResult E_cpu, MagnetizationResult M_cpu);
