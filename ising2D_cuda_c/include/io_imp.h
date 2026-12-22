# pragma once
#include <string>
#include "split_lattices.cuh"

// Function to build the images representing the lattice
void write_lattice_pgm_imp(const char *filename, const int8_t *lattice, int lattice_linear_size, int scaling_factor, int max_val);