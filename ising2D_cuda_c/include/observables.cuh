#pragma once
#include "lattice.cuh"


struct EnergyResult {
    float total_energy;
    float execution_time;
    float red_time;
};

struct MagnetizationResult {
    float total_magnetization;
    float execution_time;
    float red_time;
};

// Wrap functions for observables measurements kernels
EnergyResult compute_energy_gpu(IsingSystem &sys);
MagnetizationResult compute_magnetization_gpu(IsingSystem &sys);

