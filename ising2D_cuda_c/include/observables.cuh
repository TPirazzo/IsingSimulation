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

// Observables computing on CPU
EnergyResult compute_energy_cpu(IsingSystem &sys);
MagnetizationResult compute_magnetization_cpu(IsingSystem &sys);

// Wrap functions for observables measurements kernels
EnergyResult compute_energy_gpu(IsingSystem &sys);
MagnetizationResult compute_magnetization_gpu(IsingSystem &sys);

