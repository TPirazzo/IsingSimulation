#include "Lattice.hpp"
#include <cmath>

/*
How the constructor work?
- Initialize all the system's parameters.
- spins(size * size, 1): call the std::vector constructor and initiaize all the spins to +1.
- If random_init == true => hot initialization.
- Compute the E and M at the starting point.
*/
Lattice::Lattice(int size, double temperature, bool random_init, unsigned int seed)
    : L(size), T(temperature), spins(size * size, 1), total_energy(0), total_magnetization(0) {
    
    if (random_init) {
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> dist(0, 1);
        for (int i = 0; i < L * L; ++i) {
            spins[i] = dist(rng) ? 1 : -1;
        }
    }
    // Compute the starting values of E and M 
    computeObs(); 
}

// Compute E and M of the lattice state
void Lattice::computeObs() {
    
    // Start from zero
    total_energy = 0;
    total_magnetization = 0;

    // For loop over all the sites
    for (int i = 0; i < L; ++i) {
        for (int j = 0; j < L; ++j) {

            // M
            int8_t s = spins[get_idx(i, j)];
            total_magnetization += s;

            // E: sum the right and the downward neghbours to avoid double counts with PBC
            int right = (j + 1 == L) ? 0 : j + 1;
            int down  = (i + 1 == L) ? 0 : i + 1;
            total_energy -= s * (spins[get_idx(i, right)] + spins[get_idx(down, j)]);
        }
    }
}

// Retrive the index of the site in the 1D vector allocation
int Lattice::get_idx(int row_idx, int col_idx) const {
    return row_idx * L + col_idx;
}

// Implementation of the methods to retriev useful information from an object of the Lattice class
int Lattice::get_latticeSize() const { return L; }
double Lattice::get_temperature() const { return T; }

double Lattice::get_energyPerSpin() const {
    return static_cast<double>(total_energy) / (L * L);
}

double Lattice::get_magnetizationPerSpin() const {
    return std::abs(static_cast<double>(total_magnetization)) / (L * L);
}

int8_t Lattice::getSpin(int i, int j) const {
    return spins[get_idx(i, j)];
}

void Lattice::setSpin(int i, int j, int8_t val) {
    spins[get_idx(i, j)] = val;
}

void Lattice::addObservablesDelta(long long dE, long long dM) {
    total_energy += dE;
    total_magnetization += dM;
}