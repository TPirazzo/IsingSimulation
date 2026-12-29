#include "Simulators.hpp"
#include <cmath>

namespace Simulators {

// Naive simulation
long long sweep_serial_naive(Lattice& lat, std::mt19937& rng) {

    // Retrieve the lattice parameters
    int L = lat.get_latticeSize();
    double T = lat.get_temperature();
    // Uniform random distribution
    std::uniform_real_distribution<double> uniform_dist(0.0, 1.0);

    // Variables for the increments
    long long delta_E = 0;
    long long delta_M = 0;
    long long flips = 0;

    // For loop over L*L sites
    for (int i = 0; i < L; ++i) {
        for (int j = 0; j < L; ++j) {

            // Neighbours indexing with PBC using %
            int up    = (i - 1 + L) % L;
            int down  = (i + 1) % L;
            int left  = (j - 1 + L) % L;
            int right = (j + 1) % L;

            int sum_neighbors = lat.getSpin(up, j) +
                                lat.getSpin(down, j) +
                                lat.getSpin(i, left) +
                                lat.getSpin(i, right);

            int8_t s = lat.getSpin(i, j);
            int dE = 2 * s * sum_neighbors;

            // Compute the std::exp() at each step (k_b = 1)
            if (dE <= 0 || uniform_dist(rng) < std::exp(-dE / T)) {
                lat.setSpin(i, j, -s);
                flips++;
                delta_E += dE;
                delta_M += -2 * s;
            }
        }
    }

    // Incremental update of the observables at the end of the sweep
    lat.addObservablesDelta(delta_E, delta_M);

    // Return the number of flips in the sweep
    return flips;
}

long long sweep_serial_opt(Lattice& lat, std::mt19937& rng) {
    
    // Retrieve the lattice parameters
    int L = lat.get_latticeSize();
    double T = lat.get_temperature();
    std::uniform_real_distribution<double> uniform_dist(0.0, 1.0);

    // Lookup Table
    // dE > 0 could be only 4 or 8
    double exp_table[9] = {0.0};
    exp_table[4] = std::exp(-4.0 / T);
    exp_table[8] = std::exp(-8.0 / T);

    // Initialize the increments
    long long delta_E = 0;
    long long delta_M = 0;
    long long flips = 0;

    // Compute the neighbours without the module operator
    for (int i = 0; i < L; ++i) {

        // row indexes
        int up   = (i == 0)     ? L - 1 : i - 1;
        int down = (i == L - 1) ? 0     : i + 1;

        for (int j = 0; j < L; ++j) {

            //columns indexes
            int left  = (j == 0)     ? L - 1 : j - 1;
            int right = (j == L - 1) ? 0     : j + 1;

            int sum_neighbors = lat.getSpin(up, j) +
                                lat.getSpin(down, j) +
                                lat.getSpin(i, left) +
                                lat.getSpin(i, right);

            int8_t s = lat.getSpin(i, j);
            int dE = 2 * s * sum_neighbors;

            if (dE <= 0 || uniform_dist(rng) < exp_table[dE]) {
                lat.setSpin(i, j, -s);
                flips++;
                delta_E += dE;
                delta_M += -2 * s;
                }
            }
        }

        // Add the increments
        lat.addObservablesDelta(delta_E, delta_M);

        // Rerutn the number of flips
        return flips;
    }

}


