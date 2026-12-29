#pragma once

#include "Lattice.hpp"
#include <random>

namespace Simulators {

    // Baseline: serial update with std::exp and module operator (%)
    long long sweep_serial_naive(Lattice& lattice, std::mt19937& rng);

    // Single-thread optimized: Lookup Table + ternary operators for the borders
    long long sweep_serial_opt(Lattice& lattice, std::mt19937& rng);
}