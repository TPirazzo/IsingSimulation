#pragma once

#include "Lattice.hpp"
#include <vector>
#include <string>
#include <fstream>

// Class to store the results and save the data in a CSV file
class SimulationHistory {

private:
    std::vector<int> sweeps;
    std::vector<double> energies;
    std::vector<double> magnetizations;
    std::vector<double> flips_history;

public:

    // Constructor
    SimulationHistory(int total_sweeps);
    // Destructor
    ~SimulationHistory() = default;

    // Save the corrent values at the index 'sweep'
    void record(int sweep, const Lattice& lat, long long flips); 

    // Write all the historical data in a CSV file (ready for Python/Matplotlib)
    void saveToCSV(const std::string& filename) const;

};