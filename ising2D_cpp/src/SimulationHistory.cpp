#include "SimulationHistory.hpp"
#include "Lattice.hpp"

// The constructor allocate the memory for the history arrays
SimulationHistory::SimulationHistory(int total_sweeps)
    : sweeps(total_sweeps), energies(total_sweeps), magnetizations(total_sweeps), flips_history(total_sweeps) {}

// Method to save the data of the sweep
void SimulationHistory::record(int sweep, const Lattice& lat, long long flips) {
        sweeps[sweep] = sweep;
        energies[sweep] = lat.get_energyPerSpin();
        magnetizations[sweep] = lat.get_magnetizationPerSpin();
        flips_history[sweep] = flips;
    }

// Method to save the history in a CSV file
void SimulationHistory::saveToCSV(const std::string& filename) const {
        std::ofstream file(filename);
        file << "sweep,energy,magnetization,flips\n";
        for (size_t i = 0; i < sweeps.size(); ++i) {
            file << sweeps[i] << "," 
                 << energies[i] << "," 
                 << magnetizations[i] << "," 
                 << flips_history[i] << "\n";
        }
    }
