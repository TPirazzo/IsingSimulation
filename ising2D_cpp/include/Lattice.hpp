#pragma once

#include <vector>
#include <cstdint>
#include <random>

class Lattice{

    private: 

        // Structure of the system 
        int L;
        double T;
        std::vector<int8_t> spins;

        // Observables of the state
        long long total_energy;
        long long total_magnetization;

        // Method to compute the observables of the state
        void computeObs();
    
    public:
        // Constructor
        Lattice(int size, double temperature, bool random_init=true, unsigned int seed=1234);
        // Destructor
        ~Lattice() = default;

        // Retrive the lattice characteristics in read-only mode (const)
        int get_idx(int row_idx, int col_idx) const; 
        int get_latticeSize() const;
        double get_temperature() const;
        double get_energyPerSpin() const;
        double get_magnetizationPerSpin() const;

        // Controlled acces to the spins
        int8_t getSpin(int i, int j) const;
        void setSpin(int i, int j, int8_t val);

        // Update the observables in an incremental way at hte end of each sweep
        void addObservablesDelta(long long dE, long long dM);
};
