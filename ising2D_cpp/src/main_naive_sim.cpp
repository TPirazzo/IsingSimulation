#include "Lattice.hpp"
#include "Simulators.hpp"
#include "SimulationHistory.hpp"

#include <iostream>
#include <string>
#include <random>
#include <chrono>

int main(int argc, char* argv[]){

    double temp;
    int L;
    int mc_steps_num;
    
    // We can lunch the simulation also with different parameters
    if (argc > 1) {
        temp = std::stod(argv[1]); // read the first argument as a float (use std::atoi for int)
    } else {
        std::cout << "Insert the temperature value T: ";
        std::cin >> temp;
    }

    if (argc > 2) {
        L = std::stoi(argv[2]); // read the first argument as a float (use std::atoi for int)
    } else {
        std::cout << "Insert the lattice linear size L: ";
        std::cin >> L;
    }

    if (argc > 3) {
        mc_steps_num = std::stoi(argv[3]); // read the first argument as a float (use std::atoi for int)
    } else {
        std::cout << "Insert the number of steps to simulate: ";
        std::cin >> mc_steps_num;
    }

    std::cout << "Running with temperature = " << temp 
              << ", L = " << L 
              << ", steps = " << mc_steps_num << std::endl;
    
    // Initialize the system 
    unsigned int seed = 42;
    Lattice lat(L, temp, true, seed);
    std::mt19937 rng(seed);
    SimulationHistory history(mc_steps_num);

    // Simulation + time measurement
    auto start = std::chrono::high_resolution_clock::now();

    for (int s = 0; s < mc_steps_num; ++s) {
        long long flips = Simulators::sweep_serial_naive(lat, rng);
        history.record(s, lat, flips);
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> elapsed_ms = end - start;

    std::cout << "Simulation completed in " << elapsed_ms.count() << " ms" << std::endl;

    // Save the data in a CSV file
    history.saveToCSV("data/ising_naive.csv");
    std::cout << "Results saved to data/ising_curve.csv" << std::endl;

    return 0;

}