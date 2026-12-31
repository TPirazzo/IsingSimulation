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
    int n_it;
    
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

    if (argc > 4) {
        n_it = std::stoi(argv[4]); // read the first argument as a float (use std::atoi for int)
    } else {
        std::cout << "Insert the number of iterations: ";
        std::cin >> n_it;
    }

    std::cout << "Running with temperature = " << temp 
              << ", L = " << L 
              << ", steps = " << mc_steps_num 
              << ", iterations = " << n_it << std::endl;
    
    // Seed for reproducibility 
    unsigned int seed = 42;

    /* 
    Iterate the simulation for n_it times to get the execution time statistics
    without changing the random seed. 
    Simply repeat the same simulation multiple times to get a better estimate of the execution time.
    */
    /*
    std::cout << "Starting the simulation to estimate the execution time (fixed random seed)..." << std::endl;
    for (int it = 0; it < n_it; ++it) {
        
        // Initialize the system for each iteration
        std::cout << "Iteration " << (it + 1) << "/" << n_it << std::endl;
        Lattice lat(L, temp, true, seed);
        std::mt19937 rng(seed);
        SimulationHistory history(mc_steps_num);

        // Simulation + time measurement
        auto start = std::chrono::high_resolution_clock::now();

        for (int s = 0; s < mc_steps_num; ++s) {
            long long flips = Simulators::sweep_serial_naive(lat, rng);
            history.record(s, lat, flips);
        }
        
        // Print out information about the simulation
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> elapsed_ms = end - start;
        std::cout << "Simulation completed in " << elapsed_ms.count() << " ms" << std::endl;

        // Save the benchmark data in a CSV file
        std::string bench_file = "data/benchmarks/naive_benchmarks.csv";
        bool file_exists = std::ifstream(bench_file).good();

        // Open the file in append mode (adds to the end without overwriting)
        std::ofstream out(bench_file, std::ios::app);

        // Write the header only the first time the file is created
        if (!file_exists) {
            out << "method,T,L,steps,seed,elapsed_ms\n";
        }
        out << "naive," << temp << "," << L << "," << mc_steps_num << "," << seed << "," << elapsed_ms.count() << "\n";
        out.close();

    }

    std::cout << "Benchmark data saved to data/benchmarks/naive_benchmarks.csv" << std::endl << std::endl;
    */

    /*
    Do the same simulation multiple times with different random seeds to get data 
    for the computation of critical exponents and other statistical properties of the system.
    This is a separate loop to ensure that we are not using the same random seed 
    for each iteration, which would lead to correlated results and not provide a good statistical sample.
    */
    /*
    std::cout << "Starting the simulation to accumulate data for statistical analysis (change random seed)..." << std::endl;
    for (int it = 0; it < n_it; ++it) {
        
        // Increment the seed for each iteration to ensure different random sequences
        seed++; 
        Lattice lat(L, temp, true, seed);
        std::mt19937 rng(seed);
        SimulationHistory history(mc_steps_num);

        // Initialize the system for each iteration
        std::cout << "Sample " << (it + 1) << "/" << n_it << " seed: " << seed << std::endl;

        // Simulation 
        for (int s = 0; s < mc_steps_num; ++s) {
            long long flips = Simulators::sweep_serial_naive(lat, rng);
            history.record(s, lat, flips);
        }

        // Save the simulation history data in a CSV file
        std::string data_file_name = "naive_" + std::to_string(temp) + "_" +
                                    std::to_string(L) + "_" +
                                    std::to_string(mc_steps_num) + "_" +
                                    std::to_string(it) + ".csv";
        history.saveToCSV("data/" + data_file_name);
        std::cout << "Results saved to data/" << data_file_name << std::endl;

    }

    std::cout << "All simulations completed." << std::endl;
    */

    /*
    Change T keeping L fixed to get data for the computation of critical exponents and other statistical properties of the system.
    This is a separate loop to ensure that we are not using the same random seed 
    for each temperature, which would lead to correlated results and not provide a good statistical sample.
    */
    std::cout << "Starting the simulation to accumulate data for critical exponents estimation ..." << std::endl;
    double T_0 = 1.5; // Starting temperature
    double T_max = 3.5; // Ending temperature
    double delta_T = 0.1; // Temperature increment
    for (double t = T_0; t <= T_max; t += delta_T) {
        
        // Increment the seed for each iteration to ensure different random sequences
        seed++; 
        Lattice lat(L, t, true, seed);
        std::mt19937 rng(seed);
        SimulationHistory history(mc_steps_num);

        // Initialize the system for each iteration
        std::cout << "Sample @T = " << t << " seed: " << seed << std::endl;

        // Simulation 
        for (int s = 0; s < mc_steps_num; ++s) {
            long long flips = Simulators::sweep_serial_naive(lat, rng);
            history.record(s, lat, flips);
        }

        // Save the simulation history data in a CSV file
        std::string data_file_name = "naive_" + std::to_string(t) + "_" +
                                    std::to_string(L) + "_" +
                                    std::to_string(mc_steps_num) + ".csv";
        history.saveToCSV("data/" + data_file_name);
        std::cout << "Results saved to data/" << data_file_name << std::endl;

    }

    std::cout << "All simulations completed." << std::endl;




    return 0;

}