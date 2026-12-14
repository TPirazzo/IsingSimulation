#include "lattice.cuh"
#include "cuda_utils.cuh"
#include "observables.cuh"
#include "cuda_utils.cuh"
#include <iostream>
#include <chrono>

// ==============================
//      Kernels definition
// ==============================
__global__ void compute_magnetization(int* d_lattice, int* d_block_magnetizations, int lattice_linear_size) {
    
    __shared__ int mag_block[1024];

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int thread = threadIdx.y * blockDim.x + threadIdx.x;

    int local_spin = 0;
    int l = lattice_linear_size;
    if (row < l && col < l) {
        local_spin = d_lattice[row * l + col]; //<- access to global memory
    }

    mag_block[thread] = local_spin;
    __syncthreads();

    int block_size = blockDim.x * blockDim.y;
    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (thread < stride) {
            mag_block[thread] += mag_block[thread + stride];
        }
        __syncthreads();
    }

    if (thread == 0) {
        int block_id = blockIdx.y * gridDim.x + blockIdx.x;
        d_block_magnetizations[block_id] = mag_block[0];
    }
}


__global__ void compute_energy(int *d_lattice, int *d_energy, int lattice_linear_size){

    // Define a shared variable by all the threads in a block
    __shared__ int energy_block[1024];

    // Define the global index
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // Local index in the block
    int thread = threadIdx.y * blockDim.x + threadIdx.x;

    // Private variable of each thread
    int local_energy = 0;
    int l = lattice_linear_size;

    if (row < l && col < l){

        // Row-major layout -> faster memory access 
        int idx = row * l + col;
        int spin = d_lattice[idx]; //<- global memory access

        // Neighbors with periodic boundary conditions:
        // Compute only the right and the down neighbours indexes to avoid 
        // to add the same values twice
        int right = ( col == l-1 )  ? 0   : col + 1;
        int down  = ( row == l-1 )  ? 0   : row + 1;
        
        // Compute the single contribution
        int right_spin = d_lattice[row * l + right]; //<- global memory access
        int down_spin = d_lattice[down * l + col]; //<- global memory access
        local_energy = -spin * (right_spin + down_spin);
    }

    // Each thread of the block copy its result in the shared array
    energy_block[thread] = local_energy;

    // Wait all the threads to end 
    __syncthreads();

    // Parallel reduction to sum the contributions of the block
    int block_size = blockDim.x * blockDim.y;

    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (thread < stride) {
            energy_block[thread] += energy_block[thread + stride];
        }
        // Synchronize threads within a block to ensure summation is complete
        __syncthreads();
    }

    // The first thread in the block writes the result of this block to the uutput array
    if (thread == 0) {
        int block_id = blockIdx.y * gridDim.x + blockIdx.x;
        d_energy[block_id] = energy_block[0];
    }

}

// Kernel to perform parallel reduction over blocks
__global__ void reduce_blocks(int* d_block_energies, float* d_total_energy, int num_blocks, float J = 1.0) {

    /*
    ATT! -> This kernel must to be lunched on a single block with a number of threads
    that is a power of two
    */

    // Shared variable
    __shared__ int sdata[1024];

    // Thread index within the block
    int thread = threadIdx.x;
    
    // Grid-stride loop
    int par_sum = 0;
    for (int i = thread; i < num_blocks; i += blockDim.x) {
        par_sum += d_block_energies[i]; //<- access to the global memory
    }
    sdata[thread] = par_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (thread < stride) {
            sdata[thread] += sdata[thread + stride];
        }
        __syncthreads();
    }

    if (thread == 0) {
        *d_total_energy = J * sdata[0];
    }
}

// ==============================
//      Host wrappers
// ==============================

// wrap function for the energy computation kernel
EnergyResult compute_energy_gpu(IsingSystem &sys) {

    EnergyResult res;
    
    dim3 blockDim(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);
    dim3 gridDim((sys.L + blockDim.x - 1) / blockDim.x,
                 (sys.L + blockDim.y - 1) / blockDim.y);

    int block_size = blockDim.x * blockDim.y;
    int num_blocks = gridDim.x * gridDim.y;

    // Check the maximum (1024) and minimum size (> 0) for each reduction block
    if (block_size <= 0 || block_size > 1024) {
        std::cerr << "Error: block_size (" << block_size 
                  << ") the reduction block size must be between 1 and 1024." << std::endl;
        std::exit(EXIT_FAILURE);
    }

    // Check that the block size is a power of 2
    if ((block_size & (block_size - 1)) != 0) {
        std::cerr << "Error: block_size (" << block_size 
                  << ") must be a power of 2." << std::endl;
        std::exit(EXIT_FAILURE);
    }

    // Azzera l'accumulatore su GPU prima di atomicAdd (non doc=vrebbe servire)
    // cudaCheckError(cudaMemset(sys.d_block_energies, 0, num_blocks*sizeof(int)));

    cudaEvent_t start, stop;
    float energy_computation_time = 0.0f;
    float reduction_time = 0.0f;
    cudaCheckError(cudaEventCreate(&start));
    cudaCheckError(cudaEventCreate(&stop));
    cudaCheckError(cudaEventRecord(start));

    // Lunch the kernel for the energy computation per block
    compute_energy<<<gridDim, blockDim>>>(sys.d_lattice, sys.d_block_energies, sys.L);
    cudaCheckError(cudaEventRecord(stop));
    cudaCheckError(cudaEventSynchronize(stop));
    cudaEventElapsedTime(&energy_computation_time, start, stop);
    res.execution_time = energy_computation_time;

    // Reduction phase
    cudaCheckError(cudaEventRecord(start));
    int N_red_threads = get_optimal_threads(num_blocks);
    reduce_blocks<<<1, N_red_threads>>>(sys.d_block_energies, sys.d_total_energy, num_blocks);
    cudaCheckError(cudaEventRecord(stop));
    cudaCheckError(cudaEventSynchronize(stop));
    cudaCheckError(cudaEventElapsedTime(&reduction_time, start, stop));
    res.red_time = reduction_time;

    // Controllo errori di lancio dopo i kernel
    cudaCheckError(cudaGetLastError());

    // Copy the energy from the GPU to the host
    cudaCheckError(cudaMemcpy(&res.total_energy, sys.d_total_energy, sizeof(float), cudaMemcpyDeviceToHost));

    // Destroy the cuda events
    cudaCheckError(cudaEventDestroy(start));
    cudaCheckError(cudaEventDestroy(stop));

    return res;
}


// wrap function for the energy computation kernel
MagnetizationResult compute_magnetization_gpu(IsingSystem &sys){

    MagnetizationResult res;
    
    dim3 blockDim(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);
    dim3 gridDim((sys.L + blockDim.x - 1) / blockDim.x,
                 (sys.L + blockDim.y - 1) / blockDim.y);

    int block_size = blockDim.x * blockDim.y;
    int num_blocks = gridDim.x * gridDim.y;

    // Check the maximum (1024) and minimum size (> 0) for each reduction block
    if (block_size <= 0 || block_size > 1024) {
        std::cerr << "Error: block_size (" << block_size 
                  << ") the reduction block size must be between 1 and 1024." << std::endl;
        std::exit(EXIT_FAILURE);
    }

    // Check that the block size is a power of 2
    if ((block_size & (block_size - 1)) != 0) {
        std::cerr << "Error: block_size (" << block_size 
                  << ") must be a power of 2." << std::endl;
        std::exit(EXIT_FAILURE);
    }

    cudaEvent_t start, stop;
    float magnetization_computation_time = 0.0f;
    float reduction_time = 0.0f;
    cudaCheckError(cudaEventCreate(&start));
    cudaCheckError(cudaEventCreate(&stop));
    cudaCheckError(cudaEventRecord(start));

    // Lunch the kernel for the M computation per block
    compute_magnetization<<<gridDim, blockDim>>>(sys.d_lattice, sys.d_block_magnetizations, sys.L);
    cudaCheckError(cudaEventRecord(stop));
    cudaCheckError(cudaEventSynchronize(stop));
    cudaEventElapsedTime(&magnetization_computation_time, start, stop);
    res.execution_time = magnetization_computation_time;

    // Reduction phase
    cudaCheckError(cudaEventRecord(start));
    int N_red_threads = get_optimal_threads(num_blocks);
    reduce_blocks<<<1, N_red_threads>>>(sys.d_block_magnetizations, sys.d_total_magnetization, num_blocks);
    cudaCheckError(cudaEventRecord(stop));
    cudaCheckError(cudaEventSynchronize(stop));
    cudaCheckError(cudaEventElapsedTime(&reduction_time, start, stop));
    res.red_time = reduction_time;

    // Controllo errori di lancio dopo i kernel
    cudaCheckError(cudaGetLastError());

    // Copy the energy from the GPU to the host
    cudaCheckError(cudaMemcpy(&res.total_magnetization, sys.d_total_magnetization, sizeof(float), cudaMemcpyDeviceToHost));

    // Destroy the cuda events
    cudaCheckError(cudaEventDestroy(start));
    cudaCheckError(cudaEventDestroy(stop));

    return res;
}

//==========================
//      CPU functions 
//==========================

EnergyResult compute_energy_cpu(IsingSystem &sys){

    // Start the timer
    auto start = std::chrono::high_resolution_clock::now();


    // Linear size of the lattice
    int L = sys.L;

    // Variables for the final result
    int latt_energy = 0;
    EnergyResult res;
    res.red_time = 0;

    for (int i=0; i<L; i++){
        for(int j=0; j<L; j++){

            // Retrive the value of the site
            int spin = sys.h_lattice[(i*L) + j];

            // Solenoid boundary conditions
            // int up = ((i-1+L) % L)*L + j;
            // int left = (i*L) + ((j-1+L) % L);
            int down = ((i+1) % L)*L + j;
            int right = (i*L) + ((j+1) % L);

            // Sum the contributes
            int local_energy = -spin * (sys.h_lattice[right]+
                                        sys.h_lattice[down]);
            
            latt_energy += local_energy;

        }
    }

    // Stop the timer
    auto stop = std::chrono::high_resolution_clock::now();

    // Store results
    res.execution_time = std::chrono::duration<float, std::milli>(stop - start).count();
    res.total_energy = latt_energy;
    return res;
}

MagnetizationResult compute_magnetization_cpu(IsingSystem &sys){
    // Start the timer
    auto start = std::chrono::high_resolution_clock::now();


    // Linear size of the lattice
    int L = sys.L;

    // Variables for the final result
    int latt_mag = 0;
    MagnetizationResult res;
    res.red_time = 0;

    for (int i=0; i<L; i++){
        for(int j=0; j<L; j++){

            // Retrive the value of the site and sum up
            latt_mag += sys.h_lattice[(i*L) + j];

        }
    }

    // Stop the timer
    auto stop = std::chrono::high_resolution_clock::now();

    // Store results
    res.execution_time = std::chrono::duration<float, std::milli>(stop - start).count();
    res.total_magnetization = latt_mag;
    return res;
}

