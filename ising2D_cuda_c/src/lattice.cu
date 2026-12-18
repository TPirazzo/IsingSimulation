#include "lattice.cuh"
#include "cuda_utils.cuh"
#include <curand_kernel.h>
#include <cstdlib>
#include <chrono>

// ==============================
//      Kernels definition
// ==============================
__global__ void lattice_initialization_kernel(int *d_lattice, curandStatePhilox4_32_10_t *d_states, int lattice_linear_size, unsigned long long seed) {

    // Define the global index
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < lattice_linear_size && col < lattice_linear_size) {
        int idx = row * lattice_linear_size + col;

        curandStatePhilox4_32_10_t local_state;
        // PRIMA (lentissimo: fa idx * 2^67 salti matematici):
        // curand_init(seed, idx, 0, &local_state);

        // DOPO (istantaneo: < 0.2 ms anche su reticoli 4096x4096):
        curand_init(seed, idx, 0, &local_state);

        float r = curand_uniform(&local_state);
        d_lattice[idx] = (r < 0.5f) ? -1 : 1;

        // save the curanState for the next step 
        d_states[idx] = local_state;
    }
}

// Chess trick! -> update separatly the "odd_spins" and the "even_spins" -> color = 0 (even); color = 1 (odd);
__global__ void mc_step(int *d_lattice, curandStatePhilox4_32_10_t *d_states, unsigned int color, int lattice_linear_size, float beta, int* d_flip_count){

    // Define a variable shared by all the threads in a block to count the flipped spins
    __shared__ int block_flips;

    // Use just a thread to set at zero the variable value 
    if (threadIdx.x == 0 && threadIdx.y == 0){
        block_flips = 0;
    }
    // In a given block the threads are executed in warps of 32 thread
    // Syncronization is needed to avoid race condition
    __syncthreads();
    
    // Define the global index
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    int l = lattice_linear_size;
    bool flip = false;

    if (row < l && col < l) {

        // Divide the lattice in "even" and odd "sites"
        // Shutdown the threads of the other "color"
        if ( ((row + col) & 1) == color ){

            // Define the global index of the thread
            int idx = row * l + col;

            // Retrive the random state
            curandStatePhilox4_32_10_t local_state = d_states[idx];

            // Instatiate useful local variables
            float Delta_E;
            float nn_sum;
            int spin = d_lattice[idx];
            
            // neighbors with periodic boundary conditions
            int right = ( col == l-1 )  ? 0   : col + 1;
            int left  = ( col == 0 )    ? l-1 : col - 1;
            int up    = ( row == 0 )    ? l-1 : row - 1;
            int down  = ( row == l-1 )  ? 0   : row + 1;

            // Sum up the spin values of the neighbours 
            nn_sum = d_lattice[row * l + right] +
                     d_lattice[row * l + left] +
                     d_lattice[up * l + col] +
                     d_lattice[down * l + col] ;
            
            // Compute the energy variation given by the spin flip (J=1, k=1)
            Delta_E = 2.0f * spin * nn_sum;

            // Metropolis criterion
            if ( Delta_E < 0 || (curand_uniform(&local_state) < expf(-beta * Delta_E)) ){
                d_lattice[idx] = -spin;
                flip = true;
            }

            // save the curanState for the next step 
            d_states[idx] = local_state;
             
        }
    }

    // flip => increment the block shared variable by one
    if (flip) {
        atomicAdd(&block_flips, 1);
    }
    // Wait for all the threads to finish the computation before updating the global variable
    __syncthreads(); 

    // Only one thread add the partial result to the general counter
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        atomicAdd(d_flip_count, block_flips);
    }
} 

    

// ==============================
//      Host wrappers
// ==============================

// Wrap function to allocate and manage the memory
void allocate_system(IsingSystem &sys, int L, float T, int L_max=128){
    sys.L = L;
    sys.T = T;
    sys.N = L * L;
    sys.lattice_mem_size = L * L * sizeof(int);
    sys.states_mem_size = L * L * sizeof(curandStatePhilox4_32_10_t);

    // The number of blocks for the reduction of energies and magnetizations is not fixed
    // => compute the maximum size and initializr the array with it
    int max_grid_x = (L_max + THREADS_PER_BLOCK_X - 1) / THREADS_PER_BLOCK_X;
    int max_grid_y = (L_max + THREADS_PER_BLOCK_Y - 1) / THREADS_PER_BLOCK_Y;
    int max_blocks = max_grid_x * max_grid_y;

    sys.h_lattice = (int *)malloc(sys.lattice_mem_size);
    if (sys.h_lattice == NULL) {
        fprintf(stderr, "Host malloc failed\n");
        exit(EXIT_FAILURE);
    }

    sys.h_flip_count = (int *)malloc(sizeof(int));
    if (sys.h_flip_count == NULL) {
        fprintf(stderr, "Host malloc failed\n");
        exit(EXIT_FAILURE);
    }

    sys.h_total_energy = (float *)malloc(sizeof(float));
    if (sys.h_total_energy == NULL) {
        fprintf(stderr, "Host malloc failed\n");
        exit(EXIT_FAILURE);
    }

    sys.h_total_magnetization = (float *)malloc(sizeof(float));
    if (sys.h_total_magnetization == NULL) {
        fprintf(stderr, "Host malloc failed\n");
        exit(EXIT_FAILURE);
    }

    cudaCheckError(cudaMalloc((void **)&sys.d_lattice, sys.lattice_mem_size));
    cudaCheckError(cudaMalloc((void **)&sys.d_rnd_state, sys.states_mem_size));
    cudaCheckError(cudaMalloc((void **)&sys.d_flip_count, sizeof(int)));
    cudaCheckError(cudaMalloc((void **)&sys.d_block_energies, max_blocks * sizeof(int)));
    cudaCheckError(cudaMalloc((void **)&sys.d_block_magnetizations, max_blocks * sizeof(int)));
    cudaCheckError(cudaMalloc((void **)&sys.d_total_energy, sizeof(float)));
    cudaCheckError(cudaMalloc((void **)&sys.d_total_magnetization, sizeof(float)));
}

// Wrap function to free the memory
void free_system(IsingSystem &sys) {
    free(sys.h_lattice);
    free(sys.h_flip_count);
    cudaCheckError(cudaFree(sys.d_lattice));
    cudaCheckError(cudaFree(sys.d_rnd_state));
    cudaCheckError(cudaFree(sys.d_flip_count));
    cudaCheckError(cudaFree(sys.d_block_energies));
    cudaCheckError(cudaFree(sys.d_block_magnetizations));
    cudaCheckError(cudaFree(sys.d_total_energy));
    cudaCheckError(cudaFree(sys.d_total_magnetization));
}

// Wrap function to do the initialization on the gpu and measure execution time
template <bool MeasureTime>
float init_hot_gpu(IsingSystem &sys, unsigned long long seed){

    // Grid
    dim3 blockDim(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);
    dim3 gridDim((sys.L + blockDim.x - 1) / blockDim.x,
                 (sys.L + blockDim.y - 1) / blockDim.y);

    cudaEvent_t start, stop;

    if (MeasureTime){
        cudaCheckError(cudaEventCreate(&start));
        cudaCheckError(cudaEventCreate(&stop));
        cudaCheckError(cudaEventRecord(start));
    }

    lattice_initialization_kernel<<<gridDim, blockDim>>>(sys.d_lattice, sys.d_rnd_state, sys.L, seed);
    
    if (MeasureTime){
        cudaCheckError(cudaGetLastError());
        cudaCheckError(cudaEventRecord(stop));
        cudaCheckError(cudaEventSynchronize(stop));

        // Compute execution time
        float elapsed_ms = 0.0f;
        cudaCheckError(cudaEventElapsedTime(&elapsed_ms, start, stop));

        // Remove the cuda Events objects
        cudaCheckError(cudaEventDestroy(start));
        cudaCheckError(cudaEventDestroy(stop));

        // Return the execution time of the single MC step    
        return elapsed_ms;
    }

    if (!MeasureTime){
        return 0.0f;
    }
}

// Wrap function to do a single simulation step on the gpu and measure execution time
template <bool MeasureTime, bool InitLattice>
float mc_step_gpu(IsingSystem &sys, float beta, unsigned long long seed){

    // Grid
    dim3 blockDim(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);
    dim3 gridDim((sys.L + blockDim.x - 1) / blockDim.x,
                 (sys.L + blockDim.y - 1) / blockDim.y);

    // Declare the ceda events objects
    cudaEvent_t start, stop;

    if (MeasureTime){
        cudaCheckError(cudaEventCreate(&start));
        cudaCheckError(cudaEventCreate(&stop));
    }

    // Initialize the lattice
    if (InitLattice){
    lattice_initialization_kernel<<<gridDim, blockDim>>>(sys.d_lattice, sys.d_rnd_state, sys.L, seed);
    }

    // Start the clock
    if (MeasureTime){
        cudaCheckError(cudaEventRecord(start));
    }

    // Compute a single step with the "chess" trick
    mc_step <<< gridDim, blockDim >>> (sys.d_lattice, sys.d_rnd_state, 0, sys.L, beta, sys.d_flip_count);
    mc_step <<< gridDim, blockDim >>> (sys.d_lattice, sys.d_rnd_state, 1, sys.L, beta, sys.d_flip_count);
    cudaCheckError(cudaGetLastError());

    if (MeasureTime){
        cudaCheckError(cudaEventRecord(stop));
        cudaCheckError(cudaEventSynchronize(stop));

        // Compute execution time
        float elapsed_ms = 0.0f;
        cudaCheckError(cudaEventElapsedTime(&elapsed_ms, start, stop));
        
        // Remove the cuda Events objects
        cudaCheckError(cudaEventDestroy(start));
        cudaCheckError(cudaEventDestroy(stop));
        
        // Return the execution time of the single MC step
        return elapsed_ms;

    }

    if (!MeasureTime && !InitLattice){
        return 0.0f;
    }

}

// Initialization of the lattice on the cpu
float init_hot_cpu(IsingSystem &sys) {
    auto start = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < sys.N; i++) {
        sys.h_lattice[i] = (rand() % 2) * 2 - 1;
    }

    auto stop = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<float, std::milli>(stop - start).count();
}

// Initialization of the lattice on the cpu
float init_cold_cpu(IsingSystem &sys) {
    auto start = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < sys.N; i++) {
        sys.h_lattice[i] = 1;
    }

    auto stop = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<float, std::milli>(stop - start).count();
}

// Move data from device to host
void sync_lattice_to_host(IsingSystem &sys) {
    cudaCheckError(cudaMemcpy(sys.h_lattice, sys.d_lattice, sys.lattice_mem_size, cudaMemcpyDeviceToHost));
    cudaCheckError(cudaMemcpy(sys.h_flip_count, sys.d_flip_count, sizeof(int), cudaMemcpyDeviceToHost));
}


// template functions instantiation
template float init_hot_gpu<true>(IsingSystem&, unsigned long long);
template float init_hot_gpu<false>(IsingSystem&, unsigned long long);
template float mc_step_gpu<true, true>(IsingSystem&, float, unsigned long long);
template float mc_step_gpu<false, false>(IsingSystem&, float, unsigned long long);
