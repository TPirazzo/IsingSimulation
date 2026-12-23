#include "split_lattices.cuh"
#include "cuda_utils.cuh"
#include <curand_kernel.h>
#include <cstdlib>
#include <chrono>


//==========================================
//          Implemented kernels
//==========================================

__global__ void lattice_initialization_kernel_imp(int8_t *d_lattice, int lattice_linear_size, bool hot, unsigned long long seed) {

    // Define the global index
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < lattice_linear_size && col < lattice_linear_size) {

        // Global thread index
        int idx = row * lattice_linear_size + col;

        // This kernel is called only as first step of the simulation
        // Set up a deterministic initialization
        curandStatePhilox4_32_10_t local_state;
        curand_init(seed, idx, 0, &local_state);
        if(hot==true){
            // Draw a number from a uniform distribution to istantiate the spin
            float r = curand_uniform(&local_state);
            d_lattice[idx] = (r < 0.5f) ? -1 : 1;
        }else{
            d_lattice[idx] = 1;
        }
    }
}

// Kernels to split and merge the lattice in "even" and "odd" spins
__global__ void split_lattice_gpu(int8_t *d_lattice, int8_t *d_even_lattice, int8_t *d_odd_lattice, int l){

    // Thread indexing
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < l && col < l) {

        // Read the spin from the original lattice
        int8_t spin = d_lattice[row * l + col];

        // Compute the position in the compressed "even" or "odd" lattice
        // The shift is determined by the parity of the row and column indices 
        // (row + col) & 1 is the bitwise operation equivalent to (row + col) % 2 -> tell us if the cell is "even" or "odd"
        // (row & 1) is the bitwise operation equivalent to row % 2 -> tell us if the row is even or odd
        // ^ is the bitwise XOR operator -> it tells us if the row and column have the same parity or not
        int shift = (row & 1) ^ ((row + col) & 1); 
        int idx_comp = row * (l / 2) + ((col - shift) / 2); 

        // Check if the cell is "even" or "odd" and save the value in the right 
        // compressed lattice 
        if (((row + col) & 1) == 0){
            d_even_lattice[idx_comp] = spin;
        } else {
            d_odd_lattice[idx_comp] = spin;
        }

        /*
        N.B.: The logic of the shift is as follows:
        - If the row is even (row & 1 == 0), then the even cells are at col = 0, 2, 4, ... and the odd cells are at col = 1, 3, 5, ...
        - If the row is odd (row & 1 == 1), then the even cells are at col = 1, 3, 5, ... and the odd cells are at col = 0, 2, 4, ...
        - The shift variable tells us if we need to shift the column index by 1 or not to get the correct index in the compressed lattice.
        - The idx_comp variable computes the index in the compressed lattice by taking into account the shift and dividing by 2 
        (since we are only storing half of the cells).

        This is not the most efficient way to do this. We could ignore the shift variable and write
        directly in idx_comp = row * (l >> 1) + (col >> 1) but it is less clear and way more difficult to understand.
        */
    }
}

__global__ void merge_lattice_gpu(int8_t *d_lattice, int8_t *d_even_lattice, int8_t *d_odd_lattice, int l){

    // Thread indexing
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < l && col < l) {

        // The first half of the thread read from the even lattice and the second half from the odd lattice
        int8_t spin;
        int half_l = l >> 1;
        int row_parity = row & 1; // 0 if even, 1 if odd

        // Coalescent access to the even and odd lattices only in the reading phase, 
        // the writing phase is not coalescent...
        if (col < half_l) {
            // Read from the even lattice
            spin = d_even_lattice[row * half_l + col];
            // Write in the original lattice at the correct position
            d_lattice[row * l + (col*2) + row_parity] = spin;
        } else {
            // Read from the odd lattice
            spin = d_odd_lattice[row * half_l + (col - half_l)];
            // Write in the original lattice at the correct position
            d_lattice[row * l + (col - half_l)*2 + (1-row_parity)] = spin;
        }
    }
}

/*
Implemented kernel for the MC step:
- Assume that the lattice is already divided in "even" and "odd" spins in two different arrays of size L*L/2.
- Pass to the kernel the pointer to the array of the "even" and "odd" spins.
- If we pass the pointer to the "even" spins, we need to pass also the pointer to the "odd" spins as the array of the neighbors.
- Perform the MC step for half lattice (we need to lunch it twice).
- Compute the observables variation and keep track of the flip.
- Reduce the results over blocks and save them in the global memory
*/

__global__ void mc_step_implemented(int8_t * __restrict__ target_spins,
                                    const int8_t * __restrict__ neighbor_spins,
                                    unsigned long long seed,
                                    unsigned long long subsequence_offset, // es. 2 * step + color
                                    unsigned int color,
                                    int l, float exp4, float exp8,
                                    int * __restrict__ d_block_flips,
                                    int * __restrict__ d_block_dE,
                                    int * __restrict__ d_block_dM){
    
    // Divide the lattice linear size by two
    int half_l = l / 2;

    // Global index of the thread in the grid 
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    // Initialize private variables to store the number of flipped spins, 
    // the energy variation and the magnetization variation for each thread 
    int my_flip = 0;
    int my_dE = 0;
    int my_dM = 0;

    // Compute the 1D thread id in the block and the block size
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int block_size = blockDim.x * blockDim.y;
    
    // Check if the thread is within the bounds of the half width of the lattice
    if (row < l && col < half_l) {

        // Compute the global index of the thread in the compressed array
        int idx = row * half_l + col;
        int8_t spin = target_spins[idx];

        // Compute the indexes of the neighbours in the other arrray
        // In a row, the elements in the compressed array are shifted depending on the parity of 'row' and 'color'
        // The shift is computed as the XOR of the parity of the row and the color (0 for even, 1 for odd)
        // color = 0 -> even sites -> (row+col)%2 == 0
        // color = 1 -> odd sites -> (row+col)%2 == 1
        int shift = (row & 1) ^ color; 
        
        // The neighbours are in a T fashion disposition in the compressed array
        int c_left  = (shift == 0) ? ((col == 0) ? half_l - 1 : col - 1) : col;
        int c_right = (shift == 0) ? col : ((col == half_l - 1) ? 0 : col + 1);
        int r_up    = (row == 0) ? l - 1 : row - 1;
        int r_down  = (row == l - 1) ? 0 : row + 1;

        // Sum the neighbours
        int nn_sum = neighbor_spins[row * half_l + c_left]  +
                     neighbor_spins[row * half_l + c_right] +
                     neighbor_spins[r_up * half_l + col]    +
                     neighbor_spins[r_down * half_l + col];

        // Delta_E is computed in units of J
        int Delta_E = 2 * spin * nn_sum;

        // Compute if we have a spin flip or not
        bool accept = false;
        if (Delta_E <=0){
            accept = true;
        }else{
            curandStatePhilox4_32_10_t local_state;
            curand_init(seed, idx, subsequence_offset+color, &local_state);
            float prob = (Delta_E == 4) ? exp4 : exp8;
            if (curand_uniform(&local_state) < prob) {
                accept = true;
            }
        }

        if (accept){
            target_spins[idx] = -spin;
            my_flip = 1;
            my_dE = Delta_E;
            my_dM = -2 * spin;
        }
    }

    // Set the block shared variables to count the number of flipped spins in the block
    __shared__ int s_flips[1024];
    __shared__ int s_dE[1024];
    __shared__ int s_dM[1024];

    // Each thread write its own results in the shared memory of the block
    s_flips[tid] = my_flip;
    s_dE[tid] = my_dE;
    s_dM[tid] = my_dM;
    __syncthreads();

    // Sum up the results within a block (a power of 2 block_size is needed)
    for (int stride = block_size >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_flips[tid] += s_flips[tid + stride];
            s_dE[tid] += s_dE[tid + stride];
            s_dM[tid] += s_dM[tid + stride];
        }
        __syncthreads();
    }

    // thread 0-th thread in the block write the total sum of the block in the global memory 
    // If the kernel has been lunched with color = 0 (even) -> write the results of the first half MC step
    // If the kernel has been lunched with color = 1 (odd) -> update the value of the previous half MC step
    // A complete MC step or sweep is made lunching this kernel twice: first with color=0 and the with color=1
    if (tid == 0) {
        int block_id = blockIdx.y * gridDim.x + blockIdx.x;
        if (color == 0) {
            // Siti pari: scrive il risultato del primo mezzo-step
            d_block_flips[block_id] = s_flips[0];
            d_block_dE[block_id] = s_dE[0];
            d_block_dM[block_id] = s_dM[0];
        } else {
            // Siti dispari: somma al risultato dei siti pari dello stesso blocco!
            d_block_flips[block_id] += s_flips[0];
            d_block_dE[block_id] += s_dE[0];
            d_block_dM[block_id] += s_dM[0];
        }
    }
}
   


// This is foundamentally a reduction kernel that sums the contributions of each block and stores them in the global arrays d_hist_flips, d_hist_dE, and d_hist_dM.
__global__ void record_step_observables(const int *d_block_flips,
                                        const int *d_block_dE,
                                        const int *d_block_dM,
                                        int *d_hist_flips, // Array with length num_steps
                                        int *d_hist_dE,    // Array with length num_steps (in units of J)
                                        int *d_hist_dM,    // Array with length num_steps
                                        int num_blocks,
                                        int step){ // step is the index of the current MC step in the simulation
    /*
    Lunch this kernel after lunching the previous one twice: first with color = 0 and then with color=1
    */
    
    // Shared variables for the block results
    __shared__ int s_flips[1024];
    __shared__ int s_dE[1024];
    __shared__ int s_dM[1024];

    // 1D index fot the threads
    int thread = threadIdx.x;

    // Private variables for partial results during the reduction
    int par_flips = 0;
    int par_dE = 0;
    int par_dM = 0;

    // Each thread sums the contributions of multiple blocks 
    //if the number of blocks exceeds the number of threads in the block
    for (int i = thread; i < num_blocks; i += blockDim.x) {
        par_flips += d_block_flips[i];
        par_dE += d_block_dE[i];
        par_dM += d_block_dM[i];
    }

    // Store the partial sums in shared memory
    s_flips[thread] = par_flips;
    s_dE[thread] = par_dE;
    s_dM[thread] = par_dM;
    __syncthreads();

    // Reduce the partial sums in shared memory to get the total sum
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (thread < stride) {
            s_flips[thread] += s_flips[thread + stride];
            s_dE[thread] += s_dE[thread + stride];
            s_dM[thread] += s_dM[thread + stride];
        }
        __syncthreads();
    }

    // The 0-th thread write the final summation in the global memory
    if (thread == 0) {
        d_hist_flips[step] = s_flips[0];
        d_hist_dE[step] = s_dE[0];
        d_hist_dM[step] = s_dM[0];
    }
}


// ====================================================
//      Host wrappers for the implemented kernels
// ====================================================

// Wrap function to allocate and manage the memory
void allocate_system_imp(IsingSystem_imp &sys, int L, float T, int steps, bool hot_init){
    sys.L = L;
    sys.T = T;
    sys.N = L * L;
    sys.hot = hot_init;
    sys.lattice_mem_size = sys.N * sizeof(int8_t);
    sys.half_lattice_mem_size = L * (L/2) * sizeof(int8_t);
    sys.history_arrays_size = steps * sizeof(int);


    // The number of blocks for the reduction of energies and magnetizations is not fixed
    // => compute the maximum size and initialize the array with it
    int max_grid_x = ((L / 2) + THREADS_PER_BLOCK_X - 1) / THREADS_PER_BLOCK_X;
    int max_grid_y = (L + THREADS_PER_BLOCK_Y - 1) / THREADS_PER_BLOCK_Y;
    int num_blocks = max_grid_x * max_grid_y;

    sys.h_lattice = (int8_t *)malloc(sys.lattice_mem_size);
    if (sys.h_lattice == NULL) {
        fprintf(stderr, "Host malloc failed\n");
        exit(EXIT_FAILURE);
    }

    sys.h_hist_flips = (int *)malloc(sys.history_arrays_size);
    if (sys.h_hist_flips == NULL) {
        fprintf(stderr, "Host malloc failed\n");
        exit(EXIT_FAILURE);
    }

    sys.h_hist_dE = (int *)malloc(sys.history_arrays_size);
    if (sys.h_hist_dE == NULL) {
        fprintf(stderr, "Host malloc failed\n");
        exit(EXIT_FAILURE);
    }

    sys.h_hist_dM = (int *)malloc(sys.history_arrays_size);
    if (sys.h_hist_dM == NULL) {
        fprintf(stderr, "Host malloc failed\n");
        exit(EXIT_FAILURE);
    }

    cudaCheckError(cudaMalloc((void **)&sys.d_lattice, sys.lattice_mem_size));
    cudaCheckError(cudaMalloc((void **)&sys.d_even_lattice, sys.half_lattice_mem_size));
    cudaCheckError(cudaMalloc((void **)&sys.d_odd_lattice, sys.half_lattice_mem_size));

    cudaCheckError(cudaMalloc((void **)&sys.d_hist_flips, sys.history_arrays_size));
    cudaCheckError(cudaMalloc((void **)&sys.d_hist_dE, sys.history_arrays_size));
    cudaCheckError(cudaMalloc((void **)&sys.d_hist_dM, sys.history_arrays_size));

    cudaCheckError(cudaMalloc((void **)&sys.d_block_flips, num_blocks * sizeof(int)));
    cudaCheckError(cudaMalloc((void **)&sys.d_block_dE, num_blocks * sizeof(int)));
    cudaCheckError(cudaMalloc((void **)&sys.d_block_dM, num_blocks * sizeof(int)));
}

// Wrap function to do the initialization on the gpu and measure execution time
template <bool MeasureTime>
float init_hot_gpu_imp(IsingSystem_imp &sys, unsigned long long seed){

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

    lattice_initialization_kernel_imp <<< gridDim, blockDim >>> (sys.d_lattice, sys.L, sys.hot, seed);
    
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

// Wrap function to do a single simulation step and/or split and merge of the lattices on the gpu and measure execution time
// TO DO: check the execution time measurement process
template <bool SplitLattice, bool MergeLattices>
void mc_step_gpu_imp(IsingSystem_imp &sys, float exp4, float exp8, int step, unsigned long long seed){

    // Split the lattice in the "even" and "odd" arrays
    if (SplitLattice){
        // Grid
        dim3 blockDim_split(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);
        dim3 gridDim_split((sys.L + blockDim_split.x - 1) / blockDim_split.x,
                           (sys.L + blockDim_split.y - 1) / blockDim_split.y);
        // Lunch the kernel
        split_lattice_gpu <<< gridDim_split, blockDim_split >>> (sys.d_lattice, sys.d_even_lattice, sys.d_odd_lattice, sys.L);
    }

    // Grid for 
    dim3 blockDim_step(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);
    dim3 gridDim_step((sys.L/2 + blockDim_step.x - 1) / blockDim_step.x,
                      (sys.L + blockDim_step.y - 1) / blockDim_step.y);

    // Parameter for the pseudo random generator
    unsigned long long subsequence_offset = 2 * step; 
    // Compute a single step with the "split lattice" trick
    mc_step_implemented <<< gridDim_step, blockDim_step >>> (sys.d_even_lattice, 
                                                               sys.d_odd_lattice, 
                                                               seed, subsequence_offset, 0, 
                                                               sys.L, exp4, exp8, 
                                                               sys.d_block_flips,
                                                               sys.d_block_dE,
                                                               sys.d_block_dM);

    mc_step_implemented <<< gridDim_step, blockDim_step >>> (sys.d_odd_lattice, 
                                                               sys.d_even_lattice, 
                                                               seed, subsequence_offset, 1, 
                                                               sys.L, exp4, exp8, 
                                                               sys.d_block_flips,
                                                               sys.d_block_dE,
                                                               sys.d_block_dM);


    // Reduction phase
    int num_blocks = gridDim_step.x * gridDim_step.y;
    int optimal_threads = get_optimal_threads(num_blocks);

    dim3 blockDim_red(optimal_threads); // Power of 2 <= 1024
    dim3 gridDim_red(1);                // Always just one block!

    record_step_observables<<<gridDim_red, blockDim_red>>>(sys.d_block_flips,
                                                           sys.d_block_dE,
                                                           sys.d_block_dM,
                                                           sys.d_hist_flips,
                                                           sys.d_hist_dE,
                                                           sys.d_hist_dM,
                                                           num_blocks,
                                                           step);

    cudaCheckError(cudaGetLastError());

    if (MergeLattices){
        // Grid
        dim3 blockDim_merge(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);
        dim3 gridDim_merge((sys.L + blockDim_merge.x - 1) / blockDim_merge.x,
                           (sys.L + blockDim_merge.y - 1) / blockDim_merge.y);
        // Lunch the kernel
        merge_lattice_gpu <<< gridDim_merge, blockDim_merge >>> (sys.d_lattice, sys.d_even_lattice, sys.d_odd_lattice, sys.L);
    }
}

// Move data from device to host
void sync_lattice_to_host_imp(IsingSystem_imp &sys) {
    cudaCheckError(cudaMemcpy(sys.h_lattice, sys.d_lattice, sys.lattice_mem_size, cudaMemcpyDeviceToHost));
    cudaCheckError(cudaMemcpy(sys.h_hist_flips, sys.d_hist_flips, sys.history_arrays_size, cudaMemcpyDeviceToHost));
    cudaCheckError(cudaMemcpy(sys.h_hist_dE, sys.d_hist_dE, sys.history_arrays_size, cudaMemcpyDeviceToHost));
    cudaCheckError(cudaMemcpy(sys.h_hist_dM, sys.d_hist_dM, sys.history_arrays_size, cudaMemcpyDeviceToHost));
}

// Wrap function to free the memory
void free_system(IsingSystem_imp &sys) {

    // Clean the cpu memory
    free(sys.h_lattice);
    free(sys.h_hist_flips);
    free(sys.h_hist_dE);
    free(sys.h_hist_dM);

    // Clean the gpu memory
    cudaCheckError(cudaFree(sys.d_lattice));
    cudaCheckError(cudaFree(sys.d_even_lattice));
    cudaCheckError(cudaFree(sys.d_odd_lattice));
    cudaCheckError(cudaFree(sys.d_hist_flips));
    cudaCheckError(cudaFree(sys.d_hist_dE));
    cudaCheckError(cudaFree(sys.d_hist_dM));
    cudaCheckError(cudaFree(sys.d_block_flips));
    cudaCheckError(cudaFree(sys.d_block_dE));
    cudaCheckError(cudaFree(sys.d_block_dM));
}

// template functions instantiation
//template void mc_step_gpu_imp<false,false>(IsingSystem_imp &sys, float exp4, float exp8, int step, unsigned long long seed);
//template float init_hot_gpu_imp<false>(IsingSystem_imp &sys, unsigned long long seed);

template float init_hot_gpu_imp<true>(IsingSystem_imp&, unsigned long long);
template float init_hot_gpu_imp<false>(IsingSystem_imp&, unsigned long long);

template void mc_step_gpu_imp<true, false>(IsingSystem_imp&, float, float, int, unsigned long long);
template void mc_step_gpu_imp<false, false>(IsingSystem_imp&, float, float, int, unsigned long long);
template void mc_step_gpu_imp<false, true>(IsingSystem_imp&, float, float, int, unsigned long long);
template void mc_step_gpu_imp<true, true>(IsingSystem_imp&, float, float, int, unsigned long long);