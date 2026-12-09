#include "lattice.cuh"
#include "cuda_utils.cuh"
#include "observables.cuh"
#include <iostream>

// ==============================
//      Kernels definition
// ==============================
//__global__ void compute_magnetization(int *d_lattice, double *d_magnetization, int lattice_linear_size){

    // Define the global index
    /*
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < lattice_linear_size && col < lattice_linear_size) {

        // Set the global thread index
        int idx = row * lattice_linear_size + col;

        for (int r=0; r < lattice_linear_size; r++){
            for (int k=0; k < lattice_linear_size; k++){
                row_sum += d_lattice[k*col+r];
            }
            tot_sum += row_sum;
        }
    }

}
*/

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
        int spin = d_lattice[idx];

        // Neighbors with periodic boundary conditions:
        // Compute only the right and the down neighbours indexes to avoid 
        // to add the same values twice
        int right = ( col == l-1 )  ? 0   : col + 1;
        int down  = ( row == l-1 )  ? 0   : row + 1;
        
        // Compute the single contribution
        int right_spin = d_lattice[row * l + right];
        int down_spin = d_lattice[down * l + col];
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
        atomicAdd(d_energy, (int)energy_block[0]);
    }

}

// ==============================
//      Host wrappers
// ==============================

// wrap function for the energy computation kernel
void compute_energy_gpu(IsingSystem &sys) {
    
    dim3 blockDim(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);
    dim3 gridDim((sys.L + blockDim.x - 1) / blockDim.x,
                 (sys.L + blockDim.y - 1) / blockDim.y);

    int block_size = blockDim.x * blockDim.y;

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

    // Azzera l'accumulatore su GPU prima di atomicAdd
    cudaCheckError(cudaMemset(sys.d_energy, 0, sizeof(int)));

    cudaEvent_t start, stop;
    cudaCheckError(cudaEventCreate(&start));
    cudaCheckError(cudaEventCreate(&stop));

    cudaCheckError(cudaEventRecord(start));

    // Se i controlli passano, lancia il kernel
    compute_energy<<<gridDim, blockDim>>>(sys.d_lattice, sys.d_energy, sys.L);
    cudaCheckError(cudaGetLastError()); // Controlla errori di lancio del kernel
    cudaCheckError(cudaEventRecord(stop));

    cudaCheckError(cudaEventSynchronize(stop));
    float milliseconds = 0;
    cudaCheckError(cudaEventElapsedTime(&milliseconds, start, stop));

    cudaCheckError(cudaEventDestroy(start));
    cudaCheckError(cudaEventDestroy(stop));
}