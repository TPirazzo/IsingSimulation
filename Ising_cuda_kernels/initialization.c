// cuda kernel for the lattice initialization

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>

#define THREADS_PER_BLOCK_X 16 // Number of threads per block in X
#define THREADS_PER_BLOCK_Y 16 // Number of threads per block in Y
#define RANDOM_SEED 42 // random seed for replicability


//============================
//      Useful functions
//============================

// Macro to control CUDA errors
#define cudaCheckError(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true) {
   if (code != cudaSuccess) {
      fprintf(stderr, "CUDA Error: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}


//Function to write a PGM file of the lattice
void write_lattice_pgm(const char *filename, int *lattice, int lattice_linear_size, int scaling_factor, int max_val) {
    FILE *file = fopen(filename, "w");
    if (file == NULL) {
        printf("Error: Could not open file for writing.\n");
        return;
    }

    // Scale up the lattice for a readable representation
    int L = lattice_linear_size * scaling_factor;

    // Write the PGM header
    fprintf(file, "P2\n");
    fprintf(file, "%d %d\n", L, L);
    fprintf(file, "%d\n", max_val);

    // Write the pixel values considering the zoom
    // r is the row index
    for (int r = 0; r < lattice_linear_size; r++) {

        // Repeat the full row 'scaling_factor' times 
        for (int kr = 0; kr < scaling_factor; kr++) {
            
            // Select the right value to write 
            for (int col = 0; col < lattice_linear_size; col++) {
                
                // here spin_val is +1 or -1 ...
                int spin_val = lattice[r * lattice_linear_size + col];

                // ... rescale to 0 or 255 (bw scale)
                if (spin_val==1) {
                    spin_val = spin_val * max_val;
                }else{
                    spin_val = 0;
                }

                // repeat without changing the value 'scaling_factor' times (horizontal zoom)
                for (int kc = 0; kc < scaling_factor; kc++) {
                    fprintf(file, "%d ", spin_val);
                }
            }
            // New line and repeat all equal!
            fprintf(file, "\n");  
        }
    }

    fclose(file);  // Close the file
}

//Function to initialize the lattice in the "hot" phase
void initialize_random_lattice(int *lattice, int lattice_linear_size){

    int N = lattice_linear_size * lattice_linear_size; 
    for (int i = 0; i < N; i++){

        // rand() gives an integer between 0 and RAND_MAX
        // Since we want -1 or +1:
        lattice[i] = (rand() % 2) * 2 - 1;
    }

}

//Function to initialize the lattice in a "cold" phase
void initialize_ordered_lattice(int *lattice, int lattice_linear_size){

    int N = lattice_linear_size * lattice_linear_size; 
    for (int i = 0; i < N; i++){

        // rand() gives an integer between 0 and RAND_MAX
        // Since we want -1 or +1:
        lattice[i] = 1;
    }

}

//==============================
//      Kernels definition
//==============================

__global__ void lattice_initialization_kernel(int *d_lattice, curandState *d_states, int lattice_linear_size, unsigned long seed) {
    
    // Compute the 2D indexes of each thread in the global grid
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // Check the sizes
    if (row < lattice_linear_size && col < lattice_linear_size) {
        int idx = row * lattice_linear_size + col;

        // Initialize the state of the random number generator for the thread in position idx
        curand_init(seed, idx, 0, &d_states[idx]);

        // Draw the value -1 o +1 -> draw a random number in [0,1] and then select
        // -1 if it is < 0.5 or +1 otherwise
        float r = curand_uniform(&d_states[idx]);
        d_lattice[idx] = (r < 0.5f) ? -1 : 1;
    }
}



int main(){

    // Fix the random seed for replicability
    srand(RANDOM_SEED);

    // Define the lattice linear size
    int L = 32; 

    // Memory size
    size_t lattice_mem_size = L * L * sizeof(int);
    size_t states_mem_size = L * L * sizeof(curandState);

    // Allocate the memory for lattice on the cpu
    int *h_lattice = (int *)malloc(lattice_mem_size);
    if (lattice == NULL) return 1;

    // Allocate the memory for the lattice on the gpu
    float *d_lattice; 
    curandState *d_rnd_state;
    cudaMalloc((void**) &d_lattice, lattice_mem_size);

    // Copy the lattice from host to device

    // Initialize the "hot" lattice on the host (random initialization)
    initialize_random_lattice(h_lattice, L);
    write_lattice_pgm("hot_lattice.pgm", h_lattice, L, 10, 255);

    // Initialize the "cold" lattice on the host
    initialize_ordered_lattice(h_lattice, L);
    write_lattice_pgm("cold_lattice.pgm", h_lattice, L, 10, 255);

    // Free the memory
    free(h_lattice);

    // debug
    printf("Immagini PGM generate con successo!\n");
    return 0;
}
