// cuda kernel for the lattice initialization

#include <stdio.h>
#include <stdlib.h>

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

int main(){

    // Fix the random seed for replicability
    srand(RANDOM_SEED);

    // Define the lattice linear size
    int L = 32; 

    // Allocate the memory
    int *lattice = (int *)malloc(L * L * sizeof(int));
    if (lattice == NULL) return 1;

    // Initialize the "hot" lattice (random initialization)
    initialize_random_lattice(lattice, L);
    write_lattice_pgm("hot_lattice.pgm", lattice, L, 10, 255);

    // Initialize the "cold" lattice 
    initialize_ordered_lattice(lattice, L);
    write_lattice_pgm("cold_lattice.pgm", lattice, L, 10, 255);

    // Free the memory
    free(lattice);

    // debug
    printf("Immagini PGM generate con successo!\n");
    return 0;
}
