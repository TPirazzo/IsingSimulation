# Python version of all the functions needed to run the 2D Ising simulation

import numpy as np


def initialize_2D_lattice(N: int, ordered=False) -> np.ndarray:

    """
    Create a lattice N x N of spin +1/-1.
    """
    # np.in8 is unsigned int => the memory size of the matrix is (1 byte * N^2) in C
    if ordered:
        return np.ones((N, N), dtype=np.int8) # np.in8 is unsigned int  
    else:
        return np.random.choice([-1, 1], size=(N, N)).astype(np.int8) 

def choose_random_site(N: int) -> tuple[int, int]:

    """
    Choose a random site (i, j) in the lattice.
    """

    i = np.random.randint(0, N)
    j = np.random.randint(0, N)
    return i, j

def delta_energy(lattice: np.ndarray, idx: tuple, J=1) -> int:

    """
    Compute the energy change if the spin at (i, j) is flipped.
    """
    
    # Get the size of the lattice and the current spin value
    N, _ = lattice.shape
    spin = lattice[idx]
    
    # Periodic boundary conditions (toroidal)
    neighbors_sum = (
        lattice[(idx[0] + 1) % N, idx[1]] +
        lattice[(idx[0] - 1) % N, idx[1]] +
        lattice[idx[0], (idx[1] + 1) % N] +
        lattice[idx[0], (idx[1] - 1) % N]
    )
    
    # Delta E = 2 * J * spin * sum_of_neighbors 
    # J=1 for simplicity
    return 2 * J * spin * neighbors_sum

def acceptance_criterion(d_E: int, beta: float) -> bool:

    """
    Determine whether to accept the spin flip based on the Metropolis criterion.
    """
    
    if d_E <= 0:
        return True
    else:
        return np.random.rand() < np.exp(-beta * d_E) 

def metropolis_step_cpu(lattice: np.ndarray, beta: float) -> np.ndarray:

    """
    Perform a complete "Monte Carlo Sweep" (N*N flip attempts).
    """

    N, _ = lattice.shape
    
    # Loop over N*N random spin flip attempts
    for _ in range(N * N):

        # Choose a random site (i, j)
        index = choose_random_site(N)
        candidate_spin = lattice[index]
        
        # Compute the energy change if we flip the spin at (i, j)
        delta_E = delta_energy(lattice, index)
        
        # Acceptance criterion
        if acceptance_criterion(delta_E, beta):
            lattice[index] = -candidate_spin # Flip the spin
        else:
            lattice[index] = candidate_spin  # Keep the original spin

    return lattice