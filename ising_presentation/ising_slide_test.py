from manim import *
from manim_slides import Slide
import numpy as np
from utils import *


class Ising2DPresentation(Slide):
    def construct(self):
        # --- SLIDE 1: Physics of the system ---
        title = create_header("Modello di Ising 2D", colore=COLOR_SPIN_UP)
        hamiltonian = MathTex(
            r"H = -J \sum_{\langle i, j \rangle} s_i s_j - h \sum_i s_i",
            font_size=52
        )
        # Colors from utils.py
        hamiltonian.set_color_by_tex("J", COLOR_ACCENT)
        hamiltonian.set_color_by_tex("s_i", COLOR_SPIN_UP)

        self.play(Write(title), Write(hamiltonian))
        self.next_slide()

        # Move the hamiltonian on the left upper corner
        self.play(
            FadeOut(title),
            hamiltonian.animate.scale(0.6).to_corner(UL)
        )

        # --- SLIDE 2: Grid and Metropolis simulation ---
        N = 15  # Lattice dimension
        T = 2.27  # Near the critical value (Tc ≈ 2.269)
        grid_state = np.random.choice([-1, 1], size=(N, N))

        # Use helper from utils.py
        squares = create_vectorial_lattice(grid_state, side_length=0.35, buff=0.02).shift(RIGHT * 1.5)
        
        label_T = MathTex(f"T = {T} \\approx T_c", color=COLOR_ACCENT).next_to(squares, UP)
        self.play(FadeIn(squares), Write(label_T))
        self.next_slide()

        # Function for a single Monte Carlo step (sweep)
        def metropolis_sweep(state, temp):
            for _ in range(N * N):
                i, j = np.random.randint(0, N, size=2)
                s = state[i, j]
                # PBC
                neighbors = (
                    state[(i+1)%N, j] + state[(i-1)%N, j] +
                    state[i, (j+1)%N] + state[i, (j-1)%N]
                )
                dE = 2 * s * neighbors
                if dE < 0 or np.random.rand() < np.exp(-dE / temp):
                    state[i, j] = -s
            return state

        # Animate 25 consecutive steps
        for _ in range(25):
            grid_state = metropolis_sweep(grid_state, T)
            # Use helper from utils.py
            update_vectorial_lattice(squares, grid_state)
            self.wait(0.08)  # Control the presentation's framerate

        self.next_slide()


class IsingCudaSlide(Slide):
    def construct(self):
        # --- STEP 1: Header & Checkerboard concept ---
        header = create_header(
            title_str="Parallelizzazione su GPU (CUDA)",
            subtitle_str="Decomposizione a Scacchiera (Checkerboard)",
            colore=GREEN_C
        )
        
        self.play(Write(header))
        self.next_slide()

        # Creiamo una griglia 6x6 per mostrare chiaramente la parità (i + j) % 2
        N = 6
        grid = VGroup()
        pari_group = VGroup()
        dispari_group = VGroup()

        for i in range(N):
            for j in range(N):
                sq = Square(side_length=0.65, stroke_width=1.5, stroke_color=WHITE)
                sq.set_fill(BLUE_E, opacity=0.4)
                grid.add(sq)
                if (i + j) % 2 == 0:
                    pari_group.add(sq)
                else:
                    dispari_group.add(sq)

        grid.arrange_in_grid(rows=N, cols=N, buff=0.05).shift(LEFT * 3 + DOWN * 0.4)
        self.play(Create(grid))
        self.next_slide()

        # --- STEP 2: Colorazione a scacchiera e aggancio con i Thread CUDA ---
        legend_even = Text("Step 1: Thread su siti Pari (i+j pari)", font_size=24, color=COLOR_PARITY_0)
        legend_odd = Text("Step 2: Thread su siti Dispari (i+j dispari)", font_size=24, color=COLOR_PARITY_1)
        legenda = VGroup(legend_even, legend_odd).arrange(DOWN, aligned_edge=LEFT).next_to(grid, DOWN, buff=0.4)

        # Illumina i siti pari
        self.play(
            pari_group.animate.set_fill(COLOR_PARITY_0, opacity=0.85),
            Write(legend_even)
        )
        self.next_slide()

        # Illumina i siti dispari
        self.play(
            dispari_group.animate.set_fill(COLOR_PARITY_1, opacity=0.85),
            Write(legend_odd)
        )
        self.next_slide()

        # --- STEP 3: Kernel CUDA a destra ---
        codice_cuda = '''__global__ void metropolis_kernel(
    int* grid, float* rand_vals, int N, float T, int offset) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int i = idx / N;
    int j = idx % N;

    if ((i + j) % 2 != offset) return; // Filtro scacchiera

    int s = grid[i * N + j];
    int nb = grid[((i+1)%N)*N + j] + grid[((i-1+N)%N)*N + j]
           + grid[i*N + (j+1)%N]   + grid[i*N + (j-1+N)%N];

    int dE = 2 * s * nb;
    if (dE < 0 || rand_vals[idx] < expf(-dE / T)) {
        grid[i * N + j] = -s;
    }
}'''

        # Use helper from utils.py
        blocco_cuda = create_code_block(
            code_str=codice_cuda,
            language="cpp",
            font_size=15
        ).to_edge(RIGHT, buff=0.4).shift(DOWN * 0.3)

        self.play(FadeIn(blocco_cuda, shift=LEFT * 0.3))
        self.next_slide()

        # Evidenzia la riga del filtro scacchiera (riga 8 -> indice 7)
        riga_offset = blocco_cuda.code_lines[7]
        box_offset = SurroundingRectangle(riga_offset, color=COLOR_ACCENT, buff=0.04)
        self.play(Create(box_offset))
        self.next_slide()

        # Simula l'esecuzione parallela: prima flash sui pari, poi sui dispari
        self.play(
            Indicate(pari_group, color=WHITE, scale_factor=1.08),
            run_time=0.8
        )
        self.play(
            Indicate(dispari_group, color=WHITE, scale_factor=1.08),
            run_time=0.8
        )
        self.next_slide()