from manim import *
from manim_slides import Slide
import numpy as np
from utils import *

class PythonBaselineSlide(Slide):
    def construct(self):

        # Load data saved from Jupyter Notebook
        data = np.load("data/python_sim_64.npz")
        history = data["history"]
        N = int(data["N"])
        beta = float(data["beta"])
        sweeps = int(data["sweeps"])
        save_every = int(data["save_every"])
        elapsed_time = float(data["elapsed_time"])

        # --- SLIDE 1: Header & Python Code ---
        header = create_header(
            title_str="CPU Baseline: Pure Python",
            subtitle_str=f"Sequential Metropolis-Hastings (N = {N}×{N}, β = {beta})",
            color=COLOR_SPIN_UP
        )
        self.play(Write(header))

        python_snippet = '''def metropolis_step_cpu(lattice: np.ndarray, beta: float) -> np.ndarray:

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

    return lattice'''

        code_block = create_code_block(
            code_str=python_snippet,
            language="python",
            font_size=16
        ).to_edge(LEFT, buff=0.5).shift(DOWN * 0.3)

        self.play(Create(code_block))
        self.next_slide()

        # Highlight the inner loop (line 3 -> index 2) as the bottleneck
        loop_line = code_block.code_lines[2]
        bottleneck_box = SurroundingRectangle(loop_line, color=COLOR_SPIN_DOWN, buff=0.04)
        bottleneck_note = Text("Interpreted loop: O(N²) per sweep", font_size=20, color=COLOR_SPIN_DOWN)
        bottleneck_note.next_to(code_block, DOWN, buff=0.25)

        self.play(Create(bottleneck_box), Write(bottleneck_note))
        self.next_slide()

        # --- SLIDE 2: Animate the 64x64 Simulation from Notebook ---
        lattice_img = matrix_to_image(history[0], target_height=4.2).to_edge(RIGHT, buff=1.0).shift(DOWN * 0.2)
        
        sweep_label = MathTex(r"\text{Sweep: } 0 / " + str(sweeps), font_size=28, color=COLOR_ACCENT)
        sweep_label.next_to(lattice_img, UP, buff=0.2)

        self.play(FadeIn(lattice_img), Write(sweep_label))
        self.next_slide()

        # Play through the recorded frames
        for idx, frame in enumerate(history[1:], start=1):
            current_sweep = idx * save_every
            new_img = matrix_to_image(frame, target_height=4.2).move_to(lattice_img.get_center())
            new_label = MathTex(f"\\text{{Sweep: }} {current_sweep} / {sweeps}", font_size=28, color=COLOR_ACCENT)
            new_label.move_to(sweep_label.get_center())

            lattice_img.become(new_img)
            sweep_label.become(new_label)
            self.wait(0.1)

        # Show final execution time as transition to C++
        time_badge = Text(
            f"Total CPU Time (Python): {elapsed_time:.2f} s",
            font_size=24, color=COLOR_SPIN_DOWN, weight=BOLD
        ).next_to(lattice_img, DOWN, buff=0.25)

        self.play(FadeIn(time_badge, shift=UP * 0.1))
        self.next_slide()