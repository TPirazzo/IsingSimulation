from manim import *
from manim_slides import Slide
import numpy as np
from utils import *


class PythonBaselineSlide(Slide):
    def construct(self):
        # Load simulation data from Jupyter Notebook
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

        python_snippet = '''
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
        '''

        code_block = create_code_block(
            code_str=python_snippet,
            language="python",
            font_size=12
        ).next_to(header, DOWN, buff=0.25)

        self.next_slide()
        self.play(Create(code_block))
        self.next_slide()

        # Highlight the inner loop as the performance bottleneck
        loop_line = code_block.code_lines[7]
        bottleneck_box = SurroundingRectangle(loop_line, color=COLOR_ACCENT, buff=0.04)

        bottleneck_note = Text(
            "Interpreted loop: O(N²) per sweep",
            font_size=20,
            color=COLOR_ACCENT
        ).next_to(code_block, DOWN, buff=0.15)

        self.play(Create(bottleneck_box), Write(bottleneck_note))
        self.next_slide()

        # --- TRANSITION TO TWO-COLUMN ALIGNED LAYOUT ---
        # Compute symmetric centers for left and right halves of the screen
        left_col_x = -config.frame_width / 4
        right_col_x = config.frame_width / 4

        # Group code block and highlight box so they scale and move together
        code_group = VGroup(code_block, bottleneck_box)

        self.play(
            FadeOut(header, bottleneck_note),
            code_group.animate
                .scale_to_fit_width(config.frame_width * 0.44)
                .move_to([left_col_x, 0, 0]),
            run_time=1.2
        )

        # --- SLIDE 2: Animate the 64x64 Simulation ---
        lattice_img = matrix_to_image(history[0], target_height=4.2)

        # Build sweep counter using an Integer mobject to avoid LaTeX recompilation inside the loop
        sweep_prefix = MathTex(r"\text{Sweep: }", font_size=28, color=COLOR_ACCENT)
        sweep_num = Integer(0, font_size=28, color=COLOR_ACCENT)
        #sweep_suffix = MathTex(f"  / {sweeps}", font_size=28, color=COLOR_ACCENT)

        sweep_label = VGroup(sweep_prefix, sweep_num).arrange(RIGHT, buff=0.08)
        sweep_label.next_to(lattice_img, UP, buff=0.25)

        # Group image and label, then align vertically with the code block on the left
        sim_group = Group(lattice_img, sweep_label)
        sim_group.move_to([right_col_x, code_group.get_y(), 0])

        self.play(FadeIn(sim_group))
        self.next_slide()

        # Fast playback loop: update pixel array and integer value in-place
        for idx, frame in enumerate(history[1:], start=1):
            current_sweep = idx * save_every

            sweep_num.set_value(current_sweep)
            lattice_img.pixel_array[:, :, :3] = state_to_rgb(frame)

            self.wait(0.1)

        # Show final execution time badge below the lattice
        time_badge = Text(
            f"Total CPU Time (Python): {elapsed_time:.2f} s",
            font_size=22,
            color=COLOR_SPIN_DOWN,
            weight=BOLD
        ).next_to(lattice_img, DOWN, buff=0.25)

        self.play(FadeIn(time_badge, shift=UP * 0.1))
        self.next_slide()