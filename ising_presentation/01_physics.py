from manim import *
from manim_slides import Slide
import numpy as np
from utils import *


class Intro(Slide):
    def construct(self):
        # --- SLIDE 1: Title and N x N Lattice ---
        header = create_header(
            title_str="2D Ising Model Simulation",
            subtitle_str="Statistical Mechanics on a Discrete Lattice",
            color=COLOR_SPIN_UP
        )
        self.play(Write(header))

        # 5x5 sample grid with spin labels (+1 / -1)
        N = 5
        np.random.seed(42)
        sample_state = np.random.choice([-1, 1], size=(N, N))
        lattice = create_vectorial_lattice(sample_state, side_length=0.55, buff=0.05).shift(LEFT * 3.2 + DOWN * 0.4)

        # Add +1 and -1 symbols inside each cell for clarity
        spin_labels = VGroup()
        for idx, val in enumerate(sample_state.flatten()):
            txt = MathTex("+1" if val == 1 else "-1", font_size=20, color=WHITE)
            txt.move_to(lattice[idx].get_center())
            spin_labels.add(txt)

        lattice_group = VGroup(lattice, spin_labels)

        # Key concepts on the right
        bullets = VGroup(
            Tex(r"$\bullet$ Square lattice $N \times N$ (magnetic sites)", font_size=28),
            Tex(r"$\bullet$ Spin variable: $\sigma_i \in \{+1 \text{ (up)}, -1 \text{ (down)}\}$", font_size=28),
            Tex(r"$\bullet$ Short-range interaction (4 nearest neighbors)", font_size=28),
            Tex(r"$\bullet$ \textbf{Periodic Boundary Conditions (PBC)}", font_size=28, color=COLOR_ACCENT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).next_to(lattice_group, RIGHT, buff=0.8)

        self.play(FadeIn(lattice_group))
        for bullet in bullets:
            self.play(FadeIn(bullet, shift=LEFT * 0.2), run_time=0.6)
            self.next_slide()
        self.next_slide()

        # --- SLIDE 2: Highlight PBC (Opposite borders wrap around) ---
        pbc_arrows = VGroup(
            CurvedArrow(lattice[2].get_top(), lattice[22].get_bottom(), angle=-0.6, color=COLOR_ACCENT),
            CurvedArrow(lattice[10].get_left(), lattice[14].get_right(), angle=-0.6, color=COLOR_ACCENT)
        )
        pbc_note = Text("Opposite borders wrap around", font_size=22, color=COLOR_ACCENT).next_to(lattice_group, DOWN, buff=0.3)

        self.play(Create(pbc_arrows), Write(pbc_note))
        self.next_slide()

        # --- SLIDE 3: Hamiltonian and zero external field (h_i = 0) ---
        self.play(
            FadeOut(lattice_group), FadeOut(bullets),
            FadeOut(pbc_arrows), FadeOut(pbc_note)
        )

        ham_full = MathTex(
            r"H = -J \sum_{\langle i, j \rangle} \sigma_i \sigma_j - h_i \sum_i \sigma_i",
            font_size=50
        ).shift(UP * 0.6)
        ham_full.set_color_by_tex("J", COLOR_ACCENT)
        ham_full.set_color_by_tex("h_i", RED_B)

        ham_legend = VGroup(
            MathTex(r"J: \text{Coupling constant}", font_size=28, color=COLOR_ACCENT),
            MathTex(r"\langle i, j \rangle: \text{Sum over 4 nearest neighbors}", font_size=28, color=COLOR_SPIN_UP),
            MathTex(r"h_i = 0 \ \forall i \text{ (No external magnetic field)}", font_size=28, color=RED_B)
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).next_to(ham_full, DOWN, buff=0.6)

        self.play(Write(ham_full))
        for item in ham_legend:
            self.play(FadeIn(item), run_time=0.5)
        self.next_slide()

        # Smooth transition to the reduced Hamiltonian
        ham_reduced = MathTex(
            r"H = -J \sum_{\langle i, j \rangle} \sigma_i \sigma_j",
            font_size=56
        ).move_to(ham_full.get_center())
        ham_reduced.set_color_by_tex("J", COLOR_ACCENT)

        self.play(TransformMatchingTex(ham_full, ham_reduced))
        self.next_slide()


class PhysicsNeighborsSlide(Slide):
    def construct(self):
        header = create_header(
            title_str="Metropolis-Hastings Algorithm",
            subtitle_str="Local Energy Variation & Acceptance Criterion",
            color=COLOR_SPIN_UP
        )
        self.play(Write(header))

        # --- SLIDE 1: 7x7 Grid and random site selection (i, j) ---
        N = 7
        np.random.seed(12)
        state = np.random.choice([-1, 1], size=(N, N))
        # Set a known configuration at center (3,3) and its 4 neighbors for a clear calculation:
        # Center = +1; Neighbors: Top=+1, Bottom=+1, Left=+1, Right=-1 -> Sum = +2
        state[3, 3] = 1
        state[2, 3] = 1   # Top
        state[4, 3] = 1   # Bottom
        state[3, 2] = 1   # Left
        state[3, 4] = -1  # Right

        grid = create_vectorial_lattice(state, side_length=0.52, buff=0.04).shift(LEFT * 3.5 + DOWN * 0.4)
        self.play(FadeIn(grid))

        # Flattened indices for the 7x7 grid
        idx_center = 3 * N + 3
        idx_neighbors = [2 * N + 3, 4 * N + 3, 3 * N + 2, 3 * N + 4]

        # Step 1: Random site selection (i, j)
        step1_txt = Tex(r"\textbf{1. Pick random site } $(i, j)$", font_size=28, color=COLOR_ACCENT)
        step1_txt.to_edge(RIGHT, buff=1.2).shift(UP * 1.6)

        center_box = SurroundingRectangle(grid[idx_center], color=COLOR_ACCENT, buff=0.03, stroke_width=4)
        self.play(Write(step1_txt), Create(center_box))
        self.next_slide()

        # --- SLIDE 2: Zoom in on the 4 nearest neighbors and compute Delta E ---
        # Dim all other sites except the center and its 4 neighbors
        fade_anims = [
            grid[idx].animate.set_opacity(0.15)
            for idx in range(N * N)
            if idx != idx_center and idx not in idx_neighbors
        ]

        neighbor_boxes = VGroup(*[
            SurroundingRectangle(grid[idx], color=TEAL_B, buff=0.02, stroke_width=3)
            for idx in idx_neighbors
        ])

        # Create an enlarged zoom view near the center
        zoom_group = VGroup()
        positions = [ORIGIN, UP * 1.1, DOWN * 1.1, LEFT * 1.1, RIGHT * 1.1]
        zoom_indices = [idx_center] + idx_neighbors
        zoom_vals = ["+1", "+1", "+1", "+1", "-1"]

        for pos, idx, val_str in zip(positions, zoom_indices, zoom_vals):
            sq = grid[idx].copy().set_opacity(0.95).scale(1.8).move_to(pos)
            sq.set_stroke(COLOR_ACCENT if idx == idx_center else TEAL_B, width=3)
            lbl = MathTex(val_str, font_size=30, color=WHITE).move_to(pos)
            zoom_group.add(VGroup(sq, lbl))

        zoom_group.shift(LEFT * 0.3 + DOWN * 0.5)

        step2_txt = Tex(r"\textbf{2. Compute } $\Delta E$ \textbf{ in } $\mathcal{O}(1)$", font_size=28, color=TEAL_B)
        step2_txt.next_to(step1_txt, DOWN, aligned_edge=LEFT, buff=0.35)

        self.play(
            *fade_anims,
            Create(neighbor_boxes),
            Write(step2_txt)
        )
        self.play(TransformFromCopy(VGroup(grid[idx_center], *[grid[i] for i in idx_neighbors]), zoom_group))
        self.next_slide()

        # Formula and numerical substitution for Delta E on the right
        formula_dE = MathTex(
            r"\Delta E = 2J \sigma_{i,j} \sum_{\text{neigh}} \sigma_{\text{neigh}}",
            font_size=32
        ).next_to(step2_txt, DOWN, aligned_edge=LEFT, buff=0.3)

        calc_dE = MathTex(
            r"\Delta E = 2J (+1)(1 + 1 + 1 - 1) = +4J > 0",
            font_size=28, color=COLOR_ACCENT
        ).next_to(formula_dE, DOWN, aligned_edge=LEFT, buff=0.25)

        self.play(Write(formula_dE))
        self.play(FadeIn(calc_dE, shift=UP * 0.1))
        self.next_slide()

        # --- SLIDE 3: Acceptance Criterion and Monte Carlo Sweep (MCS) ---
        self.play(FadeOut(grid), FadeOut(center_box), FadeOut(neighbor_boxes))
        self.play(zoom_group.animate.to_edge(LEFT, buff=1.0))

        step3_txt = Tex(r"\textbf{3. Acceptance Criterion} ($\beta = \frac{1}{k_B T}$)", font_size=28, color=COLOR_SPIN_UP)
        step3_txt.next_to(calc_dE, DOWN, aligned_edge=LEFT, buff=0.4)

        rules = VGroup(
            MathTex(r"\bullet \ \Delta E \le 0 \Rightarrow \text{Accept immediately } (P = 1)", font_size=26, color=GREEN_C),
            MathTex(r"\bullet \ \Delta E > 0 \Rightarrow \text{Accept if } r < e^{-\beta \Delta E}, \ r \sim \mathcal{U}(0,1)", font_size=26, color=MAROON_B),
            Tex(r"\textbf{4. Monte Carlo Sweep (MCS):} Repeat $N \times N$ times", font_size=26, color=WHITE)
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).next_to(step3_txt, DOWN, aligned_edge=LEFT, buff=0.25)

        self.play(Write(step3_txt))
        for rule in rules:
            self.play(FadeIn(rule, shift=LEFT * 0.2), run_time=0.6)

        # Simulate the spin flip on the central site in the zoom view
        center_sq, center_lbl = zoom_group[0]
        new_lbl = MathTex("-1", font_size=30, color=WHITE).move_to(center_sq.get_center())
        self.play(
            center_sq.animate.set_fill(COLOR_SPIN_DOWN),
            Transform(center_lbl, new_lbl)
        )
        self.next_slide()
