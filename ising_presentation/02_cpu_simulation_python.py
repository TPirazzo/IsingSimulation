from manim import *
from manim_slides import Slide
import numpy as np
from utils import *


class PythonBaselineSlide(Slide):
    def construct(self):

        # Load simulation data from Jupyter Notebook
        data = np.load("data/python_sim_64.npz")
        history = data["history"]
        obs_data = np.load("data/python_sim_64_obs.npz")
        energies = obs_data["energies"]
        magnetizations = obs_data["magnetizations"]
        N = int(data["N"])
        beta = float(data["beta"])
        sweeps = int(data["sweeps"])
        obs_sweeps = int(obs_data["sweeps"])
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

        # Dissolve all
        self.play(FadeOut(*self.mobjects))

       # 1. Calcola l'asse X esatto in base alla lunghezza reale dell'array 'energies'
        # (Funziona sia se hai salvato ogni sweep, sia se hai salvato ogni 'save_every' sweep)
        x_vals = np.linspace(0, sweeps, len(energies))

        # 2. Calcola i limiti Y automaticamente con un piccolo margine (padding)
        y_min = float(np.min(energies)) - 0.1
        y_max = float(np.max(energies)) + 0.1
        y_step = round((y_max - y_min) / 4, 2) or 0.5

        # 3. Crea gli assi SENZA frecce a punta (include_ticks=True, tips=False)
        ax_energy = Axes(
            x_range=[0, sweeps, max(1, sweeps // 5)],
            y_range=[y_min, y_max, y_step],
            x_length=5.5,
            y_length=3.2,
            tips=False,  # <--- ELIMINA LE FRECCE ENORMI!
            axis_config={
                "include_numbers": True,
                "font_size": 18,
                "stroke_width": 2,
                "color": GREY_B,
            },
            x_axis_config={"decimal_number_config": {"num_decimal_places": 0}},
            y_axis_config={"decimal_number_config": {"num_decimal_places": 2}},
        )

        # Set the right position for the x-axis
        ax_energy.x_axis.shift(DOWN * (ax_energy.c2p(0, 0)[1] - ax_energy.c2p(0, y_min)[1]))

        x_label = ax_energy.get_x_axis_label(Text("Sweeps", font_size=18), edge=DOWN, direction=DOWN, buff=0.2)
        y_label = ax_energy.get_y_axis_label(Text("E / N²", font_size=18), edge=LEFT, direction=LEFT, buff=0.2)

        # 4. Disegna la curva usando plot_line_graph
        energy_curve = ax_energy.plot_line_graph(
            x_values=x_vals,
            y_values=energies,
            line_color=COLOR_SPIN_UP,
            add_vertex_dots=False,
            stroke_width=2.5
        )

        # Raggruppa tutto e mostra
        energy_plot = VGroup(ax_energy, x_label, y_label, energy_curve)
        self.play(Create(ax_energy), Write(x_label), Write(y_label))
        self.play(Create(energy_curve), run_time=1.5)

        self.next_slide()

class Graph(Slide):
    def construct(self):

        # Load the image
        graph = ImageMobject("images/obs_manim.png")
        
        # Scale the image
        graph.scale(0.8)  # grafico.set_height(5)
        
        # Mostra l'immagine con un'animazione
        self.play(FadeIn(graph))
        self.wait(2)