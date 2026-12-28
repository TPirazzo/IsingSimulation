from manim import *
import numpy as np

# ==========================================
# PALETTE (3Blue1Brown style)
# ==========================================
COLOR_SPIN_UP = BLUE_C       # #58C4DD (Spin +1)
COLOR_SPIN_DOWN = MAROON_B   # #EC92AB (Spin -1)
COLOR_BG_DARK = "#111111"    # Sfondo alternativo leggermente più morbido del nero puro
COLOR_ACCENT = YELLOW        # Per evidenziare parametri chiave o formule
COLOR_PARITY_0 = TEAL_B      # Siti pari nella scacchiera CUDA
COLOR_PARITY_1 = GOLD_B      # Siti dispari nella scacchiera CUDA

# ==========================================
# TEXT AND HEADERS
# ==========================================
def create_header(title_str, subtitle_str=None, colore=BLUE_C):
    """
    Create a uniform header on the top of each slide.
    """

    title = Text(title_str, font_size=40, color=colore).to_edge(UP, buff=0.4)
    if subtitle_str:
        subtitle = Text(subtitle_str, font_size=24, color=GREY_B).next_to(title, DOWN, buff=0.15)
        return VGroup(title, subtitle)
    return title

# ==========================================
# ISING lATTICE 
# ==========================================
def create_vectorial_lattice(state_matrix, side_length=0.4, buff=0.03):
    """
    Convert a 2D Numpy array (+1 / -1) in a VGroup of Manim squares.
    Ideal for small grids (ex. 25x25).
    """

    N = state_matrix.shape[0]
    squares = VGroup()
    for i in range(N):
        for j in range(N):
            sq = Square(side_length=side_length, stroke_width=0.5, stroke_color=BLACK)
            color = COLOR_SPIN_UP if state_matrix[i, j] == 1 else COLOR_SPIN_DOWN
            sq.set_fill(color, opacity=0.9)
            squares.add(sq)
    squares.arrange_in_grid(rows=N, cols=N, buff=buff)
    return squares

def update_vectorial_lattice(squares_group, state_matrix):
    """
    Update the colors of an existing VGroup without ricreate it from scratch.
    """
    for idx, val in enumerate(state_matrix.flatten()):
        squares_group[idx].set_fill(COLOR_SPIN_UP if val == 1 else COLOR_SPIN_DOWN)

# ==========================================
# HQ LATTICE (BIG GRIDS 100x100+)
# ==========================================
def big_lattice(state_matrix, altezza_target=4.5):
    """
    Convert a Numpy 2D array (+1 / -1) in an ultra-fast ImageMobject.
    Ideal to show real results of the CUDA simulation (ex. 256x256 o 512x512).
    """

    N = state_matrix.shape[0]
    rgb_array = np.zeros((N, N, 3), dtype=np.uint8)
    
    # Convert exadecimal colors in Manim in RGB tuple (0-255)
    up_rgb = (np.array(color_to_rgb(COLOR_SPIN_UP)) * 255).astype(np.uint8)
    down_rgb = (np.array(color_to_rgb(COLOR_SPIN_DOWN)) * 255).astype(np.uint8)
    
    rgb_array[state_matrix == 1] = up_rgb
    rgb_array[state_matrix == -1] = down_rgb
    
    img = ImageMobject(rgb_array)
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"]) # Pixel without blur effect
    img.height = altezza_target
    return img

# ==========================================
# STD CODE BLOCK
# ==========================================
def create_code_block(code_str, language="python", font_size=18):
    """Create a block of code with a dark theme"""

    return Code(
        code_string=code_str,
        language=language,
        background="window",
        background_config={"stroke_color": GREY_B},
        formatter_style="monokai",
        paragraph_config={"font_size": font_size}
    )