from manim import *
import numpy as np
from PIL import Image

# ==========================================
# PALETTE (3Blue1Brown style)
# ==========================================
#COLOR_SPIN_UP = BLUE_C       # #58C4DD (Spin +1)
COLOR_SPIN_UP = "#7B68EE"
COLOR_SPIN_DOWN = MAROON_B   # #EC92AB (Spin -1)
COLOR_BG_DARK = "#111111"    # Slightly softer dark background than pure black
COLOR_ACCENT = YELLOW        # Highlight key parameters or formulas
COLOR_PARITY_0 = TEAL_B      # Even sites in CUDA checkerboard
COLOR_PARITY_1 = GOLD_B      # Odd sites in CUDA checkerboard

# ==========================================
# TEXT AND HEADERS
# ==========================================
def create_header(title_str, subtitle_str=None, color=BLUE_C):
    """
    Create a uniform header at the top of each slide.
    """

    title = Text(title_str, font_size=40, color=color).to_edge(UP, buff=0.4)
    if subtitle_str:
        subtitle = Text(subtitle_str, font_size=24, color=GREY_B).next_to(title, DOWN, buff=0.15)
        return VGroup(title, subtitle)
    return title

# ==========================================
# ISING LATTICE (Vectorial for small grids)
# ==========================================
def create_vectorial_lattice(state_matrix, side_length=0.4, buff=0.03):
    """
    Convert a 2D NumPy array (+1 / -1) into a VGroup of Manim squares.
    Ideal for small grids (e.g., up to 25x25).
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
    Update the colors of an existing VGroup without recreating it from scratch.
    """

    for idx, val in enumerate(state_matrix.flatten()):
        squares_group[idx].set_fill(COLOR_SPIN_UP if val == 1 else COLOR_SPIN_DOWN)

# ==========================================
# HQ LATTICE (Big grids 100x100+)
# ==========================================
# Precompute RGB values once at module level
UP_RGB = (np.array(color_to_rgb(COLOR_SPIN_UP)) * 255).astype(np.uint8)
DOWN_RGB = (np.array(color_to_rgb(COLOR_SPIN_DOWN)) * 255).astype(np.uint8)

def state_to_rgb(state_matrix: np.ndarray) -> np.ndarray:
    """
    Fast conversion of a 2D spin matrix (+1 / -1) into an (N, N, 3) uint8 RGB array.
    """
    return np.where(state_matrix[..., None] == 1, UP_RGB, DOWN_RGB).astype(np.uint8)

def matrix_to_image(state_matrix: np.ndarray, target_height: float = 4.5) -> ImageMobject:
    """
    Convert a 2D NumPy array (+1 / -1) into an ImageMobject with nearest-neighbor scaling.
    """
    img = ImageMobject(state_to_rgb(state_matrix))
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    img.height = target_height
    return img


# ==========================================
# STANDARD CODE BLOCK
# ==========================================
def create_code_block(code_str, language="python", font_size=18):
    """
    Create a dark-themed code block with window styling.
    """

    return Code(
        code_string=code_str,
        language=language,
        background="window",
        background_config={"stroke_color": GREY_B},
        formatter_style="monokai",
        paragraph_config={"font_size": font_size}
    )

# ==========================================
# GIFs
# ==========================================

def play_gif_animation(scene, gif_path, target_height=4.5, position=ORIGIN, frame_duration=0.05):
    """
    Extract frames from a .gif file and play them smoothly in a Manim scene.
    """
    
    gif = Image.open(gif_path)
    frames = []
    
    # Extract every frame as an RGB numpy array
    try:
        while True:
            frame_rgb = np.array(gif.convert("RGB"))
            frames.append(frame_rgb)
            gif.seek(gif.tell() + 1)
    except EOFError:
        pass

    # Display the first frame
    img_mob = ImageMobject(frames[0])
    img_mob.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    img_mob.height = target_height
    img_mob.move_to(position)
    
    scene.add(img_mob)

    # Update pixel array frame by frame
    for frame in frames[1:]:
        new_img = ImageMobject(frame)
        new_img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        new_img.height = target_height
        new_img.move_to(position)
        
        img_mob.become(new_img)
        scene.wait(frame_duration)

    return img_mob
