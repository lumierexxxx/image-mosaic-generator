"""Loop-based baseline used for Lab 8 profiling.

This is the loop version from the Lab 1 Step 6 comparison, extended so the
whole mosaic pipeline (not only the grid-colour step) runs through Python
loops. It follows the same steps as Lab 1's ``run_pipeline``:

1. ``preprocess``      - Lab 1 code, unchanged (LANCZOS resize + centre crop)
2. ``compute_loop``    - Lab 1 Step 6 loop code, unchanged
3. ``generate``        - Lab 1 tile generator, unchanged (called per request,
                         exactly like Lab 1 did)
4. ``match_tiles_loop``- for every cell, scan every tile and keep the closest
5. ``assemble_loop``   - paste the chosen tile into each cell

Nothing here is deliberately slowed down: no sleeps, no repeated work beyond
what Lab 1 already did. The only change from Lab 1 is that steps 4 and 5 use
plain loops instead of ``cKDTree``, which is what "loop-based tile matching"
means in the Lab 8 baseline guidance.
"""

import numpy as np
from PIL import Image

from baseline.lab1_mosaic_core import compute_loop, generate, preprocess


def match_tiles_loop(grid_colors: np.ndarray, tiles: dict) -> list:
    """Find the nearest tile colour for every grid cell with nested loops.

    Parameters
    ----------
    grid_colors : np.ndarray
        Array of shape (grid, grid, 3) with each cell's mean colour.
    tiles : dict
        Mapping ``(r, g, b) -> tile array`` as returned by ``generate``.

    Returns
    -------
    list of list of tuple
        ``choice[i][j]`` is the key of the tile picked for cell (i, j).
    """
    keys = list(tiles.keys())
    grid_h, grid_w, _ = grid_colors.shape
    choice = []
    for i in range(grid_h):
        row = []
        for j in range(grid_w):
            r, g, b = (float(v) for v in grid_colors[i, j])
            best_key, best_dist = None, float("inf")
            for key in keys:
                dr, dg, db = r - key[0], g - key[1], b - key[2]
                dist = dr * dr + dg * dg + db * db
                if dist < best_dist:
                    best_key, best_dist = key, dist
            row.append(best_key)
        choice.append(row)
    return choice


def assemble_loop(choice: list, tiles: dict, tile_px: int) -> np.ndarray:
    """Paste the chosen tiles into the output canvas one cell at a time.

    Parameters
    ----------
    choice : list of list of tuple
        Output of ``match_tiles_loop``.
    tiles : dict
        Mapping ``(r, g, b) -> tile array``.
    tile_px : int
        Side length of each tile in pixels.

    Returns
    -------
    np.ndarray
        Mosaic of shape (grid_h * tile_px, grid_w * tile_px, 3), uint8.
    """
    grid_h, grid_w = len(choice), len(choice[0])
    mosaic = np.zeros((grid_h * tile_px, grid_w * tile_px, 3), dtype=np.uint8)
    for i in range(grid_h):
        for j in range(grid_w):
            mosaic[i * tile_px:(i + 1) * tile_px,
                   j * tile_px:(j + 1) * tile_px] = tiles[choice[i][j]]
    return mosaic


def baseline_mosaic(pil_image: Image.Image, grid_size: int, tile_style: str = "cross",
                    levels: int = 6, return_choice: bool = False):
    """Run the full loop-based pipeline.

    The cell size is ``image_side // grid_size`` so the mosaic has the same
    side length as the (square) input, which lets us compare it pixel by
    pixel with the Lab 8 output.

    Parameters
    ----------
    pil_image : PIL.Image.Image
        Input image (any mode, any size).
    grid_size : int
        Number of cells across and down.
    tile_style : str
        One of ``"solid"``, ``"gradient"``, ``"cross"``.
    levels : int
        Colour levels per channel for the generated tile set (6 -> 216 tiles).
    return_choice : bool
        If True also return the per-cell tile keys.

    Returns
    -------
    np.ndarray or (np.ndarray, list)
        The mosaic, plus the tile choice when ``return_choice`` is True.
    """
    side = min(pil_image.size)
    cell_px = max(1, side // grid_size)
    img_array = preprocess(pil_image, grid_size, cell_px)
    grid_colors = compute_loop(img_array, grid_size)
    tiles = generate(tile_style, levels=levels, tile_px=cell_px)
    choice = match_tiles_loop(grid_colors, tiles)
    mosaic = assemble_loop(choice, tiles, cell_px)
    if return_choice:
        return mosaic, choice
    return mosaic


def lab1_vectorized_mosaic(pil_image: Image.Image, grid_size: int, tile_style: str = "cross",
                           levels: int = 6) -> np.ndarray:
    """Lab 1's vectorized pipeline (without metrics), for comparison only.

    Same steps as Lab 1 ``run_pipeline`` minus the MSE/SSIM and grid
    overlay, with the cell size chosen the same way as ``baseline_mosaic``.
    """
    from baseline.lab1_mosaic_core import build_mosaic, compute_vectorized

    side = min(pil_image.size)
    cell_px = max(1, side // grid_size)
    img_array = preprocess(pil_image, grid_size, cell_px)
    grid_colors = compute_vectorized(img_array, grid_size)
    tiles = generate(tile_style, levels=levels, tile_px=cell_px)
    return build_mosaic(grid_colors, tiles, cell_px)
