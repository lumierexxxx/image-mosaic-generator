"""Image loading, preprocessing and grid division."""

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
from PIL import Image, UnidentifiedImageError

from . import config

ImageInput = Union[str, Path, Image.Image, np.ndarray]


def load_image(source: ImageInput) -> Image.Image:
    """Return ``source`` as an RGB PIL image.

    Parameters
    ----------
    source : str, Path, PIL.Image.Image or np.ndarray
        A file path, an already-open PIL image, or an (H, W) / (H, W, 3|4)
        array.

    Returns
    -------
    PIL.Image.Image
        Image in RGB mode (grayscale and RGBA are converted).

    Raises
    ------
    FileNotFoundError
        If a path is given and does not exist.
    ValueError
        If the file cannot be decoded or the array has an unusable shape.
    """
    if isinstance(source, Image.Image):
        img = source
    elif isinstance(source, np.ndarray):
        if source.ndim not in (2, 3) or (source.ndim == 3 and source.shape[2] not in (1, 3, 4)):
            raise ValueError(f"Expected an (H, W) or (H, W, 3/4) array, got shape {source.shape}")
        arr = source[..., 0] if source.ndim == 3 and source.shape[2] == 1 else source
        img = Image.fromarray(arr.astype(np.uint8))
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        try:
            img = Image.open(path)
            img.load()
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Could not read image {path}: {exc}") from exc
    return img if img.mode == "RGB" else img.convert("RGB")


def validate_grid_size(grid_size: Union[int, Tuple[int, int]]) -> Tuple[int, int]:
    """Normalise ``grid_size`` to ``(rows, cols)`` and check its range.

    Parameters
    ----------
    grid_size : int or (int, int)
        Cells across and down. An int means a square grid.

    Returns
    -------
    (int, int)
        ``(rows, cols)``.

    Raises
    ------
    ValueError
        If either value is outside ``[MIN_GRID_SIZE, MAX_GRID_SIZE]``.
    """
    if isinstance(grid_size, (int, np.integer)):
        rows = cols = int(grid_size)
    else:
        try:
            rows, cols = (int(v) for v in grid_size)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"grid_size must be an int or (rows, cols), got {grid_size!r}") from exc
    for name, value in (("rows", rows), ("cols", cols)):
        if not config.MIN_GRID_SIZE <= value <= config.MAX_GRID_SIZE:
            raise ValueError(
                f"grid {name} must be between {config.MIN_GRID_SIZE} and "
                f"{config.MAX_GRID_SIZE}, got {value}"
            )
    return rows, cols


def preprocess(source: ImageInput, grid_size: Union[int, Tuple[int, int]],
               target_size: Optional[int] = None) -> np.ndarray:
    """Centre-crop to a square, resize once, and trim to a multiple of the grid.

    The image is resized at most once. If it is already the right size no
    resampling happens at all. Downscaling uses ``reducing_gap`` so Pillow
    first shrinks by an integer factor (cheap box filter) before the final
    bilinear pass.

    Parameters
    ----------
    source : str, Path, PIL.Image.Image or np.ndarray
        Input image.
    grid_size : int or (int, int)
        Cells across and down.
    target_size : int, optional
        Side length of the square output. Defaults to the shorter side of the
        input, rounded down to a multiple of the grid.

    Returns
    -------
    np.ndarray
        ``uint8`` RGB array whose height and width are exact multiples of
        the grid rows and cols.

    Raises
    ------
    ValueError
        If the image is too small for the grid or ``target_size`` is out of
        range.
    """
    rows, cols = validate_grid_size(grid_size)
    img = load_image(source)
    w, h = img.size
    side = min(w, h)
    if target_size is None:
        target_size = side
    target_size = int(target_size)
    if not config.MIN_IMAGE_SIZE // 4 <= target_size <= config.MAX_IMAGE_SIZE:
        raise ValueError(
            f"target_size must be between {config.MIN_IMAGE_SIZE // 4} and "
            f"{config.MAX_IMAGE_SIZE}, got {target_size}"
        )

    out_h = (target_size // rows) * rows
    out_w = (target_size // cols) * cols
    if out_h == 0 or out_w == 0:
        raise ValueError(f"Image of {w}x{h} px is too small for a {rows}x{cols} grid")

    left, top = (w - side) // 2, (h - side) // 2
    if (w, h) != (side, side):
        img = img.crop((left, top, left + side, top + side))
    if side != target_size:
        img = img.resize((target_size, target_size), Image.BILINEAR, reducing_gap=2.0)

    arr = np.asarray(img, dtype=np.uint8)
    # Trim the few leftover pixels so the reshape trick in split_into_cells works.
    oy, ox = (target_size - out_h) // 2, (target_size - out_w) // 2
    return arr[oy:oy + out_h, ox:ox + out_w]


def split_into_cells(image: np.ndarray, grid_size: Union[int, Tuple[int, int]]) -> np.ndarray:
    """View an image as a 5-D block of cells without copying.

    Parameters
    ----------
    image : np.ndarray
        ``(H, W, 3)`` array with H and W exact multiples of the grid.
    grid_size : int or (int, int)
        Cells across and down.

    Returns
    -------
    np.ndarray
        Array of shape ``(rows, cell_h, cols, cell_w, 3)``.

    Raises
    ------
    ValueError
        If the image is not RGB or its size does not divide evenly.
    """
    rows, cols = validate_grid_size(grid_size)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected an RGB image of shape (H, W, 3), got {image.shape}")
    h, w, _ = image.shape
    if h % rows or w % cols:
        raise ValueError(f"Image {w}x{h} is not divisible by a {rows}x{cols} grid; run preprocess first")
    return image.reshape(rows, h // rows, cols, w // cols, 3)


def cell_mean_colors(image: np.ndarray, grid_size: Union[int, Tuple[int, int]]) -> np.ndarray:
    """Average colour of every grid cell, computed with two NumPy reductions.

    ``cells.mean(axis=(1, 3))`` on the 5-D view is correct but slow (about
    4 ms at 512 px), because NumPy has to walk two strided axes at once. Here
    we first sum the ``cell_h`` rows of each band of cells, which reads
    memory contiguously, then sum the ``cell_w`` columns of the much smaller
    result. Same numbers, roughly 5x faster.

    Parameters
    ----------
    image : np.ndarray
        Preprocessed ``(H, W, 3)`` image.
    grid_size : int or (int, int)
        Cells across and down.

    Returns
    -------
    np.ndarray
        ``float32`` array of shape ``(rows, cols, 3)``.
    """
    rows, cell_h, cols, cell_w, _ = split_into_cells(image, grid_size).shape
    bands = image.reshape(rows, cell_h, -1).sum(axis=1, dtype=np.uint32)    # (rows, W*3)
    sums = bands.reshape(rows, cols, cell_w, 3).sum(axis=2, dtype=np.uint32)
    return sums.astype(np.float32) / (cell_h * cell_w)


def draw_grid(image: np.ndarray, grid_size: Union[int, Tuple[int, int]],
              color: Tuple[int, int, int] = (255, 0, 0)) -> np.ndarray:
    """Return a copy of ``image`` with grid lines drawn on it.

    Parameters
    ----------
    image : np.ndarray
        ``(H, W, 3)`` image.
    grid_size : int or (int, int)
        Cells across and down.
    color : (int, int, int)
        Line colour.

    Returns
    -------
    np.ndarray
        Image with one-pixel grid lines.
    """
    rows, cols = validate_grid_size(grid_size)
    out = image.copy()
    h, w, _ = out.shape
    ys = np.minimum(np.arange(rows + 1) * (h // rows), h - 1)
    xs = np.minimum(np.arange(cols + 1) * (w // cols), w - 1)
    out[ys, :] = color
    out[:, xs] = color
    return out
