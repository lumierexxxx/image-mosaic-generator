"""Mosaic construction."""

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, Union

import numpy as np

from . import config, metrics
from .image_processor import ImageInput, cell_mean_colors, preprocess, validate_grid_size
from .tile_manager import TileManager
from .utils import timer


@dataclass
class MosaicResult:
    """Everything produced by one ``MosaicBuilder.build`` call.

    Attributes
    ----------
    image : np.ndarray
        Preprocessed input the mosaic was built from.
    mosaic : np.ndarray
        Output mosaic, same shape as ``image``.
    tile_indices : np.ndarray
        ``(rows, cols)`` index of the tile used in each cell.
    timings : dict
        Seconds spent in each stage (``preprocess``, ``features``,
        ``match``, ``assemble``, ``total``).
    """

    image: np.ndarray
    mosaic: np.ndarray
    tile_indices: np.ndarray
    timings: Dict[str, float] = field(default_factory=dict)


class MosaicBuilder:
    """Build photo mosaics from a ``TileManager``.

    Parameters
    ----------
    tile_manager : TileManager
        Source of tiles and nearest-colour lookups.
    grid_size : int or (int, int)
        Cells across and down (default from ``config``).
    image_size : int, optional
        Side length of the output. ``None`` keeps the input's shorter side.

    Example
    -------
    >>> tm = TileManager("tiles/cross")
    >>> builder = MosaicBuilder(tm, grid_size=(32, 32))
    >>> mosaic = builder.create_mosaic("examples/_FIO0399.jpg.webp")
    >>> builder.compute_similarity(builder.last_result.image, mosaic)["ssim"]
    """

    def __init__(self, tile_manager: TileManager,
                 grid_size: Union[int, Tuple[int, int]] = config.DEFAULT_GRID_SIZE,
                 image_size: Optional[int] = None):
        if not isinstance(tile_manager, TileManager):
            raise TypeError("tile_manager must be a TileManager instance")
        self.tile_manager = tile_manager
        self.grid_size = validate_grid_size(grid_size)
        self.image_size = image_size
        self.last_result: Optional[MosaicResult] = None

    def build(self, source: ImageInput) -> MosaicResult:
        """Run the full pipeline and keep per-stage timings.

        Steps: preprocess (crop/resize once) -> mean colour per cell via two
        contiguous sums -> nearest tile for all cells at once (one matrix
        product, or the k-d tree for large tile sets) -> gather the chosen
        tiles with fancy indexing and reshape them into the output.
        There is no Python loop over cells or pixels.

        Parameters
        ----------
        source : str, Path, PIL.Image.Image or np.ndarray
            Input image.

        Returns
        -------
        MosaicResult
            Mosaic plus intermediate data and timings.
        """
        rows, cols = self.grid_size
        timings = {}
        with timer() as t_total:
            with timer() as t:
                image = preprocess(source, self.grid_size, self.image_size)
            timings["preprocess"] = t["seconds"]

            with timer() as t:
                colors = cell_mean_colors(image, self.grid_size)
            timings["features"] = t["seconds"]

            with timer() as t:
                idx = self.tile_manager.match(colors)
            timings["match"] = t["seconds"]

            with timer() as t:
                mosaic = self.assemble(idx, image.shape[0] // rows, image.shape[1] // cols)
            timings["assemble"] = t["seconds"]
        timings["total"] = t_total["seconds"]

        self.last_result = MosaicResult(image, mosaic, idx, timings)
        return self.last_result

    def assemble(self, tile_indices: np.ndarray, cell_h: int, cell_w: int) -> np.ndarray:
        """Turn a grid of tile indices into an image with one gather + reshape.

        Parameters
        ----------
        tile_indices : np.ndarray
            ``(rows, cols)`` integer array.
        cell_h, cell_w : int
            Cell size in pixels. Non-square cells use the larger side and are
            cropped.

        Returns
        -------
        np.ndarray
            ``uint8`` mosaic of shape (rows*cell_h, cols*cell_w, 3).
        """
        rows, cols = tile_indices.shape
        stack = self.tile_manager.tiles_at(max(cell_h, cell_w))[:, :cell_h, :cell_w]
        picked = stack[tile_indices]                      # (rows, cols, ch, cw, 3)
        return picked.transpose(0, 2, 1, 3, 4).reshape(rows * cell_h, cols * cell_w, 3)

    def create_mosaic(self, source: ImageInput) -> np.ndarray:
        """Build a mosaic and return only the image.

        Parameters
        ----------
        source : str, Path, PIL.Image.Image or np.ndarray
            Input image.

        Returns
        -------
        np.ndarray
            ``uint8`` RGB mosaic.
        """
        return self.build(source).mosaic

    def compute_similarity(self, original: ImageInput, mosaic: np.ndarray) -> Dict[str, float]:
        """MSE, PSNR and SSIM between the (preprocessed) input and the mosaic.

        Parameters
        ----------
        original : image-like
            The input image. It is preprocessed the same way as in ``build``
            unless it already matches the mosaic's shape.
        mosaic : np.ndarray
            Output of ``create_mosaic``.

        Returns
        -------
        dict
            Keys ``"mse"``, ``"psnr"``, ``"ssim"``.
        """
        if isinstance(original, np.ndarray) and original.shape == mosaic.shape:
            ref = original
        else:
            ref = preprocess(original, self.grid_size, mosaic.shape[0])
        return metrics.all_metrics(ref, mosaic)
