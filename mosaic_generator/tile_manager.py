"""Tile loading, caching and feature extraction."""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
from PIL import Image, UnidentifiedImageError
from scipy.spatial import cKDTree

from . import config

logger = logging.getLogger(__name__)


class TileManager:
    """Load a folder of tiles once and answer nearest-colour queries.

    Tiles are read from disk a single time in ``__init__``. Their mean
    colours are computed once and indexed in a ``cKDTree``. Resized copies
    of the tile stack are cached per cell size, so repeated requests at the
    same grid resolution do no image work at all.

    Parameters
    ----------
    tile_directory : str or Path
        Folder containing tile images (searched non-recursively).
    tile_size : int, optional
        If given, every tile is resized to this square size on load.
        Defaults to the size of the first readable tile.

    Raises
    ------
    FileNotFoundError
        If the folder does not exist.
    ValueError
        If the folder holds no readable tiles.

    Example
    -------
    >>> tm = TileManager("tiles/solid")
    >>> idx = tm.match(np.array([[255.0, 0.0, 0.0]]))
    """

    def __init__(self, tile_directory: Union[str, Path], tile_size: Optional[int] = None):
        self.tile_directory = Path(tile_directory)
        if not self.tile_directory.is_dir():
            raise FileNotFoundError(f"Tile directory not found: {self.tile_directory}")

        self.skipped: List[str] = []
        self.names: List[str] = []
        tiles = self._load_tiles(tile_size)
        if not tiles:
            raise ValueError(f"No readable tiles in {self.tile_directory}")

        #: ``uint8`` stack of shape (n_tiles, size, size, 3).
        self.tiles = np.stack(tiles)
        self.tile_size = self.tiles.shape[1]
        #: Mean colour of each tile, shape (n_tiles, 3).
        self.features = self.tiles.reshape(len(self.tiles), -1, 3).mean(axis=1)
        self._feature_sq = (self.features ** 2).sum(axis=1)
        self._tree = cKDTree(self.features)
        self._resized: Dict[int, np.ndarray] = {self.tile_size: self.tiles}

    def _load_tiles(self, tile_size: Optional[int]) -> List[np.ndarray]:
        """Read every image in the folder, skipping files that fail to decode.

        Parameters
        ----------
        tile_size : int or None
            Target square size, or None to use the first tile's size.

        Returns
        -------
        list of np.ndarray
            Loaded tiles, all with the same shape.
        """
        paths = sorted(p for p in self.tile_directory.iterdir()
                       if p.suffix.lower() in config.IMAGE_EXTENSIONS)
        tiles = []
        for path in paths:
            try:
                with Image.open(path) as img:
                    img = img.convert("RGB")
                    if tile_size is None:
                        tile_size = min(img.size)
                    if img.size != (tile_size, tile_size):
                        img = img.resize((tile_size, tile_size), Image.LANCZOS)
                    tiles.append(np.asarray(img, dtype=np.uint8))
                    self.names.append(path.stem)
            except (UnidentifiedImageError, OSError) as exc:
                logger.warning("Skipping unreadable tile %s: %s", path.name, exc)
                self.skipped.append(path.name)
        return tiles

    def __len__(self) -> int:
        """Number of loaded tiles."""
        return len(self.tiles)

    def match(self, colors: np.ndarray, method: str = "auto") -> np.ndarray:
        """Index of the nearest tile (Euclidean RGB distance) for each colour.

        Two exact methods are available:

        * ``"matrix"`` expands ``|c - f|^2 = |c|^2 - 2 c.f + |f|^2`` so the
          whole distance table is one matrix product (BLAS). ``|c|^2`` is
          the same for every tile in a row, so it is dropped: it cannot
          change the argmin. Fastest for a few hundred tiles.
        * ``"kdtree"`` queries the ``cKDTree`` built at load time. Scales
          better once the tile set gets large.

        ``"auto"`` uses the matrix method up to 2048 tiles.

        Parameters
        ----------
        colors : np.ndarray
            Array of shape (..., 3).
        method : {"auto", "matrix", "kdtree"}
            Lookup strategy.

        Returns
        -------
        np.ndarray
            Integer indices with shape ``colors.shape[:-1]``.
        """
        colors = np.asarray(colors, dtype=np.float64)
        flat = colors.reshape(-1, 3)
        if method == "auto":
            method = "matrix" if len(self.features) <= 2048 else "kdtree"
        if method == "matrix":
            idx = (self._feature_sq - 2.0 * flat @ self.features.T).argmin(axis=1)
        elif method == "kdtree":
            _, idx = self._tree.query(flat)
        else:
            raise ValueError(f"Unknown match method {method!r}")
        return idx.reshape(colors.shape[:-1])

    def match_bruteforce(self, colors: np.ndarray) -> np.ndarray:
        """Same as ``match`` but with a broadcast distance matrix instead of a k-d tree.

        Kept for comparison in the profiling notebook. Memory is
        ``O(n_cells * n_tiles)``, which is fine for a few hundred tiles.

        Parameters
        ----------
        colors : np.ndarray
            Array of shape (..., 3).

        Returns
        -------
        np.ndarray
            Integer indices with shape ``colors.shape[:-1]``.
        """
        colors = np.asarray(colors, dtype=np.float64)
        flat = colors.reshape(-1, 1, 3)
        dist = np.linalg.norm(flat - self.features[None, :, :], axis=2)
        return dist.argmin(axis=1).reshape(colors.shape[:-1])

    def tiles_at(self, size: int) -> np.ndarray:
        """Tile stack resized to ``size`` x ``size``, cached after the first call.

        Parameters
        ----------
        size : int
            Target side length in pixels.

        Returns
        -------
        np.ndarray
            ``uint8`` array of shape (n_tiles, size, size, 3).
        """
        size = int(size)
        if size < 1:
            raise ValueError(f"Tile size must be positive, got {size}")
        cached = self._resized.get(size)
        if cached is None:
            cached = np.stack([
                np.asarray(Image.fromarray(t).resize((size, size), Image.LANCZOS))
                for t in self.tiles
            ])
            self._resized[size] = cached
        return cached
