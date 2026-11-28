"""Configuration constants for the mosaic generator."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: Folder that holds one sub-folder of tile images per style.
TILE_ROOT = PROJECT_ROOT / "tiles"

#: Tile styles shipped with the app (sub-folders of ``TILE_ROOT``).
TILE_STYLES = ("solid", "gradient", "cross")
DEFAULT_TILE_STYLE = "cross"

#: Side length (px) of the tile PNGs written by ``scripts/make_tiles.py``.
TILE_SOURCE_PX = 32

#: Colour levels per channel used to generate the tile set (6**3 = 216 tiles).
TILE_LEVELS = 6

#: Default number of cells across and down.
DEFAULT_GRID_SIZE = 32
MIN_GRID_SIZE = 4
MAX_GRID_SIZE = 128

#: Default output side length (px) when the caller does not pick one.
DEFAULT_IMAGE_SIZE = 512
MIN_IMAGE_SIZE = 64
MAX_IMAGE_SIZE = 2048

#: Accepted image file extensions when scanning a tile folder.
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
