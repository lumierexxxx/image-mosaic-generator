"""Write the tile set to tiles/<style>/ as PNG files.

The tiles are the same 216 colours and three styles as Lab 1's in-memory
generator, saved once so the app can load them from disk at startup.

Usage: python scripts/make_tiles.py
"""

import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baseline.lab1_mosaic_core import generate  # noqa: E402
from mosaic_generator import config  # noqa: E402


def main() -> None:
    """Generate every style and save one PNG per tile."""
    for style in config.TILE_STYLES:
        out = config.TILE_ROOT / style
        out.mkdir(parents=True, exist_ok=True)
        tiles = generate(style, levels=config.TILE_LEVELS, tile_px=config.TILE_SOURCE_PX)
        for (r, g, b), tile in tiles.items():
            Image.fromarray(tile).save(out / f"{r:03d}_{g:03d}_{b:03d}.png", optimize=True)
        print(f"{style}: {len(tiles)} tiles -> {out}")


if __name__ == "__main__":
    main()
