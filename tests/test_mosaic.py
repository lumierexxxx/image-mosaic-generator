"""Unit tests for the mosaic_generator package. Run with ``pytest``."""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baseline.lab1_mosaic_core import compute_loop  # noqa: E402
from baseline.loop_baseline import baseline_mosaic  # noqa: E402
from mosaic_generator import MosaicBuilder, TileManager, config, metrics  # noqa: E402
from mosaic_generator.image_processor import (  # noqa: E402
    cell_mean_colors, preprocess, split_into_cells, validate_grid_size,
)


@pytest.fixture(scope="module")
def solid_tiles():
    return TileManager(config.TILE_ROOT / "solid")


@pytest.fixture
def rng_image():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)


def test_cell_means_match_loop(rng_image):
    loop = compute_loop(rng_image, 16).astype(np.float32)          # truncated to uint8
    vec = cell_mean_colors(rng_image, 16)
    assert vec.shape == (16, 16, 3)
    assert np.all(np.floor(vec) == loop)


def test_split_requires_divisible(rng_image):
    with pytest.raises(ValueError):
        split_into_cells(rng_image[:127], 16)


def test_preprocess_handles_rgba_and_gray():
    rgba = Image.new("RGBA", (300, 200), (10, 20, 30, 128))
    gray = Image.new("L", (200, 300), 77)
    assert preprocess(rgba, 16).shape == (192, 192, 3)
    assert preprocess(gray, 16, target_size=128).shape == (128, 128, 3)


@pytest.mark.parametrize("bad", [0, 2, 1000, (8, "x"), "abc"])
def test_grid_validation(bad):
    with pytest.raises(ValueError):
        validate_grid_size(bad)


def test_match_methods_agree(solid_tiles):
    colors = np.random.default_rng(1).uniform(0, 255, size=(500, 3))
    a = solid_tiles.match(colors, method="matrix")
    b = solid_tiles.match(colors, method="kdtree")
    c = solid_tiles.match_bruteforce(colors)
    assert np.array_equal(a, b) and np.array_equal(a, c)


def test_mosaic_shape_and_solid_cells(solid_tiles, rng_image):
    builder = MosaicBuilder(solid_tiles, grid_size=8)
    result = builder.build(rng_image)
    assert result.mosaic.shape == rng_image.shape
    cells = split_into_cells(result.mosaic, 8)
    # every cell of a solid-tile mosaic is a single colour
    assert np.all(cells.min(axis=(1, 3)) == cells.max(axis=(1, 3)))
    assert set(result.timings) >= {"preprocess", "features", "match", "assemble", "total"}


def test_matches_loop_baseline(solid_tiles):
    img = Image.open(ROOT / "test_images" / "FIO0399_256.png")
    base = baseline_mosaic(img, 16, "solid")
    ours = MosaicBuilder(solid_tiles, 16).create_mosaic(img)
    # Lab 1 truncates cell colours to uint8 before matching, Lab 8 keeps
    # floats, so a few cells near a decision boundary can differ.
    agree = np.mean(split_into_cells(base, 16)[:, 0, :, 0] == split_into_cells(ours, 16)[:, 0, :, 0])
    assert agree > 0.95


def test_missing_and_broken_tiles(tmp_path):
    with pytest.raises(FileNotFoundError):
        TileManager(tmp_path / "nope")
    with pytest.raises(ValueError):
        TileManager(tmp_path)
    Image.new("RGB", (8, 8), (255, 0, 0)).save(tmp_path / "red.png")
    (tmp_path / "broken.png").write_bytes(b"not an image")
    tm = TileManager(tmp_path)
    assert len(tm) == 1 and tm.skipped == ["broken.png"]


def test_metrics(rng_image):
    assert metrics.mse(rng_image, rng_image) == 0
    assert metrics.ssim(rng_image, rng_image) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        metrics.mse(rng_image, rng_image[:64])
