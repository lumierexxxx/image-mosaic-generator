# Image Mosaic Generator (CS5130 Lab 8)

Lab 1 turned a photo into a mosaic of coloured tiles. Lab 8 profiles that code, makes it faster with NumPy, and splits it into a small package.

**Live demo:** <https://REPLACE-WITH-YOUR-RENDER-URL.onrender.com> (Render free tier, so the first request after it has been idle can take about a minute while it wakes up)

At 512×512 with a 32×32 grid, a mosaic takes about **2 ms**. The loop baseline takes **53 ms** (**~28× faster**), and my vectorized Lab 1 code takes **10 ms** (~5× faster).

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt          # app only
pip install -r requirements-dev.txt      # + notebook, profilers, tests, report
```

The repo already includes the tile images (`tiles/`) and test images (`test_images/`). To regenerate them:

```bash
python scripts/make_tiles.py
python scripts/make_test_images.py
```

## Usage

### Web app

```bash
python app.py
```

Then open <http://localhost:7860>. Upload an image or pick one of the examples, then choose the grid size, output size and tile style. The app shows the preprocessed image, the grid overlay and the mosaic. It also reports how long each stage took, plus MSE / PSNR / SSIM. Leave "Also time the Lab 1 loop baseline" ticked to see a live speedup on your own image.

### As a library

```python
from mosaic_generator import MosaicBuilder, TileManager

tile_manager = TileManager(tile_directory="tiles/cross")      # loaded once
builder = MosaicBuilder(tile_manager, grid_size=(32, 32), image_size=512)

mosaic = builder.create_mosaic("examples/_FIO0399.jpg.webp")   # np.ndarray, uint8 RGB
similarity = builder.compute_similarity("examples/_FIO0399.jpg.webp", mosaic)
print(similarity)              # {'mse': ..., 'psnr': ..., 'ssim': ...}
print(builder.last_result.timings)   # seconds per stage
```

A tile folder can hold any images (`.png .jpg .webp .bmp`). Files that cannot be read are skipped with a warning and listed in `tile_manager.skipped`.

### Tests, notebook, report

```bash
python -m pytest -p no:cacheprovider tests
jupyter nbconvert --to notebook --execute --inplace profiling_analysis.ipynb
python report/make_report.py
```

The notebook writes `results/*.csv` and `report_assets/lab8_*.png`. The report script reads those files, so its numbers always match the latest notebook run.

## Project layout

```
mosaic_generator/
├── __init__.py          exports MosaicBuilder, TileManager
├── config.py            defaults and limits
├── image_processor.py   load, crop/resize once, grid split, cell colours
├── tile_manager.py      load tiles once, cache, mean-colour features, matching
├── mosaic_builder.py    pipeline + per-stage timings
├── metrics.py           MSE, PSNR, SSIM, tile agreement
└── utils.py             timers and helpers
baseline/
├── lab1_mosaic_core.py  Lab 1 code, unchanged
├── lab1_benchmark.py    Lab 1 benchmark script
└── loop_baseline.py     loop-based baseline used for Lab 8
app.py                   Gradio interface
profiling_analysis.ipynb Part 1 + Part 2 analysis
report/                  PDF report and the script that builds it
scripts/                 tile / test-image generators
tests/test_mosaic.py     13 pytest tests
```

## Baseline

Lab 1 already vectorized the grid step and used `cKDTree`, so I followed the instructor's guidance and used my **Lab 1 Step 6 loop version** as the baseline. It uses `compute_loop` for the cell colours, then does tile matching and tile placement with plain Python loops (`baseline/loop_baseline.py`). It reuses Lab 1's preprocessing and tile generator as they are, with no artificial slowdowns. The vectorized Lab 1 pipeline is reported alongside it.

## Performance

These are the means of 5 runs (Lab 8: 20 runs), measured on an Apple Silicon Mac with the `cross` tiles (216 tiles). The full table is in the notebook and in the report appendix.

| Image size | Grid size | Baseline (s) | Lab 1 vectorized (s) | Lab 8 (s) | Speedup vs baseline | vs Lab 1 vectorized |
|---|---|---|---|---|---|---|
| 256×256 | 16×16 | 0.0148 | 0.0038 | 0.0005 | 32.4× | 8.2× |
| 512×512 | 32×32 | 0.0531 | 0.0103 | 0.0019 | 27.8× | 5.4× |
| 1024×1024 | 64×64 | 0.2339 | 0.0383 | 0.0082 | 28.4× | 4.7× |

Timings are only a few milliseconds, so they move between runs. Across three full notebook runs, the 512/32 speedup came out at 25.7×, 27.8× and 30.9×.

**Correctness:** on 3 photos × 3 configurations, 97.2% of cells get the same tile as the baseline, and the MSE between the two mosaics is 17–30 (0–255 scale). Every difference comes from Lab 1 truncating cell colours to `uint8` before matching. When Lab 8 is given the same truncated colours, agreement is 100%.

What changed:

1. **Tile matching as one matrix product.** `argmin(|f|² − 2·c·f)` over all cells at once. With 216 tiles this beat both `np.linalg.norm` broadcasting and `cKDTree`. The k-d tree takes over above 2,048 tiles.
2. **Cell colours from two contiguous sums.** This replaces `mean(axis=(1, 3))` on a 5-D view. The output is identical and about 5× faster.
3. **Tiles and features loaded once.** `TileManager` reads the folder at startup, computes the mean colours once and caches resized tile stacks per cell size. Lab 1 rebuilt the tiles on every click.
4. **Assembly by gather + reshape** instead of a paste loop.
5. **One resize at most.** The app also no longer reruns a benchmark on every click, as the Lab 1 app did.

## Deployment

`render.yaml` deploys the app as a free Render web service (`pip install -r requirements.txt`, `python app.py`, bound to `$PORT`). The tile set is 648 small PNGs (about 2.5 MB). It is loaded once when the app starts, not on every request.
