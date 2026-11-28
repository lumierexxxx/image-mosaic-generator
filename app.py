"""Gradio web interface for the Lab 8 mosaic generator.

Tiles for every style are loaded once when the module is imported, not on
each request. Each click reports how long every pipeline stage took, and can
optionally run the Lab 1 loop baseline on the same input for a live
speed comparison.
"""

import logging
import os
import time

import gradio as gr
from PIL import Image

from baseline.loop_baseline import baseline_mosaic
from mosaic_generator import MosaicBuilder, TileManager, config
from mosaic_generator.image_processor import draw_grid
from mosaic_generator.utils import format_seconds

logging.basicConfig(level=logging.INFO)

SIZE_CHOICES = ["256", "512", "1024"]
GRID_CHOICES = range(8, 65, 8)

_t0 = time.perf_counter()
TILE_MANAGERS = {style: TileManager(config.TILE_ROOT / style) for style in config.TILE_STYLES}
# Warm the resized-tile cache for every cell size the UI can produce, so no
# request pays for resizing the tile set.
for _tm in TILE_MANAGERS.values():
    for _cell in {int(s) // g for s in SIZE_CHOICES for g in GRID_CHOICES if int(s) % g == 0}:
        _tm.tiles_at(_cell)
STARTUP_SECONDS = time.perf_counter() - _t0


def process(image, grid_size, tile_style, output_size, compare_baseline):
    """Gradio callback: build the mosaic and a Markdown report.

    Parameters
    ----------
    image : PIL.Image.Image or None
        Uploaded image.
    grid_size : float
        Slider value (cells across and down).
    tile_style : str
        Tile folder name.
    output_size : str
        Side length of the processed image, as a string from the dropdown.
    compare_baseline : bool
        Also time the Lab 1 loop baseline on the same input.

    Returns
    -------
    tuple
        (preprocessed image, grid overlay, mosaic, markdown report)
    """
    if image is None:
        raise gr.Error("Please upload an image or pick one of the examples.")
    grid_size, size = int(grid_size), int(output_size)
    if size % grid_size:
        raise gr.Error(f"Output size {size} is not divisible by grid size {grid_size}. "
                       f"Pick a grid of 8, 16, 32 or 64.")
    try:
        builder = MosaicBuilder(TILE_MANAGERS[tile_style], grid_size=grid_size, image_size=size)
        result = builder.build(image)
    except (ValueError, KeyError) as exc:
        raise gr.Error(str(exc)) from exc

    t = time.perf_counter()
    scores = builder.compute_similarity(result.image, result.mosaic)
    metric_seconds = time.perf_counter() - t

    tm = result.timings
    lines = [
        f"### Mosaic generated in **{format_seconds(tm['total'])}**",
        "",
        "| Stage | Time |",
        "|---|---|",
        f"| Preprocess (crop + resize once) | {format_seconds(tm['preprocess'])} |",
        f"| Cell colours (vectorized) | {format_seconds(tm['features'])} |",
        f"| Tile matching (one matrix product) | {format_seconds(tm['match'])} |",
        f"| Assembly (gather + reshape) | {format_seconds(tm['assemble'])} |",
        f"| **Total** | **{format_seconds(tm['total'])}** |",
        "",
        f"Similarity, computed separately in {format_seconds(metric_seconds)}: "
        f"MSE **{scores['mse']:.1f}**, PSNR **{scores['psnr']:.2f} dB**, SSIM **{scores['ssim']:.3f}**",
        "",
        f"{grid_size}x{grid_size} grid, {grid_size * grid_size} cells, "
        f"{len(TILE_MANAGERS[tile_style])} tiles. Tiles were loaded once at startup "
        f"({format_seconds(STARTUP_SECONDS)}).",
    ]

    if compare_baseline:
        # Both versions get the same already-preprocessed square image, so
        # neither is charged for decoding/resizing the full-size upload.
        prepared = Image.fromarray(result.image)
        t = time.perf_counter()
        baseline_mosaic(prepared, grid_size, tile_style)
        base_seconds = time.perf_counter() - t
        t = time.perf_counter()
        builder.build(prepared)
        lab8_seconds = time.perf_counter() - t
        lines += [
            "",
            f"**Speed check** on the same {size}x{size} input: Lab 1 loop baseline "
            f"{format_seconds(base_seconds)}, Lab 8 {format_seconds(lab8_seconds)} "
            f"-> **{base_seconds / lab8_seconds:.0f}x faster**.",
        ]

    return result.image, draw_grid(result.image, grid_size), result.mosaic, "\n".join(lines)


with gr.Blocks(title="Image Mosaic Generator (Lab 8)") as demo:
    gr.Markdown("# Image Mosaic Generator\nLab 8: profiled, vectorized and refactored version of Lab 1.")
    with gr.Row():
        with gr.Column(scale=1):
            image_in = gr.Image(type="pil", label="Input image")
            grid_size_in = gr.Slider(8, 64, value=config.DEFAULT_GRID_SIZE, step=8, label="Grid size")
            size_in = gr.Dropdown(SIZE_CHOICES, value=str(config.DEFAULT_IMAGE_SIZE), label="Output size (px)")
            tile_style_in = gr.Dropdown(list(config.TILE_STYLES), value=config.DEFAULT_TILE_STYLE,
                                        label="Tile style")
            compare_in = gr.Checkbox(value=True, label="Also time the Lab 1 loop baseline")
            run_btn = gr.Button("Generate", variant="primary")
        with gr.Column(scale=2):
            with gr.Row():
                original_out = gr.Image(label="Preprocessed")
                grid_out = gr.Image(label="Grid")
            mosaic_out = gr.Image(label="Mosaic")
            report_out = gr.Markdown()

    run_btn.click(
        fn=process,
        inputs=[image_in, grid_size_in, tile_style_in, size_in, compare_in],
        outputs=[original_out, grid_out, mosaic_out, report_out],
    )

    gr.Examples(
        examples=[
            "examples/_FIO0399.jpg.webp",
            "examples/_FIO0422.jpg.webp",
            "examples/_FIO0443.jpg.webp",
        ],
        inputs=[image_in],
        label="Examples",
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
