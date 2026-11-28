"""Create the square test images used for profiling (256, 512, 1024 px).

Each example photo is centre-cropped and resized with LANCZOS, then saved
as PNG under test_images/.

Usage: python scripts/make_test_images.py
"""

from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SIZES = (256, 512, 1024)


def main() -> None:
    """Write test_images/<name>_<size>.png for every example image."""
    out = ROOT / "test_images"
    out.mkdir(exist_ok=True)
    for src in sorted((ROOT / "examples").glob("*.webp")):
        img = Image.open(src).convert("RGB")
        w, h = img.size
        side = min(w, h)
        img = img.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
        stem = src.name.split(".")[0].strip("_")
        for size in SIZES:
            img.resize((size, size), Image.LANCZOS).save(out / f"{stem}_{size}.png")
    print(sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
