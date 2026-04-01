from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


RNG = np.random.default_rng(42)


def noisy_canvas(size: int = 64) -> Image.Image:
    noise = (
        RNG.normal(loc=25, scale=15, size=(size, size)).clip(0, 255).astype(np.uint8)
    )
    return Image.fromarray(noise, mode="L")


def draw_circle(img: Image.Image) -> Image.Image:
    draw = ImageDraw.Draw(img)
    draw.ellipse((12, 12, 52, 52), outline=220, width=4)
    return img


def draw_square(img: Image.Image) -> Image.Image:
    draw = ImageDraw.Draw(img)
    draw.rectangle((12, 12, 52, 52), outline=220, width=4)
    return img


def draw_triangle(img: Image.Image) -> Image.Image:
    draw = ImageDraw.Draw(img)
    draw.polygon([(32, 10), (10, 54), (54, 54)], outline=220, width=4)
    return img


def generate(output_root: Path, per_class: int = 60) -> None:
    classes = {
        "circle": draw_circle,
        "square": draw_square,
        "triangle": draw_triangle,
    }
    for name, fn in classes.items():
        class_dir = output_root / name
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            img = noisy_canvas()
            img = fn(img)
            img.save(class_dir / f"{name}_{i:03d}.png")


if __name__ == "__main__":
    target = Path("data/sample")
    generate(target)
    print(f"Sample dataset generated in: {target.resolve()}")
