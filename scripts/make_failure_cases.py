"""Build the "failure cases" figure - one panel per documented drawback.

    (a) RGF with sigma_s=2 on a deliberately coarse (9 px) texture
        -> single-scale failure: the texture survives
    (b) RTV with lambda=4e-3 on a photograph
        -> over-smoothing: the structure is erased
    (c) Region Covariance with sigma=0.3 on the same photograph
        -> the object boundary is blurred

Output: results/figures/failure_cases.png

Usage::

    python scripts/make_failure_cases.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algorithms.region_covariance import region_covariance_filter  # noqa: E402
from algorithms.rolling_guidance import rolling_guidance_filter  # noqa: E402
from algorithms.rtv import relative_total_variation  # noqa: E402
from configs.params import FIGURES_DIR, REFERENCE_DIR  # noqa: E402
from core.image_io import load_image, resize_max_side  # noqa: E402
from scripts.make_test_data import compose, structure_canvas, texture_mosaic  # noqa: E402

CELL, LABEL_H, GAP = 430, 54, 10


def coarse_texture_image(size: int = 256, tile_px: int = 9) -> np.ndarray:
    """Structure + a deliberately *coarse* texture (9 px tiles)."""
    structure = structure_canvas(size)
    texture = texture_mosaic(size, tile_px=tile_px, seed=7)
    return compose(structure, texture)


def build() -> Path:
    photo = resize_max_side(load_image(REFERENCE_DIR / "w3_slide056.png"), 256)
    coarse = coarse_texture_image()

    panels = [
        ("RGF, sigma_s=2 on 9 px texture\nsingle-scale: the texture survives",
         rolling_guidance_filter(coarse, sigma_s=2.0, sigma_r=0.10, n_iter=4)),
        ("RTV, lambda=4e-3\nover-smoothing: structure erased",
         relative_total_variation(photo, lam=4e-3, sigma=3.0, n_iter=4)),
        ("Region Covariance, sigma=0.3\nthe object boundary is blurred",
         region_covariance_filter(photo, patch_size=11, search_radius=8,
                                  sigma=0.30, stride=2)),
    ]

    width = len(panels) * CELL + (len(panels) + 1) * GAP
    height = CELL + LABEL_H + 2 * GAP
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=20)
    except TypeError:  # Pillow < 10
        font = ImageFont.load_default()

    for i, (label, img) in enumerate(panels):
        pil = Image.fromarray(
            (np.clip(np.asarray(img, dtype=np.float32), 0, 1) * 255 + 0.5).astype(np.uint8)
        ).convert("RGB")
        scale = CELL / float(max(pil.size))
        pil = pil.resize((max(1, round(pil.width * scale)),
                          max(1, round(pil.height * scale))), Image.LANCZOS)
        x = GAP + i * (CELL + GAP)
        sheet.paste(pil, (x + (CELL - pil.width) // 2, GAP + (CELL - pil.height) // 2))
        draw.multiline_text((x + 2, GAP + CELL + 5), label, fill=(30, 30, 30),
                            font=font, spacing=3)

    out = FIGURES_DIR / "failure_cases.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print("wrote", out, sheet.size)
    return out


if __name__ == "__main__":
    build()