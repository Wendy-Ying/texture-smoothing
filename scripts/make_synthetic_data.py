"""Generate synthetic structure + texture evaluation pairs.

Texture smoothing has no ground truth for real photographs, so we also build
images whose structure is known exactly::

    composite = structure + (texture - mean(texture))   -> input
    structure (saved as *_gt.png)                       -> PSNR / SSIM reference

Three cases are produced (default 256x256, RGB):

* ``mosaic``   : smooth shapes + high-contrast coloured tiles of 3 px
                 (the classic "structure extraction from texture" setting)
* ``noise``    : the same structure + band-limited high-frequency noise
* ``dots``     : the same structure + fine stripes and dots

Usage::

    .venv\\Scripts\\python.exe scripts\\make_synthetic_data.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from smoothing.config import SYNTHETIC_DIR  # noqa: E402
from smoothing.image_io import save_image  # noqa: E402


# --------------------------------------------------------------------------- #
# structure: smooth ramp + a few large shapes (what must survive)
# --------------------------------------------------------------------------- #
def structure_canvas(size: int) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u, v = xx / size, yy / size
    img = np.stack([0.20 + 0.55 * u, 0.25 + 0.45 * v, 0.30 + 0.35 * (1 - u)], axis=2)

    def disc(cx, cy, r, colour):
        m = (xx - cx * size) ** 2 + (yy - cy * size) ** 2 <= (r * size) ** 2
        img[m] = colour

    def rect(x0, y0, x1, y1, colour):
        m = (xx >= x0 * size) & (xx <= x1 * size) & (yy >= y0 * size) & (yy <= y1 * size)
        img[m] = colour

    disc(0.30, 0.35, 0.16, (0.90, 0.35, 0.25))
    disc(0.68, 0.62, 0.22, (0.25, 0.55, 0.90))
    rect(0.05, 0.72, 0.42, 0.94, (0.95, 0.90, 0.20))
    rect(0.60, 0.06, 0.95, 0.20, (0.35, 0.85, 0.40))
    return np.clip(img, 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------- #
# texture: small scale, high local contrast, zero mean after centring
# --------------------------------------------------------------------------- #
def texture_mosaic(size: int, tile_px: int = 3, seed: int = 1) -> np.ndarray:
    """Colour tiles of ``tile_px`` pixels - small scale and high contrast."""
    rng = np.random.default_rng(seed)
    idx = np.arange(size) // tile_px
    tile_id = (idx[:, None] * 3 + idx[None, :]) % 7
    pal = rng.random((7, 3)).astype(np.float32)
    return (0.6 * pal[tile_id]).astype(np.float32)


def texture_noise(size: int, seed: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coarse = np.repeat(np.repeat(
        rng.normal(size=(size // 2, size // 2, 3)).astype(np.float32), 2, axis=0), 2, axis=1)
    fine = rng.normal(size=(size, size, 3)).astype(np.float32)
    tex = 0.35 * coarse + 0.25 * fine
    return (0.5 + tex).astype(np.float32)


def texture_dots(size: int, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    stripes = 0.5 + 0.5 * np.sin(xx * 1.1) * np.sin(yy * 0.9)
    dots = (rng.random((size, size)) > 0.86).astype(np.float32)
    tex = 0.35 * stripes + 0.45 * dots
    return np.stack([tex, tex * 0.9, tex * 0.8], axis=2).astype(np.float32)


def compose(structure: np.ndarray, texture: np.ndarray, texture_gain: float = 0.9,
            structure_gain: float = 0.85, brightness: float = 0.10) -> np.ndarray:
    """Composite with a zero-mean texture so the structure stays visible."""
    tex = texture - float(texture.mean())
    return np.clip(structure_gain * structure + brightness + texture_gain * tex, 0.0, 1.0).astype(np.float32)


def build_pairs(size: int = 256, out_dir: Path = SYNTHETIC_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    structure = structure_canvas(size)
    written = []

    for name, texture in (("mosaic", texture_mosaic(size)),
                          ("noise", texture_noise(size)),
                          ("dots", texture_dots(size))):
        composite = compose(structure, texture)
        written.append(save_image(out_dir / f"{name}.png", composite))
        written.append(save_image(out_dir / f"{name}_gt.png", structure))
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--out", type=Path, default=SYNTHETIC_DIR)
    args = parser.parse_args()
    for p in build_pairs(size=args.size, out_dir=args.out):
        print("wrote", p)


if __name__ == "__main__":
    main()