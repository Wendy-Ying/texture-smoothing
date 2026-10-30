"""Small visualisation helpers (PIL only) used by the UI and the scripts."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from smoothing.image_io import as_color, to_uint8


def to_pil(img: np.ndarray) -> Image.Image:
    arr = as_color(img) if np.asarray(img).ndim == 2 else np.asarray(img, dtype=np.float32)
    return Image.fromarray(to_uint8(arr), mode="RGB")


def _font(size: int = 16) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10
        return ImageFont.load_default()


def fit_square(pil: Image.Image, cell: int, background: str = "white") -> Image.Image:
    """Scale ``pil`` to fit inside a ``cell x cell`` square, keeping the aspect ratio."""
    scale = cell / float(max(pil.size))
    size = (max(1, int(round(pil.width * scale))), max(1, int(round(pil.height * scale))))
    resized = pil.resize(size, Image.LANCZOS) if size != pil.size else pil
    canvas = Image.new("RGB", (cell, cell), background)
    canvas.paste(resized, ((cell - resized.width) // 2, (cell - resized.height) // 2))
    return canvas


def contact_sheet(items: list[tuple[str, np.ndarray]], cols: int = 3,
                  cell: int | None = None, pad: int = 8, caption_h: int = 26) -> Image.Image:
    """Grid of labelled images -> one PIL image (used for figures and the UI).

    With ``cell`` every tile is letter-boxed into a ``cell x cell`` square so that
    photos with different aspect ratios are not stretched.
    """
    if not items:
        raise ValueError("contact_sheet needs at least one item")
    tiles = []
    for label, img in items:
        pil = to_pil(img)
        if cell is not None:
            pil = fit_square(pil, cell)
        tiles.append((label, pil))

    tile_w = max(t.width for _, t in tiles)
    tile_h = max(t.height for _, t in tiles)
    rows = int(np.ceil(len(tiles) / cols))
    w = cols * tile_w + (cols + 1) * pad
    h = rows * (tile_h + caption_h) + (rows + 1) * pad

    sheet = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    font = _font(max(13, tile_w // 28))

    for k, (label, tile) in enumerate(tiles):
        r, c = divmod(k, cols)
        x = pad + c * (tile_w + pad)
        y = pad + r * (tile_h + caption_h + pad)
        sheet.paste(tile, (x, y))
        draw.text((x + 2, y + tile_h + 4), label, fill=(20, 20, 20), font=font)
    return sheet


def detail_layer(img_in: np.ndarray, img_out: np.ndarray, signed: bool = True,
                 gain: float = 3.0) -> np.ndarray:
    """Visualise what the filter removed.

    ``signed=True``  : grey 0.5 plus the (amplified) residual
    ``signed=False`` : amplified absolute residual
    """
    a = as_color(np.asarray(img_in, dtype=np.float32))
    b = as_color(np.asarray(img_out, dtype=np.float32))
    res = a - b
    if signed:
        return np.clip(0.5 + gain * res, 0.0, 1.0)
    return np.clip(gain * np.abs(res), 0.0, 1.0)