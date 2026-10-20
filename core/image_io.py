"""Image I/O helpers.

Only Pillow + NumPy are required here, so the algorithms stay dependency-light
and runnable without OpenCV.

Conventions used everywhere in this project
-------------------------------------------
* grayscale image : ``np.ndarray`` of shape ``(H, W)``
* colour image    : ``np.ndarray`` of shape ``(H, W, 3)``, RGB order
* dtype/value     : ``float32`` inside ``[0, 1]`` (uint8 only at the I/O border)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMG_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def to_float(img: np.ndarray) -> np.ndarray:
    """uint8/float -> float32 in [0, 1]."""
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    return np.clip(arr.astype(np.float32), 0.0, 1.0)


def to_uint8(img: np.ndarray) -> np.ndarray:
    """float in [0, 1] -> uint8."""
    return (np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def ensure_float01(img: np.ndarray) -> np.ndarray:
    """Normalise anything that looks like an image to float32 in [0, 1].

    Widgets such as ``gradio.Image(type="numpy")`` hand over ``uint8`` data in
    ``[0, 255]``; the algorithms all expect float data in ``[0, 1]``.
    """
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    arr = arr.astype(np.float32)
    if arr.size and float(np.nanmax(arr)) > 1.0 + 1e-6:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def load_image(path: str | Path, gray: bool = False) -> np.ndarray:
    """Load an image as float32 in [0, 1] (RGB by default, L if ``gray``)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        im = im.convert("L" if gray else "RGB")
        arr = np.asarray(im, dtype=np.uint8)
    return to_float(arr)


def save_image(path: str | Path, img: np.ndarray) -> Path:
    """Save a float image. Parent folders are created on demand."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint8(img)).save(path)
    return path


def to_gray(img: np.ndarray) -> np.ndarray:
    """RGB -> luminance grayscale (Rec. 601), no-op for gray input."""
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    return arr[..., 0] * 0.299 + arr[..., 1] * 0.587 + arr[..., 2] * 0.114


def as_color(img: np.ndarray) -> np.ndarray:
    """Gray -> RGB, no-op for colour input. Used for side-by-side display."""
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 3:
        return arr
    return np.repeat(arr[..., None], 3, axis=2)


def resize_to_longest_side(img: np.ndarray, size: int) -> np.ndarray:
    """Resize so that the longest side is exactly ``size`` (up- or down-scaling)."""
    arr = ensure_float01(img)
    h, w = arr.shape[:2]
    scale = float(size) / float(max(h, w))
    if abs(scale - 1.0) < 1e-9:
        return arr
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    gray = arr.ndim == 2
    pil = Image.fromarray(to_uint8(arr), mode="L" if gray else "RGB")
    pil = pil.resize((new_w, new_h), Image.LANCZOS)
    out = np.asarray(pil, dtype=np.uint8)
    return to_float(out if gray else np.stack([out[..., c] for c in range(out.shape[2])], axis=-1))


def resize_max_side(img: np.ndarray, max_side: int | None) -> np.ndarray:
    """Downscale so that the longest side is <= ``max_side`` (keeps aspect ratio)."""
    arr = ensure_float01(img)
    if not max_side or max_side <= 0:
        return arr
    h, w = arr.shape[:2]
    if max(h, w) <= max_side:
        return arr
    scale = max_side / float(max(h, w))
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    gray = arr.ndim == 2
    pil = Image.fromarray(to_uint8(arr), mode="L" if gray else "RGB")
    pil = pil.resize((new_w, new_h), Image.LANCZOS)
    out = np.asarray(pil, dtype=np.uint8)
    if gray:
        return to_float(out)
    return to_float(np.stack([out[..., c] for c in range(out.shape[2])], axis=-1))


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTENSIONS)