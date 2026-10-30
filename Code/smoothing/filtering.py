"""Filtering primitives shared by the texture-smoothing algorithms.

Implemented with NumPy/SciPy only (no OpenCV), so every algorithm in
``algorithms/`` runs with a minimal install and is easy to read.

All functions accept grayscale ``(H, W)`` or colour ``(H, W, C)`` float arrays and
return the same shape.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


# --------------------------------------------------------------------------- #
# padding helpers
# --------------------------------------------------------------------------- #
def pad_image(img: np.ndarray, ry: int, rx: int | None = None, mode: str = "reflect") -> np.ndarray:
    """Pad the first two axes. Falls back to 'edge' when the image is too small
    for a proper reflection."""
    rx = ry if rx is None else rx
    h, w = img.shape[:2]
    if ry >= h or rx >= w:
        mode = "edge"
    pad = ((ry, ry), (rx, rx)) + ((0, 0),) * (img.ndim - 2)
    return np.pad(img, pad, mode=mode)


# --------------------------------------------------------------------------- #
# Gaussian / box smoothing
# --------------------------------------------------------------------------- #


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur (per channel, border replicated)."""
    arr = np.asarray(img, dtype=np.float32)
    if sigma <= 0:
        return arr.copy()
    sigma_axes = (sigma, sigma) + (0,) * (arr.ndim - 2)
    return ndimage.gaussian_filter(arr, sigma=sigma_axes, mode="nearest").astype(np.float32)


def box_blur(img: np.ndarray, radius: int) -> np.ndarray:
    """Mean filter over a ``(2*radius+1)^2`` window, border replicated.

    Used to obtain window sums (e.g. region covariance descriptors) in O(1)
    per pixel instead of looping over the window.
    """
    arr = np.asarray(img, dtype=np.float32)
    if radius <= 0:
        return arr.copy()
    size = (2 * radius + 1,) * 2 + (1,) * (arr.ndim - 2)
    return ndimage.uniform_filter(arr, size=size, mode="nearest").astype(np.float32)


# --------------------------------------------------------------------------- #
# finite differences
# --------------------------------------------------------------------------- #
def _axis_slice(arr: np.ndarray, axis: int, a, b) -> tuple:
    """``arr[..., a:b, ...]`` for an arbitrary ``axis`` (works for 2D and 3D)."""
    index = [slice(None)] * arr.ndim
    index[axis] = slice(a, b)
    return tuple(index)


def _forward_diff(img: np.ndarray, axis: int) -> np.ndarray:
    """Forward difference along ``axis``; the last slice along it is set to 0.

    Slicing with an explicit ``axis`` (instead of ``img[..., :, :-1]``) matters:
    the latter would difference the *colour* axis of an ``(H, W, 3)`` image.
    """
    arr = np.asarray(img, dtype=np.float32)
    out = np.zeros_like(arr)
    if arr.shape[axis] < 2:
        return out
    out[_axis_slice(arr, axis, 0, -1)] = (
        arr[_axis_slice(arr, axis, 1, None)] - arr[_axis_slice(arr, axis, 0, -1)]
    )
    return out


def forward_diff_x(img: np.ndarray) -> np.ndarray:
    """Forward difference along x, last column set to 0 (Neumann-ish border)."""
    return _forward_diff(img, axis=1)


def forward_diff_y(img: np.ndarray) -> np.ndarray:
    """Forward difference along y, last row set to 0."""
    return _forward_diff(img, axis=0)


def _central_diff(img: np.ndarray, axis: int) -> np.ndarray:
    """Central difference along ``axis`` (0 = y, 1 = x), one-sided at the border.

    Written out instead of using ``scipy.ndimage.sobel`` because sobel also
    smooths along the *other* axes, which would mix colour channels.
    """
    arr = np.asarray(img, dtype=np.float32)
    out = np.zeros_like(arr)
    if arr.shape[axis] < 2:
        return out

    def sl(a, b):
        return _axis_slice(arr, axis, a, b)

    out[sl(1, -1)] = 0.5 * (arr[sl(2, None)] - arr[sl(None, -2)])
    out[sl(0, 1)] = arr[sl(1, 2)] - arr[sl(0, 1)]
    out[sl(-1, None)] = arr[sl(-1, None)] - arr[sl(-2, -1)]
    return out


def central_diff_x(img: np.ndarray) -> np.ndarray:
    return _central_diff(img, axis=1)


def central_diff_y(img: np.ndarray) -> np.ndarray:
    return _central_diff(img, axis=0)


# --------------------------------------------------------------------------- #
# joint bilateral filter
# --------------------------------------------------------------------------- #
def joint_bilateral_filter(
    src: np.ndarray,
    guidance: np.ndarray,
    sigma_s: float = 8.0,
    sigma_r: float = 0.05,
    radius: int | None = None,
    stride: int = 1,
) -> np.ndarray:
    """Joint (cross) bilateral filter.

    ``src``      : image that is filtered
    ``guidance`` : image that drives the range weights (range distance is summed
                   over the guidance channels)

    ``stride > 1`` subsamples the neighbourhood for speed (a documented
    approximation used by the interactive UI on large images).
    """
    src = np.asarray(src, dtype=np.float32)
    guidance = np.asarray(guidance, dtype=np.float32)
    squeeze = src.ndim == 2
    if squeeze:
        src = src[..., None]
    if guidance.ndim == 2:
        guidance = guidance[..., None]

    h, w, n_ch = src.shape
    if radius is None:
        radius = max(1, int(round(2.5 * sigma_s)))
    stride = max(1, int(stride))

    src_pad = pad_image(src, radius, radius)
    g_pad = pad_image(guidance, radius, radius)

    acc = np.zeros((h, w, n_ch), dtype=np.float32)
    w_sum = np.zeros((h, w, 1), dtype=np.float32)

    inv_2ss = 1.0 / (2.0 * sigma_s ** 2) if sigma_s > 0 else 0.0
    inv_2sr = 1.0 / (2.0 * max(sigma_r, 1e-8) ** 2)

    offsets = range(-radius, radius + 1, stride)
    if (radius % stride) != 0:  # make sure the centre offset is included
        offsets = list(range(-radius, radius + 1, stride)) + [0]

    for dy in offsets:
        src_row = src_pad[radius + dy: radius + dy + h]
        g_row = g_pad[radius + dy: radius + dy + h]
        for dx in offsets:
            g_shift = g_row[:, radius + dx: radius + dx + w]
            diff = g_shift - guidance
            d2 = np.einsum("hwc,hwc->hw", diff, diff)
            weight = np.exp(-(dx * dx + dy * dy) * inv_2ss - d2 * inv_2sr)
            weight = weight[..., None]
            acc += weight * src_row[:, radius + dx: radius + dx + w]
            w_sum += weight

    out = acc / np.maximum(w_sum, 1e-12)
    return out[..., 0] if squeeze else out
