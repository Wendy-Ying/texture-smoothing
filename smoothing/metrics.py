"""Quantitative measures used for the comparison table / figures.

* ``psnr`` / ``ssim``      : fidelity w.r.t. a structure-only ground truth
                             (synthetic data has one; natural images do not).
* ``residual_energy``      : how much energy was removed, useful without GT.
* ``edge_preservation``    : gradient magnitude ratio in high-gradient regions.
                             Careful on heavily textured photos: the strongest
                             gradients there are mostly *texture*, so a low value
                             means "texture removed", not "structure destroyed".
* ``texture_removal`` / ``structure_preservation`` : no-reference pair used for
                             the real photos, where no ground truth exists.
* ``Timer``                : wall-clock helper shared by all scripts.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from smoothing.filtering import central_diff_x, central_diff_y, gaussian_blur
from smoothing.image_io import to_gray


def mse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.mean((a - b) ** 2))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR in dB for data in [0, 1]. Returns ``inf`` for identical inputs."""
    err = mse(a, b)
    if err <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10(1.0 / err))


def ssim(a: np.ndarray, b: np.ndarray, sigma: float = 1.5, window: int = 11) -> float:
    """Mean SSIM (Wang et al. 2004) with a Gaussian window, data in [0, 1].

    Implemented directly so that the reported number does not depend on a
    specific scikit-image version.
    """
    x = to_gray(np.asarray(a, dtype=np.float32))
    y = to_gray(np.asarray(b, dtype=np.float32))

    def blur(im):
        return ndimage.gaussian_filter(im.astype(np.float64), sigma=sigma, mode="nearest")

    mu_x, mu_y = blur(x), blur(y)
    mu_xx, mu_yy, mu_xy = blur(x * x), blur(y * y), blur(x * y)
    sigma_xx = mu_xx - mu_x * mu_x
    sigma_yy = mu_yy - mu_y * mu_y
    sigma_xy = mu_xy - mu_x * mu_y

    c1 = (0.01 * 1.0) ** 2
    c2 = (0.03 * 1.0) ** 2
    num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_xx + sigma_yy + c2)
    return float(np.mean(num / den))


def residual_energy(img_in: np.ndarray, img_out: np.ndarray) -> float:
    """Fraction of the input's deviation from its mean that was removed."""
    a = to_gray(np.asarray(img_in, dtype=np.float32)).astype(np.float64)
    b = to_gray(np.asarray(img_out, dtype=np.float32)).astype(np.float64)
    base = np.mean(a)
    num = np.sqrt(np.mean((a - b) ** 2))
    den = np.sqrt(np.mean((a - base) ** 2)) + 1e-12
    return float(num / den)


def _zero_mean(gray: np.ndarray) -> np.ndarray:
    x = gray.astype(np.float64)
    return x - float(x.mean())


def texture_removal(img_in: np.ndarray, img_out: np.ndarray, sigma: float = 2.0) -> float:
    """Fraction of the high-frequency content that the filter removed.

    The texture of a photo lives in the high-pass band; this returns
    ``1 - ||HP(out)|| / ||HP(in)||``.  ``1.0`` = all texture gone,
    ``0.0`` = the filter changed nothing.  It is a **no-reference** measure and
    says nothing about whether the structure survived - always read it together
    with :func:`structure_distortion`.
    """
    a = _zero_mean(to_gray(np.asarray(img_in, dtype=np.float32)))
    b = _zero_mean(to_gray(np.asarray(img_out, dtype=np.float32)))
    hp_a = a - gaussian_blur(a, sigma)
    hp_b = b - gaussian_blur(b, sigma)
    return float(1.0 - np.sqrt(np.mean(hp_b ** 2)) / (np.sqrt(np.mean(hp_a ** 2)) + 1e-12))


def structure_preservation(img_in: np.ndarray, img_out: np.ndarray, blur: float = 3.0,
                            percentile: float = 90.0) -> float:
    """How sharp the *large-scale* edges still are after the filtering.

    The edge mask is taken from a blurred copy of the input, so it contains the
    object outlines and the big tonal boundaries - not the fine texture.  The
    value is ``mean|grad(out)| / mean|grad(in)|`` on that mask:
    ``1.0`` = the outline is untouched, smaller = the outline was blurred away.

    No-reference.  Like every "preservation" measure it is trivially 1.0 for a
    filter that does nothing, so it must always be read together with
    :func:`texture_removal` - see ``no_reference.png``.
    """
    a = to_gray(np.asarray(img_in, dtype=np.float32))
    b = to_gray(np.asarray(img_out, dtype=np.float32))
    a_s = gaussian_blur(a, blur)
    b_s = gaussian_blur(b, blur)

    def grad(x):
        x = x.astype(np.float64)
        return np.hypot(central_diff_x(x), central_diff_y(x))

    ga, gb = grad(a_s), grad(b_s)
    mask = ga >= np.percentile(ga, percentile)
    if not mask.any():
        return float("nan")
    return float(np.mean(gb[mask]) / (np.mean(ga[mask]) + 1e-12))


def edge_preservation(img_in: np.ndarray, img_out: np.ndarray, percentile: float = 90.0) -> float:
    """Ratio of output/input gradient magnitude on the strongest 10% input edges.

    ~1.0 -> structures preserved, << 1 -> structure was smoothed away.
    """
    a = to_gray(np.asarray(img_in, dtype=np.float32)).astype(np.float64)
    b = to_gray(np.asarray(img_out, dtype=np.float32)).astype(np.float64)

    def grad_mag(im):
        im = im.astype(np.float32)
        return np.hypot(central_diff_x(im), central_diff_y(im))

    ga, gb = grad_mag(a), grad_mag(b)
    thr = np.percentile(ga, percentile)
    mask = ga >= thr
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(gb[mask]) / (np.mean(ga[mask]) + 1e-12))
