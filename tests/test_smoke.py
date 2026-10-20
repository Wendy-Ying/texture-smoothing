"""Smoke / sanity tests.

Runnable either with pytest or directly::

    .venv\\Scripts\\python.exe tests\\test_smoke.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algorithms import ALGORITHMS  # noqa: E402
from core.filtering import gaussian_blur, joint_bilateral_filter  # noqa: E402
from core.image_io import ensure_float01, resize_max_side, to_gray  # noqa: E402
from core.metrics import edge_preservation, psnr, residual_energy, ssim  # noqa: E402
from core.optim import weighted_laplacian_2d  # noqa: E402
from core.visualize import contact_sheet, detail_layer  # noqa: E402


def _test_image(h: int = 64, w: int = 64, seed: int = 0) -> np.ndarray:
    """Smooth structure + strong texture, deterministic."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    structure = 0.5 + 0.4 * np.sin(xx / 12.0) * np.cos(yy / 15.0)
    texture = 0.35 * np.sin(xx * 2.1) * np.sin(yy * 1.7) + 0.15 * rng.standard_normal((h, w))
    img = np.clip(structure + texture, 0, 1).astype(np.float32)
    return np.stack([img, img, img], axis=2)


def test_filtering_preserves_constant():
    flat = np.full((32, 32, 3), 0.42, dtype=np.float32)
    for out in (gaussian_blur(flat, 2.0), joint_bilateral_filter(flat, flat, 4.0, 0.1)):
        assert np.allclose(out, flat, atol=1e-5), "flat regions must stay flat"


def test_laplacian_is_symmetric_psd():
    rng = np.random.default_rng(0)
    wx, wy = rng.random((10, 12)), rng.random((10, 12))
    L = weighted_laplacian_2d(wx, wy, (10, 12))
    assert (abs(L - L.T) > 1e-12).nnz == 0
    assert np.allclose(L.toarray().sum(axis=1), 0, atol=1e-10)


def test_every_algorithm_reduces_texture_and_runs():
    img = _test_image()
    for key in ("rgf", "rtv", "rc"):
        algo = ALGORITHMS[key]
        params = algo.resolve("medium")
        out = algo.run(img, **params)
        assert out.shape == img.shape, f"{key}: shape changed"
        assert np.isfinite(out).all(), f"{key}: non-finite output"
        assert out.min() >= -1e-6 and out.max() <= 1 + 1e-6, f"{key}: out of range"
        # the high-frequency content must go down
        assert residual_energy(img, out) > 0.05, f"{key}: nothing was removed"
        assert np.isfinite(edge_preservation(img, out))


def test_uint8_input_matches_float_input():
    """Regression: a UI widget hands over uint8 [0, 255], not float [0, 1]."""
    img = _test_image(48, 48)
    uint8 = (img * 255.0 + 0.5).astype(np.uint8)
    algo = ALGORITHMS["rgf"]
    params = algo.resolve("medium")
    from_uint8 = algo.run(resize_max_side(uint8, 48), **params)
    from_float = algo.run(resize_max_side(img, 48), **params)
    # 8-bit quantisation alone changes the result by up to 1/255, so the
    # tolerance is loose on purpose; the failure mode we guard against is the
    # whole image collapsing to white/black.
    assert np.abs(from_uint8 - from_float).max() < 0.02, "uint8 input was not normalised"
    assert from_uint8.std() > 1e-3, "output collapsed to a constant"
    assert from_uint8.max() < 0.999, "output collapsed to white"


def test_no_reference_metrics():
    """texture_removal / structure_preservation must react in opposite directions."""
    from core.metrics import structure_preservation, texture_removal

    structure = _test_image(64, 64)
    structure = gaussian_blur(structure, 6.0)          # keep only the coarse part
    texture = 0.3 * np.sin(np.arange(64)[None, :] * 2.4)[..., None] * np.ones((64, 64, 3))
    img = np.clip(structure + texture, 0, 1).astype(np.float32)

    assert abs(texture_removal(img, img)) < 1e-9
    assert abs(structure_preservation(img, img) - 1.0) < 1e-6

    strong_blur = gaussian_blur(img, 3.0)
    assert texture_removal(img, strong_blur) > 0.5, "blur should remove the texture"
    assert structure_preservation(img, strong_blur) < 0.95, "blur should soften the outline"


def test_metrics_behave():
    img = _test_image()
    assert psnr(img, img) == float("inf")
    assert abs(ssim(img, img) - 1.0) < 1e-6, ssim(img, img)
    noisy = np.clip(img + 0.1, 0, 1)
    assert 0 < ssim(img, noisy) < 1


def test_visualisation_runs():
    img = _test_image(32, 32)
    sheet = contact_sheet([("a", img), ("b", detail_layer(img, img))], cols=2)
    assert sheet.size[0] > 0 and sheet.size[1] > 0


def run_all() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(tests)} tests passed")


if __name__ == "__main__":
    run_all()