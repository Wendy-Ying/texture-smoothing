"""Rolling Guidance Filter (RGF) texture smoothing.

Reference
---------
Q. Zhang, X. Shen, L. Xu, J. Jia,
"Rolling Guidance Filter", ECCV 2014.          (lecture W3, slides 122-159)

Algorithm (lecture W3 slide 128: "our main algorithm has only 1 line of code")
---------------------------------------------------------------------------
Step 1 - small structure removal:  J^0 = G_{sigma_s} * I   (Gaussian filter)
Step 2 - edge recovery (repeated): J^{n+1} = JBF(src = I, guide = J^n; sigma_s, sigma_r)

The joint bilateral filter keeps samples that are close to the *current*
guidance, so small structures (texture) that were wiped out by the Gaussian
blur never come back, while large structures (edges present in the guidance)
are recovered.
"""

from __future__ import annotations

import numpy as np

from smoothing.filtering import gaussian_blur, joint_bilateral_filter


def rolling_guidance_filter(
    img: np.ndarray,
    sigma_s: float = 3.0,
    sigma_r: float = 0.05,
    n_iter: int = 4,
    radius: int | None = None,
    stride: int = 1,
) -> np.ndarray:
    """Rolling guidance filter.

    Parameters
    ----------
    sigma_s : float
        Spatial standard deviation; also the scale of the structures that are
        removed in step 1 (structures of size about ``sigma_s`` disappear).
    sigma_r : float
        Range standard deviation of the joint bilateral filter (in [0, 1] image
        units).  Larger -> stronger smoothing.
    n_iter : int
        Number of rolling iterations (3 - 5 in the paper).
    radius : int, optional
        Spatial support of the joint bilateral filter.  Defaults to
        ``round(2.5 * sigma_s)``.
    stride : int
        Neighbourhood sub-sampling factor of the joint bilateral filter
        (``1`` = exact, larger = faster but approximate).
    """
    img = np.asarray(img, dtype=np.float32)
    radius = max(1, int(round(2.5 * sigma_s))) if radius is None else int(radius)

    guide = gaussian_blur(img, sigma_s)                      # step 1
    for _ in range(max(1, int(n_iter))):                     # step 2
        guide = joint_bilateral_filter(
            src=img, guidance=guide, sigma_s=sigma_s, sigma_r=sigma_r,
            radius=radius, stride=stride,
        )
    return np.clip(guide, 0.0, 1.0)