"""Relative Total Variation (RTV) texture smoothing.

Reference
---------
L. Xu, Q. Yan, Y. Xia, J. Jia,
"Structure Extraction from Texture via Relative Total Variation",
ACM SIGGRAPH Asia 2012.                        (lecture W3, slides 10-79)

Energy
------
    E(S) = sum_p (S_p - I_p)^2
           + lam * sum_p [ D_x(p) / (K_x(p) + eps) + D_y(p) / (K_y(p) + eps) ]

    D_x(p) = sum_{q in R(p)} g_{p,q} * |dS_x(q)|     window total variation
    K_x(p) = | sum_{q in R(p)} g_{p,q} * dS_x(q) |   window inherent variation

Following the lecture (W3 slides 25-29) the ratio is decomposed into a quadratic
term and a frozen non-linear weight,

    D_x(p)/(K_x(p)+eps)  ~=  u_{x,q} * w_{x,q} * (dS_x(q))^2
    u_{x,q} = sum_{p in R(q)} g_{p,q} / (K_x(p) + eps)    (= Gaussian blur of 1/(K_x+eps))
    w_{x,q} = 1 / (|dS_x(q)| + eps_s)

so one iteration is an IRLS step that only needs a sparse linear solve

    (I + lam * L) * s = i,      L = Cx^T Ux Wx Cx + Cy^T Uy Wy Cy
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from smoothing.filtering import forward_diff_x, forward_diff_y, gaussian_blur
from smoothing.optim import make_solver, weighted_laplacian_2d


def relative_total_variation(
    img: np.ndarray,
    lam: float = 0.015,
    sigma: float = 3.0,
    eps: float = 1e-3,
    eps_s: float = 1e-4,
    n_iter: int = 4,
    solver: str = "auto",
    share_weights: bool = True,
) -> np.ndarray:
    """Texture smoothing via Relative Total Variation.

    Parameters
    ----------
    lam : float
        Smoothing strength (the ``lambda`` of the energy).  Larger -> flatter.
    sigma : float
        Standard deviation of the Gaussian window ``g_{p,q}`` that defines the
        region ``R(p)`` around each pixel (typically 1 - 5).
    eps, eps_s : float
        Small constants that keep the two non-linear denominators away from 0.
    n_iter : int
        Number of IRLS iterations (3 - 5 is usually enough).
    solver : {"auto", "direct", "cg"}
        Sparse linear solver used for every IRLS step.
    share_weights : bool
        ``True``  : the per-channel weights are averaged, so all channels share
                    one linear system (one factorisation, ~3x faster).
        ``False`` : every channel gets its own system (closer to solving the
                    energy channel by channel).
    """
    img = np.asarray(img, dtype=np.float64)
    single = img.ndim == 2
    work = img[..., None] if single else img
    h, w, n_ch = work.shape
    n_pix = h * w

    S = work.copy()

    for _ in range(max(1, int(n_iter))):
        # ---- derivatives of the current estimate ------------------------- #
        dx = forward_diff_x(S)
        dy = forward_diff_y(S)

        # ---- K (window inherent variation) ------------------------------- #
        # the window total variation D is already folded into the u/w
        # quadratic surrogate below (slides 26-27), so only K is needed here
        Kx = np.abs(gaussian_blur(dx, sigma))
        Ky = np.abs(gaussian_blur(dy, sigma))

        # ---- u (region weighted) and w (edge weighted) ------------------- #
        ux = gaussian_blur(1.0 / (Kx + eps), sigma)
        uy = gaussian_blur(1.0 / (Ky + eps), sigma)
        wx = 1.0 / (np.abs(dx) + eps_s)
        wy = 1.0 / (np.abs(dy) + eps_s)

        ax = ux * wx  # shape (H, W, C)
        ay = uy * wy

        if share_weights or n_ch == 1:
            ax_m, ay_m = ax.mean(axis=2), ay.mean(axis=2)
            L = weighted_laplacian_2d(ax_m, ay_m, (h, w))
            A = (sp.identity(n_pix, format="csr") + lam * L).tocsr()
            solve = make_solver(A, method=solver)
            for c in range(n_ch):
                S[..., c] = solve(work[..., c].ravel()).reshape(h, w)
        else:
            for c in range(n_ch):
                L = weighted_laplacian_2d(ax[..., c], ay[..., c], (h, w))
                A = (sp.identity(n_pix, format="csr") + lam * L).tocsr()
                S[..., c] = make_solver(A, method=solver)(
                    work[..., c].ravel()).reshape(h, w)

    S = np.clip(S, 0.0, 1.0).astype(np.float32)
    return S[..., 0] if single else S