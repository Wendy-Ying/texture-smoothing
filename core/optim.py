"""Sparse linear-algebra helpers for energy-minimisation based smoothing.

Only ``Relative Total Variation`` needs these right now, but keeping them here
makes the algorithm file read like the equations in the lecture notes.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

DIRECT_LIMIT = 300_000  # unknowns; above this CG is used by "auto"


def weighted_laplacian_2d(wx: np.ndarray, wy: np.ndarray, shape: tuple[int, int]) -> sp.csr_matrix:
    """Build ``L = Cx^T diag(wx) Cx + Cy^T diag(wy) Cy``.

    ``wx``/``wy`` are the per-pixel weights of the forward differences along x/y
    (shape ``(H, W)``; the weight of the last row/column is ignored because the
    difference there is defined as zero).  ``L`` is the symmetric positive
    semi-definite 5-point Laplacian of the image grid.
    """
    h, w = shape
    wx = np.asarray(wx, dtype=np.float64)
    wy = np.asarray(wy, dtype=np.float64)
    if wx.shape != (h, w) or wy.shape != (h, w):
        raise ValueError(f"weight maps must have shape {(h, w)}")

    idx = np.arange(h * w, dtype=np.int64).reshape(h, w)
    rows, cols, vals = [], [], []

    # x direction: edge between (i, j) and (i, j + 1)
    k, k_next = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    w_edge = wx[:, :-1].ravel()
    rows += [k, k_next, k, k_next]
    cols += [k, k_next, k_next, k]
    vals += [w_edge, w_edge, -w_edge, -w_edge]

    # y direction: edge between (i, j) and (i + 1, j)
    k, k_next = idx[:-1, :].ravel(), idx[1:, :].ravel()
    w_edge = wy[:-1, :].ravel()
    rows += [k, k_next, k, k_next]
    cols += [k, k_next, k_next, k]
    vals += [w_edge, w_edge, -w_edge, -w_edge]

    L = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(h * w, h * w),
    )
    return L.tocsr()


def make_solver(A: sp.spmatrix, method: str = "auto", tol: float = 1e-5,
                maxiter: int | None = None) -> Callable[[np.ndarray], np.ndarray]:
    """Return a reusable ``b -> x`` solver for the SPD sparse matrix ``A``.

    ``method``
        ``"direct"`` : SuperLU factorisation, factorised once and reused
        ``"cg"``     : Jacobi-preconditioned conjugate gradient
        ``"auto"``   : direct for small systems, CG for large ones
    """
    n = A.shape[0]
    A = A.tocsr()
    if method == "auto":
        method = "direct" if n <= DIRECT_LIMIT else "cg"

    if method == "direct":
        factorised = spla.factorized(A.tocsc())
        return lambda b: factorised(np.asarray(b, dtype=np.float64))

    diag = np.asarray(A.diagonal(), dtype=np.float64).copy()
    diag[diag == 0] = 1.0
    M = spla.LinearOperator((n, n), matvec=lambda v: v / diag)

    def cg_solve(b: np.ndarray) -> np.ndarray:
        b = np.asarray(b, dtype=np.float64)
        x, info = spla.cg(A, b, rtol=tol, maxiter=maxiter, M=M)
        if info != 0:  # CG stalled -> fall back to the exact solver
            x = spla.spsolve(A.tocsc(), b)
        return x

    return cg_solve