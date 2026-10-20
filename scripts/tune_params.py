"""Grid-search the hyper-parameters of the three algorithms.

Why "iso-removal" and not "maximum PSNR"?
-----------------------------------------
Comparing raw quality numbers across algorithms is misleading: a stronger
setting always removes more texture and always damages the structure a little
more.  So for every trial we record

    texture_removed      (how much high-frequency content disappeared)
    structure_preserved  (how sharp the large-scale outline still is)

and later pick, for a fixed amount of texture removed, the configuration that
keeps the structure best.  Those winners become the light / medium / strong
presets in ``algorithms/registry.py``.

Usage
-----
    python scripts/tune_params.py                     # all three algorithms
    python scripts/tune_params.py --algo rtv
    python scripts/tune_params.py --images 5 --max-size 224
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algorithms.region_covariance import region_covariance_filter  # noqa: E402
from algorithms.rolling_guidance import rolling_guidance_filter  # noqa: E402
from algorithms.rtv import relative_total_variation  # noqa: E402
from configs.params import REFERENCE_DIR, RESULTS_DIR, SYNTHETIC_DIR  # noqa: E402
from core.image_io import list_images, load_image, resize_max_side  # noqa: E402
from core.metrics import (  # noqa: E402
    psnr, ssim, structure_preservation, texture_removal,
)

OUT_DIR = RESULTS_DIR / "tuning"

#: coarse grids - deliberately small enough to finish in ~10 minutes on CPU
GRIDS: dict[str, list[dict]] = {
    "rtv": [
        dict(lam=lam, sigma=sigma, n_iter=4)
        for lam, sigma in itertools.product(
            [3e-4, 5e-4, 8e-4, 1e-3, 2e-3, 3e-3], [2.0, 3.0, 4.0])
    ],
    "rgf": [
        dict(sigma_s=ss, sigma_r=sr, n_iter=4)
        for ss, sr in itertools.product([2.0, 3.0, 4.0, 5.0], [0.05, 0.1, 0.2, 0.3])
    ],
    "rc": [
        dict(patch_size=k, search_radius=r, sigma=sg, stride=2, model="sigma_points")
        for k, r, sg in itertools.product([7, 9, 11], [8, 12], [0.05, 0.15, 0.30])
    ],
}

RUNNERS = {
    "rtv": relative_total_variation,
    "rgf": rolling_guidance_filter,
    "rc": region_covariance_filter,
}


def load_reference(n: int, max_size: int) -> list[np.ndarray]:
    paths = [p for p in list_images(REFERENCE_DIR) if p.suffix.lower() == ".png"]
    images = []
    for path in paths[:n]:
        images.append(resize_max_side(load_image(path), max_size))
    if not images:
        raise SystemExit(f"no reference images in {REFERENCE_DIR}")
    return images


def run_grid(algo: str, images: list[np.ndarray]) -> list[dict]:
    rows = []
    total = len(GRIDS[algo])
    for i, params in enumerate(GRIDS[algo], 1):
        tex, struct, secs = [], [], []
        for image in images:
            t0 = time.perf_counter()
            out = RUNNERS[algo](image, **params)
            secs.append(time.perf_counter() - t0)
            tex.append(texture_removal(image, out))
            struct.append(structure_preservation(image, out))
        params_txt = " ".join(f"{k}={v}" for k, v in params.items())
        row = dict(algorithm=algo, params=params_txt,
                   texture_removed=round(float(np.mean(tex)), 4),
                   structure_preserved=round(float(np.mean(struct)), 4),
                   structure_std=round(float(np.std(struct)), 4),
                   seconds=round(float(np.mean(secs)), 3))
        rows.append(row)
        print(f"[{algo} {i:>2}/{total}] {params_txt:<58s} "
              f"tex={row['texture_removed']:.3f} struct={row['structure_preserved']:.3f} "
              f"({row['seconds']:.2f}s)")
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(algo: str, rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tex = np.array([r["texture_removed"] for r in rows])
    struct = np.array([r["structure_preserved"] for r in rows])
    secs = np.array([r["seconds"] for r in rows])

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    sc = ax.scatter(tex, struct, c=secs, cmap="viridis", s=55,
                    edgecolor="white", linewidth=0.6)
    ax.set_xlabel("texture removed  (higher = more texture gone)")
    ax.set_ylabel("structure preserved  (higher = outline kept)")
    ax.set_title(f"{algo.upper()} - parameter sweep "
                 f"({len(rows)} configurations, mean over images)")
    ax.grid(alpha=0.3)
    fig.colorbar(sc, label="runtime (s)")
    # mark the Pareto frontier (more removal, better structure)
    order = np.argsort(tex)
    best = -1.0
    for idx in order:
        if struct[idx] > best:
            best = struct[idx]
            ax.annotate(f"{rows[idx]['params']}", (tex[idx], struct[idx]),
                        fontsize=5.5, xytext=(3, 4), textcoords="offset points",
                        color="#333333")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="hyper-parameter sweep")
    parser.add_argument("--algo", default="all", choices=["all", "rtv", "rgf", "rc"])
    parser.add_argument("--images", type=int, default=5,
                        help="how many lecture images to average over")
    parser.add_argument("--max-size", type=int, default=224)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    images = load_reference(args.images, args.max_size)
    print(f"sweep on {len(images)} images, longest side {args.max_size}px\n")

    algos = ["rtv", "rgf", "rc"] if args.algo == "all" else [args.algo]
    for algo in algos:
        rows = run_grid(algo, images)
        args.out.mkdir(parents=True, exist_ok=True)
        csv_path = args.out / f"trials_{algo}.csv"
        write_csv(rows, csv_path)
        plot(algo, rows, args.out / f"tune_{algo}.png")
        print(f"  -> {csv_path}\n")


if __name__ == "__main__":
    main()