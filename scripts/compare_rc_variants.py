"""Compare the Region Covariance variants: similarity model and search backend.

Three variants, all at the tuned medium preset (k=11, r=8, stride=2):

    model1/window   sigma-point embedding, exact (2r+1)^2 neighbourhood  [default]
    model2/window   Mahalanobis distance,  exact neighbourhood
    model1/kdtree   sigma-point embedding, global 64-NN via cKDTree

The two similarity models live on different distance scales (the Mahalanobis
metric amplifies differences by ~C^-1, about 500x larger here), so sigma is
**not** transferable: model 2 is run with sigma=0.4, calibrated so that it
removes the same amount of texture as model 1 with sigma=0.05.  Without that
calibration every Mahalanobis weight underflows and the output equals the input.

Outputs
-------
results/comparison/rc_variants.csv          quality + time per image
results/comparison/rc_variants_timing.csv   time vs image size
results/figures/rc_variants.png             (a) runtime, (b) quality

Usage::

    python scripts/compare_rc_variants.py
    python scripts/compare_rc_variants.py --no-timing
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algorithms.region_covariance import region_covariance_filter  # noqa: E402
from configs.params import COMPARISON_DIR, FIGURES_DIR, REFERENCE_DIR  # noqa: E402
from core.image_io import list_images, load_image, resize_max_side, resize_to_longest_side  # noqa: E402
from core.metrics import structure_preservation, texture_removal  # noqa: E402

VARIANTS = {
    "model1 / window": dict(model="sigma_points", backend="window", sigma=0.05),
    "model2 / window": dict(model="mahalanobis", backend="window", sigma=0.40),
    "model1 / kdtree": dict(model="sigma_points", backend="kdtree", sigma=0.05,
                            k_neighbors=64),
}
BASE = dict(patch_size=11, search_radius=8, stride=2)


def run_quality(images: list[Path], max_size: int) -> list[dict]:
    rows = []
    for path in images:
        img = resize_max_side(load_image(path), max_size)
        for name, kw in VARIANTS.items():
            region_covariance_filter(img, **BASE, **kw)          # warm-up
            t0 = time.perf_counter()
            out = region_covariance_filter(img, **BASE, **kw)
            secs = time.perf_counter() - t0
            rows.append(dict(image=path.stem, variant=name,
                             texture_removed=round(texture_removal(img, out), 4),
                             structure_preserved=round(structure_preservation(img, out), 4),
                             seconds=round(secs, 2)))
            print(f"{path.stem:>14s} {name:<16s} {secs:6.2f}s "
                  f"tex={rows[-1]['texture_removed']:.3f} struct={rows[-1]['structure_preserved']:.3f}")
    return rows


def run_timing(paths: list[Path], sizes: list[int]) -> list[dict]:
    rows = []
    for path in paths:
        full = load_image(path)
        for size in sizes:
            img = resize_to_longest_side(full, size)
            for name, kw in VARIANTS.items():
                t0 = time.perf_counter()
                region_covariance_filter(img, **BASE, **kw)
                secs = time.perf_counter() - t0
                rows.append(dict(image=path.stem, size=size, variant=name, seconds=round(secs, 2)))
                print(f"timing {path.stem} {size}px {name}: {secs:.2f}s")
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(q: list[dict], t: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.3))
    colors = {"model1 / window": "#1f77b4", "model2 / window": "#ff7f0e",
              "model1 / kdtree": "#2ca02c"}

    ax = axes[0]
    for name in VARIANTS:
        pts = [r for r in t if r["variant"] == name]
        if not pts:
            continue
        sizes = sorted({r["size"] for r in pts})
        vals = [st.mean([r["seconds"] for r in pts if r["size"] == s]) for s in sizes]
        ax.plot(sizes, vals, marker="o", label=name, color=colors[name])
    ax.set_xlabel("longest side of the input (px)")
    ax.set_ylabel("runtime (s)")
    ax.set_title("(a) cost of the three variants")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    names = list(VARIANTS)
    x = np.arange(len(names))
    tex = [st.mean([r["texture_removed"] for r in q if r["variant"] == n]) for n in names]
    stp = [st.mean([r["structure_preserved"] for r in q if r["variant"] == n]) for n in names]
    ax.bar(x - 0.19, tex, 0.36, label="texture removed", color="#4c72b0")
    ax.bar(x + 0.19, stp, 0.36, label="structure preserved", color="#dd8452")
    for i, (a, b) in enumerate(zip(tex, stp)):
        ax.text(i - 0.19, a + 0.01, f"{a:.3f}", ha="center", fontsize=7.5)
        ax.text(i + 0.19, b + 0.01, f"{b:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=8)
    ax.set_ylim(0, 1.12)
    ax.set_title("(b) quality on the 7 lecture photographs")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-size", type=int, default=256)
    parser.add_argument("--sizes", nargs="*", type=int, default=[192, 256, 320])
    parser.add_argument("--no-timing", action="store_true")
    args = parser.parse_args()

    images = [p for p in list_images(REFERENCE_DIR) if p.suffix.lower() == ".png"]
    print(f"quality run on {len(images)} images at {args.max_size}px")
    quality = run_quality(images, args.max_size)
    write_csv(quality, COMPARISON_DIR / "rc_variants.csv")

    timing: list[dict] = []
    if not args.no_timing:
        print("\ntiming sweep")
        timing = run_timing(images[:2], args.sizes)
        write_csv(timing, COMPARISON_DIR / "rc_variants_timing.csv")

    plot(quality, timing or [dict(variant=n, size=0, seconds=0) for n in VARIANTS],
         FIGURES_DIR / "rc_variants.png")

    print("\nmean over images:")
    for name in VARIANTS:
        rows = [r for r in quality if r["variant"] == name]
        print(f"  {name:<16s} tex={st.mean(r['texture_removed'] for r in rows):.3f} "
              f"struct={st.mean(r['structure_preserved'] for r in rows):.3f} "
              f"time={st.mean(r['seconds'] for r in rows):.2f}s")
    print("wrote", COMPARISON_DIR / "rc_variants.csv", "and", FIGURES_DIR / "rc_variants.png")


if __name__ == "__main__":
    main()