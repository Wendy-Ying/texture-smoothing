"""Batch evaluation: every algorithm x every image x every preset.

Writes two CSV files that feed both the report table and the figures::

    results/comparison/metrics.csv     quality / runtime per (image, algo, preset)
    results/comparison/timings.csv     runtime vs image size for the three methods

Usage::

    python scripts/run_benchmark.py                       # synthetic folder
    python scripts/run_benchmark.py --folder data/inputs  # your own images
    python scripts/run_benchmark.py --max-size 256 --quick
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algorithms import PRESET_NAMES, get_algorithm  # noqa: E402
from configs.params import COMPARE_ORDER, COMPARISON_DIR  # noqa: E402
from configs.params import OUTPUT_DIR, REFERENCE_PRESET  # noqa: E402
from core.image_io import (  # noqa: E402
    list_images, load_image, resize_max_side, resize_to_longest_side, save_image,
)
from core.metrics import (  # noqa: E402
    edge_preservation, psnr, residual_energy, ssim, structure_preservation, texture_removal,
)


def _gt_for(path: Path) -> Path | None:
    """``mosaic.png`` -> ``mosaic_gt.png`` if it exists."""
    candidate = path.with_name(f"{path.stem}_gt{path.suffix}")
    return candidate if candidate.exists() else None


def write_metrics(folder: Path, out_dir: Path, max_size: int, presets, algorithms,
                  tag: str = "") -> Path:
    images = [p for p in list_images(folder) if not p.stem.endswith("_gt")]
    if not images:
        raise SystemExit(f"no images found in {folder}")

    keys = list(algorithms)
    rows = []
    for path in images:
        img = load_image(path)
        if max_size:
            img = resize_max_side(img, max_size)
        gt_path = _gt_for(path)
        gt = load_image(gt_path) if gt_path else None
        if gt is not None and max_size:
            gt = resize_max_side(gt, max_size)

        for key in keys:
            algo = get_algorithm(key)
            for preset in presets:
                params = algo.resolve(preset)
                t0 = time.perf_counter()
                out = algo.run(img, **params)
                secs = time.perf_counter() - t0
                rows.append(dict(
                    image=path.stem,
                    size=f"{img.shape[1]}x{img.shape[0]}",
                    algorithm=key,
                    preset=preset,
                    seconds=round(secs, 4),
                    psnr=round(psnr(gt, out), 3) if gt is not None else "",
                    ssim=round(ssim(gt, out), 4) if gt is not None else "",
                    removed=round(residual_energy(img, out), 4),
                    texture_removed=round(texture_removal(img, out), 4),
                    structure_preserved=round(structure_preservation(img, out), 4),
                    edge_preserved=round(edge_preservation(img, out), 4),
                    params=" ".join(f"{k}={v}" for k, v in params.items()),
                ))
                quality = "" if gt is None else f"psnr={rows[-1]['psnr']:6.2f}"
                print(f"{path.stem:>10s} {key:>9s} {preset:>6s} {secs:6.2f}s {quality}")

                # keep the images of the reference preset so that the figures
                # can be rebuilt later without re-running anything
                if preset == REFERENCE_PRESET and out is not None:
                    save_image(OUTPUT_DIR / f"{path.stem}_{key}.png", out)

    out_path = out_dir / (f"metrics_{tag}.csv" if tag else "metrics.csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def write_timings(folder: Path, out_dir: Path, sizes, references) -> Path:
    images = [p for p in list_images(folder) if not p.stem.endswith("_gt")]
    if not images:
        raise SystemExit(f"no images found in {folder}")

    rows = []
    for path in images:
        full = load_image(path)
        print(f"timing source {path.name}: {full.shape[1]}x{full.shape[0]} px")
        for size in sizes:
            # resize_to_longest_side also up-scales, so every requested size is
            # really measured even when the source image is smaller
            img = resize_to_longest_side(full, size)
            for key in references:
                algo = get_algorithm(key)
                params = algo.resolve("medium")
                # one warm-up-free measurement is enough for a report figure
                t0 = time.perf_counter()
                algo.run(img, **params)
                rows.append(dict(image=path.stem, size=size, algorithm=key,
                                 seconds=round(time.perf_counter() - t0, 4)))
                print(f"timing {path.stem} {size}px {key}: {rows[-1]['seconds']:.2f}s")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "timings.csv"
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="batch benchmark for texture smoothing")
    parser.add_argument("--folder", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--tag", type=str, default="",
                        help="suffix for the CSV name, e.g. --tag reference -> metrics_reference.csv")
    parser.add_argument("--out", type=Path, default=COMPARISON_DIR)
    parser.add_argument("--max-size", type=int, default=384)
    parser.add_argument("--presets", nargs="*", default=list(PRESET_NAMES))
    parser.add_argument("--timing-folder", type=Path, default=Path("data/synthetic_large"),
                        help="images used for the runtime sweep (falls back to --folder)")
    parser.add_argument("--quick", action="store_true",
                        help="only the 'medium' preset and no timing sweep")
    parser.add_argument("--no-timings", action="store_true",
                        help="skip the timing sweep (use the existing timings.csv)")
    parser.add_argument("--timing-sizes", nargs="*", type=int, default=[128, 192, 256, 320, 384])
    args = parser.parse_args()

    presets = ["medium"] if args.quick else args.presets
    print("== quality / runtime table ==")
    metrics = write_metrics(args.folder, args.out, args.max_size, presets,
                            COMPARE_ORDER, tag=args.tag)
    print("written", metrics)

    if not args.quick and not args.no_timings:
        print("== timing sweep ==")
        timing_folder = args.timing_folder if args.timing_folder.is_dir() else args.folder
        timings = write_timings(timing_folder, args.out, args.timing_sizes, COMPARE_ORDER)
        print("written", timings)


if __name__ == "__main__":
    main()