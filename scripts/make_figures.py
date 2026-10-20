"""Build the figures used in the report and the slides.

Reads what ``scripts/run_benchmark.py`` left behind::

    results/comparison/metrics*.csv     one CSV per dataset (synthetic / reference)
    results/comparison/timings.csv
    results/comparison/outputs/*.png

and writes::

    results/figures/comparison_<image>.png    visual grid per test image
    results/figures/quality.png               PSNR / SSIM vs the structure GT
    results/figures/no_reference.png          texture-removed vs structure-error
                                              on the real photos (no GT)
    results/figures/runtime.png               runtime vs image size

Usage::

    python scripts/make_figures.py
    python scripts/make_figures.py --folders data/synthetic data/reference
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algorithms import get_algorithm  # noqa: E402
from configs.params import (  # noqa: E402
    COMPARE_ORDER, COMPARISON_DIR, FIGURES_DIR, OUTPUT_DIR,
    INPUT_DIR, REFERENCE_DIR, REFERENCE_PRESET, SYNTHETIC_DIR,
)
from core.image_io import list_images, load_image  # noqa: E402
from core.visualize import contact_sheet  # noqa: E402


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


#: the aggregate plots only use the two fixed datasets - the author's own photo
#: is shown as its own comparison grid, so that all reported averages keep the
#: same image set as in the report
PLOT_METRICS = ("metrics_synthetic.csv", "metrics_reference.csv")


def _read_all_metrics(glob: str) -> list[dict]:
    rows: list[dict] = []
    for name in PLOT_METRICS:
        rows += _read_csv(COMPARISON_DIR / name)
    return rows


# --------------------------------------------------------------------------- #
# 1. one visual grid per test image
# --------------------------------------------------------------------------- #
def comparison_sheets(folder: Path, out_dir: Path, algorithms) -> list[Path]:
    written = []
    order = list(algorithms)
    for path in list_images(folder):
        if path.stem.endswith("_gt"):
            continue
        items = [("input", load_image(path))]
        gt = folder / f"{path.stem}_gt{path.suffix}"
        if gt.exists():
            items.append(("ground-truth structure", load_image(gt)))
        for key in order:
            out_file = OUTPUT_DIR / f"{path.stem}_{key}.png"
            if out_file.exists():
                items.append((get_algorithm(key).name.split(" (")[0], load_image(out_file)))
        if len(items) < 3:
            continue  # nothing was run on this image yet
        # input + 3 methods -> 2x2; input + GT + 3 methods -> 3 columns
        cols = 2 if len(items) == 4 else (3 if len(items) <= 6 else 4)
        sheet = contact_sheet(items, cols=cols, cell=256)
        target = out_dir / f"comparison_{path.stem}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(target)
        written.append(target)
    return written


# --------------------------------------------------------------------------- #
# 2. quantitative plots
# --------------------------------------------------------------------------- #
def _grouped_bars(ax, rows, images, combos, metric, ylabel):
    width = 0.8 / max(len(combos), 1)
    x = np.arange(len(images))
    for j, (key, preset) in enumerate(combos):
        vals = []
        for image in images:
            # an empty preset means "do not filter by preset" (no-reference plot)
            hit = [r for r in rows if r["image"] == image and r["algorithm"] == key
                   and (not preset or r["preset"] == preset)]
            vals.append(float(hit[0][metric]) if hit else np.nan)
        ax.bar(x + (j - (len(combos) - 1) / 2) * width, vals, width,
               label=f"{key} / {preset}" if preset else key)
    ax.set_xticks(x)
    ax.set_xticklabels(images, rotation=15)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)


def quality_plot(rows: list[dict], out_dir: Path) -> Path | None:
    """PSNR / SSIM against the structure ground truth (synthetic pairs only)."""
    rows = [r for r in rows if r.get("psnr")]
    if not rows:
        return None

    images = sorted({r["image"] for r in rows})
    presets = sorted({r["preset"] for r in rows})
    combos = [(key, preset) for key in COMPARE_ORDER for preset in presets]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, metric, label in ((axes[0], "psnr", "PSNR (dB)"), (axes[1], "ssim", "SSIM")):
        _grouped_bars(ax, rows, images, combos, metric, label)
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle("Fidelity to the structure ground truth (synthetic images, higher is better)")
    fig.tight_layout()
    target = out_dir / "quality.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=160)
    plt.close(fig)
    return target


def no_reference_plot(rows: list[dict], out_dir: Path) -> Path | None:
    """Real photos have no GT: compare texture removal against structure change."""
    rows = [r for r in rows if not r.get("psnr") and r.get("preset") == REFERENCE_PRESET]
    rows = [r for r in rows if r.get("texture_removed")]
    if not rows:
        return None

    images = sorted({r["image"] for r in rows})
    algorithms = [k for k in COMPARE_ORDER if any(r["algorithm"] == k for r in rows)]
    combos = [(key, "") for key in algorithms]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    _grouped_bars(axes[0], rows, images, combos, "texture_removed",
                  "removed high-frequency energy\n(higher = more texture gone)")
    _grouped_bars(axes[1], rows, images, combos, "structure_preserved",
                  "large-scale edge preservation\n(higher = outline kept sharp)")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"No-reference comparison on the real images ({REFERENCE_PRESET} preset, "
                 f"no ground truth). A filter that changes nothing scores 0 / 1.0 "
                 f"(that is exactly the bilateral case).", fontsize=10)
    fig.tight_layout()
    target = out_dir / "no_reference.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=160)
    plt.close(fig)
    return target


def runtime_plot(rows: list[dict], out_dir: Path) -> Path | None:
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    grouped = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[r["algorithm"]][int(r["size"])].append(float(r["seconds"]))
    for key, series in sorted(grouped.items()):
        sizes = sorted(series)
        ax.errorbar(sizes, [np.mean(series[s]) for s in sizes],
                    yerr=[np.std(series[s]) for s in sizes],
                    marker="o", capsize=3, label=key)
    ax.set_xlabel("longest side of the input (px)")
    ax.set_ylabel("runtime (s)")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    ax.set_title("runtime of the three algorithms (medium preset)")
    fig.tight_layout()
    target = out_dir / "runtime.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=160)
    plt.close(fig)
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folders", nargs="*", type=Path,
                        default=[SYNTHETIC_DIR, REFERENCE_DIR, INPUT_DIR],
                        help="datasets that should get a comparison grid")
    parser.add_argument("--metrics-glob", type=str, default="metrics*.csv")
    parser.add_argument("--timings", type=Path, default=COMPARISON_DIR / "timings.csv")
    parser.add_argument("--out", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()

    for folder in args.folders:
        if not Path(folder).is_dir():
            print(f"skipped missing folder: {folder}")
            continue
        for p in comparison_sheets(Path(folder), args.out, COMPARE_ORDER):
            print("wrote", p)

    rows = _read_all_metrics(args.metrics_glob)
    for p in (quality_plot(rows, args.out),
              no_reference_plot(rows, args.out),
              runtime_plot(_read_csv(args.timings), args.out)):
        if p:
            print("wrote", p)


if __name__ == "__main__":
    main()