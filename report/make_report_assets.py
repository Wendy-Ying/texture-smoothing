"""Generate the figures and metrics table used by the report.

Run from anywhere; paths are resolved relative to this file.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from smoothing import get_algorithm  # noqa: E402
from smoothing.config import REFERENCE_DIR, SYNTHETIC_DIR  # noqa: E402
from smoothing.image_io import load_image, resize_max_side  # noqa: E402

REPORT_DIR = Path(__file__).resolve().parent
FIG_DIR = REPORT_DIR / "figures"
GEN_DIR = REPORT_DIR / "generated"
COMPARISON_DIR = ROOT / "results" / "comparison"
ALGORITHMS = ("rgf", "rtv", "rc")
DISPLAY = {"rgf": "RGF", "rtv": "RTV", "rc": "RC"}


def mean(values: list[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def make_qualitative_figure() -> None:
    """Create a 2 x 4 input/output comparison at the medium preset."""
    sources = (
        ("Synthetic input", SYNTHETIC_DIR / "mosaic.png", "Synthetic mosaic"),
        ("Real input", REFERENCE_DIR / "w3_slide056.png", "Real texture"),
    )
    items: list[tuple[str, np.ndarray]] = []
    for input_label, path, dataset_label in sources:
        img = resize_max_side(load_image(path), 256)
        items.append((f"{dataset_label} - {input_label}", img))
        for key in ALGORITHMS:
            algo = get_algorithm(key)
            params = algo.resolve("medium")
            items.append((f"{dataset_label} - {DISPLAY[key]} (medium)", algo.run(img, **params)))

    # Match the project's contact-sheet visual language while keeping enough
    # resolution for a two-column journal-style report.
    from smoothing.visualize import contact_sheet

    sheet = contact_sheet(items, cols=4, cell=320, pad=10, caption_h=30)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "qualitative_comparison.png"
    sheet.save(out, format="PNG", optimize=True)
    print("wrote", out)



def make_metrics_table() -> None:
    """Aggregate the medium preset and write a LaTeX table fragment."""
    synthetic = read_rows(COMPARISON_DIR / "metrics_synthetic.csv")
    reference = read_rows(COMPARISON_DIR / "metrics_reference.csv")
    timings = read_rows(COMPARISON_DIR / "timings.csv")

    syn: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    ref: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    run: dict[str, list[float]] = defaultdict(list)

    for row in synthetic:
        if row["preset"] == "medium":
            syn[row["algorithm"]]["psnr"].append(float(row["psnr"]))
            syn[row["algorithm"]]["ssim"].append(float(row["ssim"]))
    for row in reference:
        if row["preset"] == "medium":
            ref[row["algorithm"]]["texture_removed"].append(float(row["texture_removed"]))
            ref[row["algorithm"]]["structure_preserved"].append(float(row["structure_preserved"]))
    for row in timings:
        if int(row["size"]) == 256:
            run[row["algorithm"]].append(float(row["seconds"]))

    lines = [
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"Method & PSNR (dB) & SSIM & Texture removed & Structure preserved & Time @256 px (s) \\",
        r"\midrule",
    ]
    for key in ALGORITHMS:
        lines.append(
            f"{DISPLAY[key]} & {mean(syn[key]['psnr']):.2f} & {mean(syn[key]['ssim']):.3f} & "
            f"{mean(ref[key]['texture_removed']):.3f} & "
            f"{mean(ref[key]['structure_preserved']):.3f} & {mean(run[key]):.2f} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    out = GEN_DIR / "metrics_table.tex"
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("wrote", out)


def main() -> None:
    make_qualitative_figure()
    make_metrics_table()


if __name__ == "__main__":
    main()
